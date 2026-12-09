"""Analytical intra-node collective (AR, AG, RS, A2A) and HBM KV-cache models.

Calibrated strictly from hardware microbenchmark profiles (e.g. profiles/comm_mi355.json)
without ever touching target-width or target-topology model step measurements.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .schema import ModelSpec

_CurveTable = dict[int, list[tuple[int, float]]]


def _interp_curve_ms(pts: Sequence[tuple[int, float]], msg_bytes: float) -> float:
    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    if msg_bytes <= xs[0]:
        return float(ys[0])
    if msg_bytes <= xs[-1]:
        return float(np.interp(msg_bytes, xs, ys))
    if len(xs) < 2 or xs[-1] == xs[-2]:
        return float(ys[-1])
    slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return float(ys[-1] + max(0.0, slope) * (msg_bytes - xs[-1]))


class AnalyticalCommModel:
    """Intra-node collective model covering TP All-Reduce, DP AllGather+ReduceScatter, and EP All-to-All."""

    def __init__(
        self,
        rccl_curves_ms: Mapping[int, Sequence[tuple[int, float]]],
        custom_ar_params: Mapping[int, tuple[float, float]],
        custom_ar_max_bytes: int = 8 * 1024 * 1024,
        collectives: Mapping[str, Mapping[str, Mapping[int, Sequence[tuple[int, float]]]]] | None = None,
    ) -> None:
        self.rccl_curves_ms: _CurveTable = {
            int(tp): sorted((int(b), float(ms)) for b, ms in pts)
            for tp, pts in rccl_curves_ms.items()
        }
        self.custom_ar_params: dict[int, tuple[float, float]] = {
            int(tp): (float(fl), float(bw)) for tp, (fl, bw) in custom_ar_params.items()
        }
        self.custom_ar_max_bytes = int(custom_ar_max_bytes)
        self.collectives: dict[str, dict[str, _CurveTable]] = {}
        if collectives:
            for cname, by_mode in collectives.items():
                self.collectives[str(cname)] = {
                    str(mode): {
                        int(w): sorted((int(b), float(ms)) for b, ms in pts)
                        for w, pts in by_w.items()
                    }
                    for mode, by_w in by_mode.items()
                }

    @classmethod
    def from_profile_json(
        cls,
        profile_path: Path | str,
        *,
        bw_source: str = "local_aiter",
    ) -> "AnalyticalCommModel":
        """Load hardware communication profile.

        bw_source:
          - "local_aiter": Table 19 graph floors + local node measured aiter-ar bandwidths (recommended)
          - "table19": unmodified InferaSim Table 19 custom AR constants
        """
        raw = json.loads(Path(profile_path).read_text())
        key = "local_aiter_ar" if bw_source == "local_aiter" else "table19_custom_ar"
        if key not in raw:
            raise ValueError(f"Unknown bw_source={bw_source!r} (expected 'local_aiter' or 'table19')")
        custom = {
            int(tp): (float(v["floor_us"]), float(v["bw_gbps"]))
            for tp, v in raw[key].items()
        }
        rccl = {
            int(tp): [(int(b), float(ms)) for b, ms in pts]
            for tp, pts in raw["rccl_ar_ms"].items()
        }
        collectives: dict[str, dict[str, _CurveTable]] = {}
        for cname, by_mode in (raw.get("collectives") or {}).items():
            collectives[str(cname)] = {
                str(mode): {
                    int(w): [(int(b), float(ms)) for b, ms in pts]
                    for w, pts in by_w.items()
                }
                for mode, by_w in by_mode.items()
            }
        return cls(
            rccl_curves_ms=rccl,
            custom_ar_params=custom,
            custom_ar_max_bytes=int(raw.get("custom_ar_max_bytes", 8 * 1024 * 1024)),
            collectives=collectives,
        )

    def custom_ar_call_ms(self, tp: int, msg_bytes: float) -> float:
        if tp <= 1:
            return 0.0
        if tp not in self.custom_ar_params:
            raise ValueError(f"Unsupported TP={tp} for custom all-reduce model")
        floor_us, bw_gbps = self.custom_ar_params[tp]
        return (floor_us + (msg_bytes / (bw_gbps * 1e9)) * 1e6) / 1000.0

    def rccl_ar_call_ms(self, tp: int, msg_bytes: float) -> float:
        if tp <= 1:
            return 0.0
        if tp not in self.rccl_curves_ms:
            raise ValueError(f"Unsupported TP={tp} for RCCL all-reduce model")
        return _interp_curve_ms(self.rccl_curves_ms[tp], msg_bytes)

    def collective_call_ms(
        self,
        collective: str,
        world_size: int,
        msg_bytes: float,
        *,
        mode: str = "graph",
        backend: str = "rccl",
    ) -> float:
        """Lookup one collective call latency (ms) from measured machine-level curves.

        collective: one of "all_reduce", "all_gather", "reduce_scatter", "all_to_all".
        mode: "graph" (HIP Graph capture) or "eager".
        backend: "rccl" or "aiter".
        """
        if world_size <= 1 or msg_bytes <= 0.0:
            return 0.0
        key = f"{backend}_{collective}"
        if key in self.collectives and mode in self.collectives[key]:
            by_w = self.collectives[key][mode]
            if world_size in by_w:
                return _interp_curve_ms(by_w[world_size], msg_bytes)
            raise ValueError(f"Unsupported world_size={world_size} for {key} ({mode})")
        # Graceful fallback for older profiles lacking full collective tables
        if collective == "all_reduce":
            return self.rccl_ar_call_ms(world_size, msg_bytes) if backend == "rccl" else self.custom_ar_call_ms(world_size, msg_bytes)
        if collective in ("all_gather", "reduce_scatter"):
            return 0.5 * self.rccl_ar_call_ms(world_size, msg_bytes)
        raise ValueError(f"Collective {key!r} ({mode}) not found in communication profile")

    def all_gather_ms(
        self,
        world_size: int,
        total_bytes: float,
        *,
        mode: str = "graph",
        backend: str = "rccl",
    ) -> float:
        """AllGather latency (ms) where total_bytes is the gathered output tensor size."""
        return self.collective_call_ms("all_gather", world_size, total_bytes, mode=mode, backend=backend)

    def reduce_scatter_ms(
        self,
        world_size: int,
        total_bytes: float,
        *,
        mode: str = "graph",
        backend: str = "rccl",
    ) -> float:
        """ReduceScatter latency (ms) where total_bytes is the pre-scatter input tensor size."""
        return self.collective_call_ms("reduce_scatter", world_size, total_bytes, mode=mode, backend=backend)

    def all_to_all_ms(
        self,
        world_size: int,
        per_rank_bytes: float,
        *,
        mode: str = "graph",
        backend: str = "rccl",
    ) -> float:
        """All-to-All latency (ms) where per_rank_bytes is each rank's total send/recv buffer."""
        return self.collective_call_ms("all_to_all", world_size, per_rank_bytes, mode=mode, backend=backend)

    def one_ar_ms(
        self,
        tp: int,
        msg_bytes: float,
        *,
        force_backend: str | None = None,
        custom_ar_max_bytes: int | None = None,
    ) -> float:
        if tp <= 1:
            return 0.0
        if force_backend == "custom":
            return self.custom_ar_call_ms(tp, msg_bytes)
        if force_backend == "rccl":
            return self.rccl_ar_call_ms(tp, msg_bytes)
        max_bytes = self.custom_ar_max_bytes if custom_ar_max_bytes is None else int(custom_ar_max_bytes)
        if msg_bytes <= max_bytes:
            return self.custom_ar_call_ms(tp, msg_bytes)
        return self.rccl_ar_call_ms(tp, msg_bytes)

    def graph_barrier_skew_us(self, world_size: int) -> float:
        """Real-step inter-rank barrier skew per collective call in HIP Graph decode.

        Derived strictly from the hardware comm profile as the difference between the
        in-graph floor (Table 19) and the back-to-back microbenchmark floor at the same
        world_size (putting RCCL AG/RS on the exact same in-graph barrier footing as Table 19 AR).
        """
        if world_size <= 1:
            return 0.0
        w = int(world_size)
        if w not in self.custom_ar_params:
            return 0.0
        aiter_g = self.collectives.get("aiter_all_reduce", {}).get("graph", {}).get(w)
        if not aiter_g:
            return 0.0
        t19_us = float(self.custom_ar_params[w][0])
        mb_us = float(aiter_g[0][1]) * 1000.0
        return float(max(0.0, t19_us - mb_us))

    def dp_ep_comm_ms(
        self,
        spec: ModelSpec,
        tp: int,
        dp: int,
        ep: int,
        total_tokens: float,
        *,
        mode: str = "graph",
        ep_comm_mode: str | None = None,
    ) -> float:
        """MoE Expert-Parallel / Data-Parallel dispatch+combine communication time (ms).

        Verified by 4-GPU MI355 trace (TP4/DP1 vs TP2/DP2 vs TP1/DP4):
          - ep_comm_mode == "ag_rs" (vLLM AgRsAll2AllManager):
              DP == 1: 0 AG/RS calls (handled by TP AR).
              DP > 1 : num_moe_layers * (RCCL AllGather(dp, total_bytes) + RCCL ReduceScatter(dp, total_bytes))
                       plus real-step graph barrier skew across 2 * num_moe_layers RCCL barriers in graph mode.
          - ep_comm_mode == "all2all" (native/DeepEP All-to-All):
              EP > 1 : num_moe_layers * 2 * RCCL All-to-All(ep, per_rank_dispatch_bytes).
          - ep_comm_mode == "allreduce": 0 extra DP/EP collectives.
        """
        del tp
        if not spec.is_moe or total_tokens <= 0.0:
            return 0.0
        comm_mode = ep_comm_mode or spec.ep_comm_mode
        n_moe = int(spec.num_moe_layers)
        if comm_mode == "ag_rs":
            if dp <= 1:
                return 0.0
            full_bytes = float(total_tokens) * float(spec.hidden_size * spec.dtype_bytes)
            if (
                mode == "eager"
                and spec.prefill_full_layers is not None
                and spec.prefill_full_layers < spec.num_layers
                and spec.prefill_compressed_ratio > 1
            ):
                n_full = min(n_moe, int(spec.prefill_full_layers))
                n_comp = n_moe - n_full
                comp_bytes = full_bytes / float(spec.prefill_compressed_ratio)
                t_full = self.all_gather_ms(dp, full_bytes, mode=mode, backend="rccl") + self.reduce_scatter_ms(
                    dp, full_bytes, mode=mode, backend="rccl"
                )
                t_comp = self.all_gather_ms(dp, comp_bytes, mode=mode, backend="rccl") + self.reduce_scatter_ms(
                    dp, comp_bytes, mode=mode, backend="rccl"
                )
                return float(n_full * t_full + n_comp * t_comp)
            ag = self.all_gather_ms(dp, full_bytes, mode=mode, backend="rccl")
            rs = self.reduce_scatter_ms(dp, full_bytes, mode=mode, backend="rccl")
            # AgRsAll2AllManager.dispatch batches [hidden_states, topk_weights, topk_ids] via
            # ncclGroupStart/End + combine reduce_scatterv -> 3 collective barrier phases/layer
            # (verified on 4-GPU TP2/DP2 +0.43 ms and TP1/DP4 +0.80 ms fastest-rank traces).
            skew_ms = (3.0 * n_moe * self.graph_barrier_skew_us(dp) / 1000.0) if mode == "graph" else 0.0
            return float(n_moe * (ag + rs) + skew_ms)
        if comm_mode == "all2all":
            if ep <= 1:
                return 0.0
            # Each EP rank sends (total_tokens / ep) * top_k tokens of hidden_size * dtype_bytes
            per_rank_bytes = (float(total_tokens) / float(ep)) * float(spec.num_experts_per_tok) * float(
                spec.hidden_size * spec.dtype_bytes
            )
            a2a = self.all_to_all_ms(ep, per_rank_bytes, mode=mode, backend="rccl")
            skew_ms = (2.0 * n_moe * self.graph_barrier_skew_us(ep) / 1000.0) if mode == "graph" else 0.0
            return float(n_moe * 2.0 * a2a + skew_ms)
        if comm_mode == "allreduce":
            return 0.0
        raise ValueError(f"Unsupported ep_comm_mode={comm_mode!r}")

    def decode_comm_ms(
        self,
        spec: ModelSpec,
        tp: int,
        batch: int,
        *,
        use_graph_padding: bool = True,
        force_backend: str | None = None,
    ) -> float:
        if tp <= 1:
            return 0.0
        eff_batch = spec.padded_decode_batch(batch) if use_graph_padding else batch
        msg_bytes = eff_batch * spec.hidden_size * spec.dtype_bytes
        return spec.n_ar_calls * self.one_ar_ms(
            tp,
            msg_bytes,
            force_backend=force_backend,
            custom_ar_max_bytes=spec.custom_ar_max_bytes,
        )

    def decode_comm_topology_ms(
        self,
        spec: ModelSpec,
        tp: int,
        dp: int,
        ep: int,
        total_batch: int,
        *,
        per_rank_batch: int | None = None,
        use_graph_padding: bool = True,
        mode: str = "graph",
        force_backend: str | None = None,
    ) -> float:
        """Total decode communication (ms) for (tp, dp, ep) = TP AR + DP/EP dispatch+combine."""
        b_rank = int(per_rank_batch) if per_rank_batch is not None else max(1, math.ceil(int(total_batch) / max(1, int(dp))))
        eff_rank = spec.padded_decode_batch(b_rank) if use_graph_padding else b_rank
        tp_ar = self.decode_comm_ms(
            spec,
            tp,
            eff_rank,
            use_graph_padding=False,
            force_backend=force_backend,
        )
        eff_total = eff_rank * max(1, int(dp))
        dp_ep = self.dp_ep_comm_ms(spec, tp, dp, ep, eff_total, mode=mode)
        return float(tp_ar + dp_ep)

    def prefill_comm_ms(
        self,
        spec: ModelSpec,
        tp: int,
        prompt_len: int | Sequence[int],
        *,
        force_backend: str | None = None,
    ) -> float:
        """All-Reduce time for a single prompt (int) or packed prefill batch (Sequence[int])."""
        if tp <= 1:
            return 0.0
        if isinstance(prompt_len, Sequence):
            lens = [int(x) for x in prompt_len]
            if not lens:
                return 0.0
            total_tokens = sum(lens)
        else:
            total_tokens = int(prompt_len)
            lens = [total_tokens]
        full_msg = total_tokens * spec.hidden_size * spec.dtype_bytes
        car_max = spec.custom_ar_max_bytes
        if (
            spec.prefill_full_layers is not None
            and spec.prefill_full_layers < spec.num_layers
            and spec.prefill_tail_tokens > 0
        ):
            tail_tokens = sum(min(n, spec.prefill_tail_tokens) for n in lens)
            if tail_tokens < total_tokens:
                tail_msg = tail_tokens * spec.hidden_size * spec.dtype_bytes
                full_calls = 2 * spec.prefill_full_layers + 1
                tail_calls = 2 * (spec.num_layers - spec.prefill_full_layers)
                return (
                    full_calls
                    * self.one_ar_ms(tp, full_msg, force_backend=force_backend, custom_ar_max_bytes=car_max)
                    + tail_calls
                    * self.one_ar_ms(tp, tail_msg, force_backend=force_backend, custom_ar_max_bytes=car_max)
                )
        return spec.n_ar_calls * self.one_ar_ms(
            tp,
            full_msg,
            force_backend=force_backend,
            custom_ar_max_bytes=car_max,
        )

    def prefill_comm_topology_ms(
        self,
        spec: ModelSpec,
        tp: int,
        dp: int,
        ep: int,
        rank_prompt_lens: int | Sequence[int],
        *,
        total_tokens_all_dp: int | None = None,
        mode: str = "eager",
        force_backend: str | None = None,
    ) -> float:
        """Total prefill communication (ms) for (tp, dp, ep) = TP AR on busiest DP rank + DP/EP AG+RS/A2A."""
        tp_ar = self.prefill_comm_ms(spec, tp, rank_prompt_lens, force_backend=force_backend)
        if total_tokens_all_dp is None:
            if isinstance(rank_prompt_lens, Sequence):
                tot_toks = sum(int(x) for x in rank_prompt_lens)
            else:
                tot_toks = int(rank_prompt_lens)
        else:
            tot_toks = int(total_tokens_all_dp)
        dp_ep = self.dp_ep_comm_ms(spec, tp, dp, ep, tot_toks, mode=mode)
        return float(tp_ar + dp_ep)


class AnalyticalKVModel:
    """Analytical HBM KV-cache read time and physical slope lower bound."""

    def __init__(self, hbm_peak_gbps: float = 8000.0) -> None:
        if hbm_peak_gbps <= 0:
            raise ValueError("hbm_peak_gbps must be positive")
        self.hbm_peak_gbps = float(hbm_peak_gbps)

    @classmethod
    def from_profile_json(cls, profile_path: Path | str) -> "AnalyticalKVModel":
        raw = json.loads(Path(profile_path).read_text())
        return cls(hbm_peak_gbps=float(raw["hbm_peak_gbps"]))

    def decode_kv_ms(self, spec: ModelSpec, tp: int, batch: int, seq_len: int) -> float:
        total_bytes = batch * seq_len * spec.kv_bytes_per_token_per_gpu(tp)
        return (total_bytes / (self.hbm_peak_gbps * 1e9)) * 1000.0

    def kv_slope_lower_bound_ms_per_tok(self, spec: ModelSpec, tp: int, batch: int) -> float:
        bytes_per_tok = batch * spec.kv_bytes_per_token_per_gpu(tp)
        return (bytes_per_tok / (self.hbm_peak_gbps * 1e9)) * 1000.0
