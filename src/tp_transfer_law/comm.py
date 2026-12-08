"""Analytical intra-node TP All-Reduce and HBM KV-cache models.

Calibrated strictly from hardware microbenchmark profiles (e.g. profiles/comm_mi355.json)
without ever touching target-width model step measurements.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .schema import ModelSpec


class AnalyticalCommModel:
    """Intra-node TP All-Reduce model: custom AR (<= threshold) + measured RCCL (> threshold)."""

    def __init__(
        self,
        rccl_curves_ms: Mapping[int, Sequence[tuple[int, float]]],
        custom_ar_params: Mapping[int, tuple[float, float]],
        custom_ar_max_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        self.rccl_curves_ms: dict[int, list[tuple[int, float]]] = {
            int(tp): sorted((int(b), float(ms)) for b, ms in pts)
            for tp, pts in rccl_curves_ms.items()
        }
        self.custom_ar_params: dict[int, tuple[float, float]] = {
            int(tp): (float(fl), float(bw)) for tp, (fl, bw) in custom_ar_params.items()
        }
        self.custom_ar_max_bytes = int(custom_ar_max_bytes)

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
        return cls(
            rccl_curves_ms=rccl,
            custom_ar_params=custom,
            custom_ar_max_bytes=int(raw.get("custom_ar_max_bytes", 8 * 1024 * 1024)),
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
        pts = self.rccl_curves_ms[tp]
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        if msg_bytes <= xs[0]:
            return float(ys[0])
        if msg_bytes <= xs[-1]:
            return float(np.interp(msg_bytes, xs, ys))
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return float(ys[-1] + slope * (msg_bytes - xs[-1]))

    def one_ar_ms(self, tp: int, msg_bytes: float, *, force_backend: str | None = None) -> float:
        if tp <= 1:
            return 0.0
        if force_backend == "custom":
            return self.custom_ar_call_ms(tp, msg_bytes)
        if force_backend == "rccl":
            return self.rccl_ar_call_ms(tp, msg_bytes)
        if msg_bytes <= self.custom_ar_max_bytes:
            return self.custom_ar_call_ms(tp, msg_bytes)
        return self.rccl_ar_call_ms(tp, msg_bytes)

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
        return spec.n_ar_calls * self.one_ar_ms(tp, msg_bytes, force_backend=force_backend)

    def prefill_comm_ms(
        self,
        spec: ModelSpec,
        tp: int,
        prompt_len: int,
        *,
        force_backend: str | None = None,
    ) -> float:
        if tp <= 1:
            return 0.0
        full_msg = prompt_len * spec.hidden_size * spec.dtype_bytes
        if (
            spec.prefill_full_layers is not None
            and spec.prefill_full_layers < spec.num_layers
            and spec.prefill_tail_tokens > 0
            and prompt_len > spec.prefill_tail_tokens
        ):
            tail_msg = spec.prefill_tail_tokens * spec.hidden_size * spec.dtype_bytes
            full_calls = 2 * spec.prefill_full_layers + 1
            tail_calls = 2 * (spec.num_layers - spec.prefill_full_layers)
            return (
                full_calls * self.one_ar_ms(tp, full_msg, force_backend=force_backend)
                + tail_calls * self.one_ar_ms(tp, tail_msg, force_backend=force_backend)
            )
        return spec.n_ar_calls * self.one_ar_ms(tp, full_msg, force_backend=force_backend)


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
