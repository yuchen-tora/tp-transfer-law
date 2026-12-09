"""Zero-modification bridge to export predicted step tables and mixed-step kernels for InferaSim DES."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from .model import DualAnchorTransferModel, MixedStepCalibration, PrefillContentionFit
from .schema import ModelSpec, Topology


def build_inferasim_anchor(
    *,
    tp: int,
    ep: int,
    kv_cache_dtype: str,
    capture_sizes: Sequence[int],
    decode_by_batch: Mapping[int, float],
    prefill_by_len: Mapping[int, float],
    dp: int = 1,
    backend: str = "vllm",
    base_prompt_len: int = 1024,
    decode_pad_to_capture: bool = True,
    prefill_fit: PrefillContentionFit | None = None,
) -> dict[str, Any]:
    """Pack predicted single-step tables into InferaSim's --load-benchmark JSON schema."""
    ns = sorted(prefill_by_len)
    fit_ns = [n for n in ns if 512 <= n <= 16384] or ns
    xs = np.array(fit_ns, dtype=float)
    ys = np.array([prefill_by_len[n] for n in fit_ns], dtype=float)
    if len(xs) >= 3:
        c2, c1, F = np.polyfit(xs, ys, 2)
        if c2 < 0.0:
            c2 = 0.0
            c1, F = np.polyfit(xs, ys, 1)
    else:
        c2 = 0.0
        c1, F = np.polyfit(xs, ys, 1)

    F = max(1.0, float(F))
    c1 = max(1e-6, float(c1))
    c2 = max(0.0, float(c2))

    p_base = float(prefill_by_len.get(base_prompt_len, F + c1 * base_prompt_len + c2 * base_prompt_len**2))
    sweep = []
    for b in sorted(decode_by_batch):
        pb_toks = b * base_prompt_len
        p_b = float(prefill_by_len.get(pb_toks, F + c1 * pb_toks + c2 * pb_toks**2))
        sweep.append({"batch": int(b), "decode_ms": float(decode_by_batch[b]), "prefill_ms": p_b})

    prefill_anchor: dict[str, Any] = {
        "points": [{"input_len": int(n), "prefill_ms": float(prefill_by_len[n])} for n in ns],
        "curve_fit": {"fixed_ms": F, "ms_per_token": c1, "ms_per_token_sq": c2},
    }
    if prefill_fit is not None:
        prefill_anchor["contention_fit"] = {
            "a0_ms": prefill_fit.a0_ms,
            "a1_ms_per_tok": prefill_fit.a1_ms_per_tok,
            "f_gpu_ms": prefill_fit.f_gpu_ms,
            "d1_ms_per_tok": prefill_fit.d1_ms_per_tok,
            "c1_ms_per_tok": prefill_fit.c1_ms_per_tok,
            "c2_ms_per_tok2": prefill_fit.c2_ms_per_tok2,
            "has_cpu_floor": prefill_fit.has_cpu_floor,
        }

    return {
        "backend": backend,
        "measured": {"model": {"decode_ms": float(decode_by_batch[1]), "prefill_ms": p_base}},
        "sweep": sweep,
        "meta": {
            "tp": int(tp),
            "ep": int(ep),
            "pp": 1,
            "attention_data_parallel_size": int(dp),
            "batch": 1,
            "input_len": int(base_prompt_len),
            "output_len": 128,
            "kv_cache_dtype": kv_cache_dtype,
            "prefix_caching": False,
            "enforce_eager": False,
            "decode_pad_to_capture": decode_pad_to_capture,
            "capture_sizes": [int(c) for c in capture_sizes],
            "decode_observable": "median_itl_single_wave",
            "prefill_anchor": prefill_anchor,
        },
    }


def _interp_decode_step(
    decode_by_batch: Mapping[int, float],
    batch: int,
    *,
    capture_sizes: Sequence[int] = (),
    pad_to_capture: bool = True,
) -> float:
    b_eff = max(1, int(batch))
    if pad_to_capture and capture_sizes:
        for sz in capture_sizes:
            if b_eff <= sz:
                b_eff = sz
                break
    if b_eff in decode_by_batch:
        return float(decode_by_batch[b_eff])
    bs = sorted(decode_by_batch)
    if b_eff <= bs[0]:
        return float(decode_by_batch[bs[0]])
    if b_eff >= bs[-1]:
        if len(bs) >= 2:
            slope = (decode_by_batch[bs[-1]] - decode_by_batch[bs[-2]]) / float(bs[-1] - bs[-2])
            return float(decode_by_batch[bs[-1]] + max(0.0, slope) * (b_eff - bs[-1]))
        return float(decode_by_batch[bs[-1]])
    return float(np.interp(b_eff, bs, [decode_by_batch[b] for b in bs]))


@contextmanager
def patch_inferasim_des_mixed_step(
    des_module: Any,
    model: DualAnchorTransferModel,
    spec: ModelSpec,
    prefill_fit: PrefillContentionFit,
    dst_tp: int,
    decode_by_batch: Mapping[int, float],
    *,
    dst_dp: int = 1,
    dst_ep: int | None = None,
    base_decode_ctx: int = 1024,
    pad_to_capture: bool = True,
    calibration: MixedStepCalibration | None = None,
    force_backend: str | None = None,
) -> Iterator[None]:
    """Zero-modification runtime adapter hooking our mixed-step + decode model into InferaSim DES.

    Supports both DP=1 and attention-DP (TP x DP = W) layouts. Replaces
    ``_CostKernel.mixed_step_ms``, ``_CostKernel.decode_step_ms``, and
    ``_CostKernel.recording`` (to expose exact per-sequence ``prefill_seqs`` / ``decode_kvs``),
    plus optional per-request ``host_request_overhead_ms`` via ``_set_host_ms``, for the
    duration of the context manager without touching InferaSim source files.
    """
    cal = calibration or MixedStepCalibration()
    dst_topo = Topology(tp=int(dst_tp), dp=int(dst_dp), ep=dst_ep)
    kernel_cls = getattr(des_module, "_CostKernel", None) or getattr(des_module, "_StepKernel", None) or des_module.StepKernel
    orig_mixed = kernel_cls.mixed_step_ms
    orig_decode = kernel_cls.decode_step_ms
    orig_recording = getattr(kernel_cls, "recording", None)
    orig_set_host_ms = getattr(des_module, "_set_host_ms", None)

    def _decode_ms(batch: int, ctx: int, rank_batch: Sequence[int] | None = None) -> float:
        b = max(1, int(batch))
        if dst_topo.dp > 1:
            if rank_batch:
                b_rank = max(1, max(int(x) for x in rank_batch))
            else:
                b_rank = max(1, int((b + dst_topo.dp - 1) // dst_topo.dp))
            b_rank_eff = spec.padded_decode_batch(b_rank) if pad_to_capture else b_rank
            b_lookup = b_rank_eff * dst_topo.dp
            base = _interp_decode_step(decode_by_batch, b_lookup, capture_sizes=(), pad_to_capture=False)
            kv_batch = b_rank_eff
        else:
            base = _interp_decode_step(
                decode_by_batch,
                b,
                capture_sizes=spec.cudagraph_capture_sizes,
                pad_to_capture=pad_to_capture,
            )
            kv_batch = b
        # Adjust KV-cache HBM read delta relative to base_decode_ctx
        delta_ctx = max(1, int(ctx)) - int(base_decode_ctx)
        if delta_ctx != 0:
            slope = model.kv_model.kv_slope_lower_bound_ms_per_tok(spec, dst_topo.tp, kv_batch) * float(cal.kv_context_mult)
            base = max(0.1, base + slope * float(delta_ctx))
        return float(base)

    def _patched_decode_step_ms(
        self: Any,
        batch: int,
        ctx: int,
        kvs: Any = None,
        *,
        rank_batch: Any = None,
        after_mixed: bool = False,
    ) -> float:
        del kvs, after_mixed
        return _decode_ms(batch, ctx, rank_batch=rank_batch)

    def _patched_mixed_step_ms(
        self: Any,
        num_decode: int,
        prefill_tokens: int,
        ctx: int,
        prefill_kv: int,
        prefill_reqs: int = 1,
        decode_kvs: Any = None,
        prefill_seqs: Any = None,
        *,
        prefill_ranks: int | None = None,
        max_rank_prefill_tokens: int | None = None,
        eager_dispatch: Any = None,
        gpu_ready_ms: float = 0.0,
    ) -> float:
        bd = max(0, int(num_decode))
        if prefill_seqs:
            chunks = [(int(q), max(0, int(kv))) for q, kv in prefill_seqs if int(q) > 0]
        else:
            k = max(1, int(prefill_reqs))
            tot_p = max(0, int(prefill_tokens))
            if tot_p == 0:
                chunks = []
            else:
                q_each = tot_p / float(k)
                # InferaSim DES passes prefill_kv = mean(kv_pre + q)
                l_pre_each = max(0, int(round(float(prefill_kv) - q_each)))
                base_q = tot_p // k
                rem = tot_p - base_q * k
                chunks = [
                    (base_q + (1 if i < rem else 0), l_pre_each)
                    for i in range(k)
                ]
        eff_ctx = int(round(sum(decode_kvs) / len(decode_kvs))) if decode_kvs else int(ctx)
        dec_fallback = _decode_ms(bd, eff_ctx) if (not chunks and bd > 0) else None
        if dst_topo.dp <= 1:
            val, _ = model.predict_mixed_step(
                spec,
                prefill_fit,
                dst_topo.tp,
                chunks,
                num_decode=bd,
                decode_ctx=eff_ctx,
                decode_step_ms=dec_fallback,
                calibration=cal,
                force_backend=force_backend,
            )
            return float(val)

        # Attention-DP (dp > 1): partition prefill chunks across active prefill_ranks to find busiest rank
        spread = min(dst_topo.dp, max(1, int(prefill_ranks) if prefill_ranks is not None else len(chunks) or 1))
        total_p = sum(q for q, _ in chunks) if chunks else max(0, int(prefill_tokens))
        if not chunks:
            rank_chunks: list[tuple[int, int]] = []
        elif spread == 1:
            rank_chunks = chunks
        else:
            # Longest-processing-time (LPT) bin assignment across active DP ranks -> busiest rank
            bins: list[list[tuple[int, int]]] = [[] for _ in range(spread)]
            loads = [0] * spread
            for q, kv in sorted(chunks, key=lambda x: -x[0]):
                idx = min(range(spread), key=lambda i: loads[i])
                bins[idx].append((q, kv))
                loads[idx] += q
            busiest = max(range(spread), key=lambda i: loads[i])
            rank_chunks = bins[busiest]
            if max_rank_prefill_tokens is not None and loads[busiest] > 0:
                scale_q = float(max_rank_prefill_tokens) / float(loads[busiest])
                if abs(scale_q - 1.0) > 0.05:
                    rank_chunks = [(max(1, int(round(q * scale_q))), kv) for q, kv in rank_chunks]

        use_dispatch = (
            eager_dispatch is not None
            and getattr(self, "eager_work", None) is not None
            and bd > 0
            and bool(rank_chunks)
        )
        val, info = model.predict_mixed_step_topology(
            spec,
            prefill_fit,
            dst_topo,
            rank_chunks,
            total_prefill_tokens=total_p,
            num_decode_total=bd,
            decode_ctx=eff_ctx,
            decode_step_ms=dec_fallback,
            calibration=cal,
            force_backend=force_backend,
            device_only=use_dispatch,
        )
        if use_dispatch:
            host, layers = self.eager_work
            handoff = getattr(self.graph_round_profile, "eager_handoff_ms", 0.0) if getattr(self, "graph_round_profile", None) is not None else 0.0
            return float(eager_dispatch.step_ms(gpu_ready_ms, host, float(val), layers, handoff_ms=handoff))
        return float(val)

    def _patched_set_host_ms(reqs: Any, req_cfg: Any, projectors: Sequence[Any] = ()) -> None:
        if orig_set_host_ms is not None:
            orig_set_host_ms(reqs, req_cfg, projectors)
        extra_ms = float(cal.host_request_overhead_ms)
        if extra_ms > 0.0:
            for r in reqs:
                r.host_ms = float(getattr(r, "host_ms", 0.0)) + extra_ms

    kernel_cls.mixed_step_ms = _patched_mixed_step_ms
    kernel_cls.decode_step_ms = _patched_decode_step_ms
    if orig_recording is not None:
        kernel_cls.recording = staticmethod(lambda: True)
    if orig_set_host_ms is not None and cal.host_request_overhead_ms > 0.0:
        des_module._set_host_ms = _patched_set_host_ms
    try:
        yield
    finally:
        kernel_cls.mixed_step_ms = orig_mixed
        kernel_cls.decode_step_ms = orig_decode
        if orig_recording is not None:
            kernel_cls.recording = orig_recording
        if orig_set_host_ms is not None:
            des_module._set_host_ms = orig_set_host_ms
