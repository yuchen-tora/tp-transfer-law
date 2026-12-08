"""Zero-modification bridge to export predicted step tables for InferaSim DES."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def build_inferasim_anchor(
    *,
    tp: int,
    ep: int,
    kv_cache_dtype: str,
    capture_sizes: Sequence[int],
    decode_by_batch: Mapping[int, float],
    prefill_by_len: Mapping[int, float],
    backend: str = "vllm",
    base_prompt_len: int = 1024,
    decode_pad_to_capture: bool = True,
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

    return {
        "backend": backend,
        "measured": {"model": {"decode_ms": float(decode_by_batch[1]), "prefill_ms": p_base}},
        "sweep": sweep,
        "meta": {
            "tp": int(tp),
            "ep": int(ep),
            "pp": 1,
            "attention_data_parallel_size": 1,
            "batch": 1,
            "input_len": int(base_prompt_len),
            "output_len": 128,
            "kv_cache_dtype": kv_cache_dtype,
            "prefix_caching": False,
            "enforce_eager": False,
            "decode_pad_to_capture": decode_pad_to_capture,
            "capture_sizes": [int(c) for c in capture_sizes],
            "decode_observable": "median_itl_single_wave",
            "prefill_anchor": {
                "points": [{"input_len": int(n), "prefill_ms": float(prefill_by_len[n])} for n in ns],
                "curve_fit": {"fixed_ms": F, "ms_per_token": c1, "ms_per_token_sq": c2},
            },
        },
    }
