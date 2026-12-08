"""Baseline single-step TP transfer models for head-to-head comparison."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from .model import decompose_dual_width


def predict_decode_eq1(
    src_tp: int,
    src_steps: Mapping[int, float],
    dst_tp: int,
    batches: Iterable[int],
) -> dict[int, float]:
    """InferaSim Eq. 1: s_{w'}(b) = s_w(1) + (s_w(b) - s_w(1)) * (w / w')."""
    s1 = src_steps[1]
    ratio = src_tp / float(dst_tp)
    return {b: float(s1 + (src_steps[b] - s1) * ratio) for b in batches}


def predict_decode_appendix_b1(
    w1: int,
    steps_w1: Mapping[int, float],
    w2: int,
    steps_w2: Mapping[int, float],
    dst_tp: int,
    batches: Iterable[int],
    *,
    excess_threshold_ms: float = 1.0,
) -> dict[int, float]:
    """InferaSim Appendix B.1: lock f = s_{w2}(1), scale excess by empirical rho^k."""
    if w1 >= w2:
        raise ValueError(f"Expected w1 < w2, got w1={w1}, w2={w2}")
    k = math.log(dst_tp / float(w2)) / math.log(w2 / float(w1))
    default_ratio = w2 / float(dst_tp)
    s1_w1, s1_w2 = steps_w1[1], steps_w2[1]
    out: dict[int, float] = {}
    for b in batches:
        exc_w2 = steps_w2[b] - s1_w2
        exc_w1 = steps_w1[b] - s1_w1
        if b > 1 and exc_w2 >= excess_threshold_ms and exc_w1 > 0.0:
            rho = float(np.clip(exc_w2 / exc_w1, 0.5, 1.0))
            out[b] = float(s1_w2 + exc_w2 * (rho ** k))
        else:
            out[b] = float(s1_w2 + exc_w2 * default_ratio)
    return out


def predict_decode_naive_dual_width(
    w1: int,
    steps_w1: Mapping[int, float],
    w2: int,
    steps_w2: Mapping[int, float],
    dst_tp: int,
    batches: Iterable[int],
) -> dict[int, float]:
    """Naive per-batch f + W/w decomposition without communication or KV stripping."""
    out: dict[int, float] = {}
    for b in batches:
        f, W, _ = decompose_dual_width(w1, steps_w1[b], w2, steps_w2[b], non_negative_guardrails=False)
        out[b] = float(f + W / float(dst_tp))
    return out


def predict_prefill_paper_quadratic(
    src_tp: int,
    src_prefill: Mapping[int, float],
    dst_tp: int,
    prompt_lens: Iterable[int],
    *,
    fit_lens: Sequence[int] = (512, 1024, 2048, 4096, 8192),
) -> dict[int, float]:
    """Paper prefill transfer law: keep F from source quadratic fit, scale c1, c2 by w/w'."""
    xs = np.array([n for n in fit_lens if n in src_prefill], dtype=float)
    ys = np.array([src_prefill[int(n)] for n in xs], dtype=float)
    c2, c1, F = np.polyfit(xs, ys, 2)
    ratio = src_tp / float(dst_tp)
    return {n: float(F + (c1 * n + c2 * n * n) * ratio) for n in prompt_lens}


def predict_prefill_naive_dual_width(
    w1: int,
    prefill_w1: Mapping[int, float],
    w2: int,
    prefill_w2: Mapping[int, float],
    dst_tp: int,
    prompt_lens: Iterable[int],
) -> dict[int, float]:
    """Naive per-length f + W/w decomposition without communication stripping."""
    out: dict[int, float] = {}
    for n in prompt_lens:
        f, W, _ = decompose_dual_width(w1, prefill_w1[n], w2, prefill_w2[n], non_negative_guardrails=False)
        out[n] = float(f + W / float(dst_tp))
    return out
