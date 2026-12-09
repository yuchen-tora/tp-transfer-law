"""Core dual-anchor TP transfer model with analytical communication & KV stripping.

Step decomposition:
    T(w) = T_comm(w) + T_kv(w) + f + W / w

Procedure for any batch size (decode) or prompt length (prefill):
  1. Strip analytical T_comm(w) and T_kv(w) from the two anchor widths w1 < w2.
  2. Solve T_core(w) = f + W / w with physical non-negativity guardrails (f >= 0, W >= 0).
  3. Restore target-width T_comm(w') and T_kv(w') (plus eager CPU launch floor for prefill).

Blind-test isolation is enforced by API design: prediction methods never accept
target-width measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .comm import AnalyticalCommModel, AnalyticalKVModel
from .schema import ModelSpec, Topology


def _solve_nnls_exact(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact global non-negative least squares via active-set enumeration (<= 4 cols)."""
    n_cols = A.shape[1]
    best_x = np.zeros(n_cols, dtype=float)
    best_cost = float(np.dot(b, b))
    for k in range(1, n_cols + 1):
        for cols in itertools.combinations(range(n_cols), k):
            sub = A[:, cols]
            sol, _, _, _ = np.linalg.lstsq(sub, b, rcond=None)
            if np.all(sol >= 0.0):
                res = sub @ sol - b
                cost = float(np.dot(res, res))
                if cost < best_cost:
                    best_cost = cost
                    best_x = np.zeros(n_cols, dtype=float)
                    best_x[list(cols)] = sol
    return best_x


def _projected_lm(
    res_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    max_iter: int = 250,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Pure-NumPy projected Levenberg-Marquardt solver with finite-difference Jacobian."""
    x = np.clip(x0.astype(float), lb, ub)
    r = res_fn(x)
    cost = 0.5 * float(np.dot(r, r))
    if cost <= 1e-24:
        return x, cost, r
    lam = 1e-3
    n = len(x)
    eps = 1e-6

    for _ in range(max_iter):
        J = np.empty((len(r), n), dtype=float)
        for j in range(n):
            h = eps * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] = min(ub[j], x[j] + h)
            step = xp[j] - x[j]
            if step <= 0.0:
                xp[j] = max(lb[j], x[j] - h)
                step = xp[j] - x[j]
            J[:, j] = (res_fn(xp) - r) / step

        g = J.T @ r
        H = J.T @ J
        diag = np.maximum(np.diag(H), 1e-8)

        accepted = False
        for _ in range(12):
            try:
                dx = -np.linalg.solve(H + lam * np.diag(diag), g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            cand = np.clip(x + dx, lb, ub)
            r_cand = res_fn(cand)
            cost_cand = 0.5 * float(np.dot(r_cand, r_cand))
            if cost_cand < cost - 1e-14:
                rel_imp = (cost - cost_cand) / max(cost, 1e-12)
                x, r, cost = cand, r_cand, cost_cand
                lam = max(lam * 0.3, 1e-9)
                accepted = True
                if rel_imp < 1e-10 or cost <= 1e-24:
                    return x, cost, r
                break
            lam = min(lam * 5.0, 1e9)
        if not accepted:
            break
    return x, cost, r


@dataclass(frozen=True)
class PrefillContentionFit:
    """Continuous CPU-dispatch vs. GPU-compute/comm Prefill contention model.

    For a single prompt of length n or packed prefill batch {n_1, ..., n_k} with
    N = sum(n_i) and S2 = sum(n_i^2):
        T_cpu(N) = a0_ms + a1_ms_per_tok * N
        T_gpu(w', {n_i}) = f_gpu_ms + d1_ms_per_tok * N
                           + (c1_ms_per_tok * N + c2_ms_per_tok2 * S2) / w'
                           + T_comm(w', {n_i})
        T_hat(w', {n_i}) = max(T_cpu(N), T_gpu(w', {n_i}))

    Standard quadratic-attention models fit 3 GPU params (f_gpu, c1, c2) with d1=0;
    bounded top-k Sparse MLA models (spec.is_sparse_mla=True) fit 3 GPU params
    (f_gpu, d1, c1) with c2=0 to capture replicated MLA/indexer/offload per-token cost.
    """

    a0_ms: float
    a1_ms_per_tok: float
    f_gpu_ms: float
    d1_ms_per_tok: float
    c1_ms_per_tok: float
    c2_ms_per_tok2: float
    has_cpu_floor: bool
    launch_floor_ms: float | None
    cpu_anchor_lens: tuple[int, ...]
    gpu_anchor_points: int


@dataclass(frozen=True)
class MixedStepCalibration:
    """Engine/kernel-level mixed-step parameters calibrated strictly from small-TP anchors.

    All fields default to neutral values so zero-calibration ``predict_mixed_step`` works
    out-of-the-box using only pure-prefill and decode anchors.
    """

    kv_context_mult: float = 1.0
    decode_in_prefill_wave_ms_per_tok: float = 0.0
    prefix_scan_ms_per_tok: float = 0.0
    prefix_bulk_extra_ms_per_tok: float = 0.0
    padded_prefix_grid: bool = False
    mixed_cpu_floor_shift_ms: float = 0.0
    host_request_overhead_ms: float = 0.0
    num_cus: int = 256


def extract_clean_mixed_spikes(row: Mapping[str, Any], engine: str) -> list[float] | None:
    """Recover clean per-chunk mixed-step durations from LiveDecodeWave ITL spikes.

    Accounts for SGLang's 2-spike overlap-scheduler split and 2-token SSE coalescing
    (where two tokens flush in one chunk, halving the apparent per-token spike).
    """
    sp = [float(x) for x in (row.get("chunk_mixed_med_ms") or ())]
    dec = float(row["pure_decode_ms"])
    ttft = float(row["prefill_ttft_med_ms"])
    ec = int(row["expected_chunks"])
    if not sp:
        return None
    if engine == "sglang":
        if ec == 1:
            if len(sp) == 2:
                return [float(sum(sp) - dec)]
            if len(sp) == 1:
                if ttft > 1.7 * sp[0]:
                    return [float(sp[0] * 2.0 - dec)]
                return [float(sp[0])]
        return None
    if len(sp) == ec:
        if ec == 1 and ttft > 1.7 * sp[0]:
            return [float(sp[0] * 2.0 - dec)]
        out = list(sp)
        if ec >= 2 and (ttft - sum(out)) > max(20.0, 0.7 * out[-1] + 10.0):
            cand = out[-1] * 2.0 - dec
            if abs((sum(out[:-1]) + cand) - ttft) < abs(sum(out) - ttft):
                out[-1] = cand
        return out
    return None


def decompose_dual_width(
    w1: int,
    t1: float,
    w2: int,
    t2: float,
    *,
    non_negative_guardrails: bool = True,
) -> tuple[float, float, dict[str, bool]]:
    """Solve T(w) = f + W / w from two anchor widths w1 < w2."""
    if w1 >= w2:
        raise ValueError(f"Expected w1 < w2, got w1={w1}, w2={w2}")
    inv_diff = (1.0 / w1) - (1.0 / w2)
    W_raw = (t1 - t2) / inv_diff
    f_raw = t2 - W_raw / w2
    flags = {"clamped_W": False, "clamped_f": False}

    if not non_negative_guardrails:
        return float(f_raw), float(W_raw), flags

    f, W = f_raw, W_raw
    if W < 0.0:
        W = 0.0
        f = max(0.0, t2)
        flags["clamped_W"] = True
    elif f < 0.0:
        f = 0.0
        W = max(0.0, t2) * float(w2)
        flags["clamped_f"] = True
    return float(f), float(W), flags


def enforce_monotone_non_decreasing(steps_by_batch: Mapping[int, float]) -> dict[int, float]:
    """Bypass local non-monotonic anchor dips via linear interpolation across normal points.

    Any batch point faster than the running maximum (e.g. an isolated tuned-kernel dip)
    is skipped and replaced by linear interpolation between its surrounding non-dipped
    points (or clamped to the running maximum if a dip occurs at the tail). Already
    monotone curves are returned unchanged.
    """
    batches = sorted(steps_by_batch)
    if not batches:
        return {}
    kept_b = [batches[0]]
    kept_v = [float(steps_by_batch[batches[0]])]
    for b in batches[1:]:
        v = float(steps_by_batch[b])
        if v >= kept_v[-1]:
            kept_b.append(b)
            kept_v.append(v)

    out: dict[int, float] = {}
    j = 0
    for b in batches:
        while j + 1 < len(kept_b) and kept_b[j + 1] <= b:
            j += 1
        if b == kept_b[j]:
            out[b] = kept_v[j]
        elif j + 1 < len(kept_b):
            frac = (b - kept_b[j]) / float(kept_b[j + 1] - kept_b[j])
            out[b] = kept_v[j] + frac * (kept_v[j + 1] - kept_v[j])
        else:
            out[b] = kept_v[j]
    return out


class DualAnchorTransferModel:
    """Communication-stripped dual-anchor TP transfer predictor."""

    def __init__(self, comm_model: AnalyticalCommModel, kv_model: AnalyticalKVModel) -> None:
        self.comm_model = comm_model
        self.kv_model = kv_model

    @classmethod
    def from_hardware_profile(
        cls,
        profile_path: Path | str,
        *,
        bw_source: str = "local_aiter",
    ) -> "DualAnchorTransferModel":
        return cls(
            comm_model=AnalyticalCommModel.from_profile_json(profile_path, bw_source=bw_source),
            kv_model=AnalyticalKVModel.from_profile_json(profile_path),
        )

    @staticmethod
    def diagnose_decode_anchors(
        w1: int,
        steps_w1: Mapping[int, float],
        w2: int,
        steps_w2: Mapping[int, float],
    ) -> list[str]:
        """Inspect anchor curves only (never target TP) for known boundary warnings."""
        warnings: list[str] = []
        if 1 in steps_w1 and 1 in steps_w2 and steps_w2[1] >= 0.92 * steps_w1[1]:
            warnings.append(
                f"b=1 nearly flat between TP{w1} ({steps_w1[1]:.3f}ms) and TP{w2} ({steps_w2[1]:.3f}ms): "
                "likely sparse-MoE launch-floor regime at small batch"
            )
        for tp, steps in ((w1, steps_w1), (w2, steps_w2)):
            bs = sorted(steps)
            dips = [
                (bs[i - 1], bs[i])
                for i in range(1, len(bs))
                if steps[bs[i]] < steps[bs[i - 1]] * 0.985
            ]
            if dips:
                warnings.append(
                    f"TP{tp} anchor has non-monotonic dip(s) at batch pairs {dips}: "
                    "possible local tuned-kernel switch"
                )
        return warnings

    def predict_decode(
        self,
        spec: ModelSpec,
        w1: int,
        steps_w1: Mapping[int, float],
        w2: int,
        steps_w2: Mapping[int, float],
        dst_tp: int,
        batches: Iterable[int],
        *,
        seq_len: int = 1024,
        use_graph_padding: bool = True,
        strip_kv: bool = True,
        non_negative_guardrails: bool = True,
        monotone_anchor_smooth: bool = False,
        force_backend: str | None = None,
    ) -> tuple[dict[int, float], dict[str, Any]]:
        s1 = enforce_monotone_non_decreasing(steps_w1) if monotone_anchor_smooth else steps_w1
        s2 = enforce_monotone_non_decreasing(steps_w2) if monotone_anchor_smooth else steps_w2

        preds: dict[int, float] = {}
        per_batch: dict[int, dict[str, float | bool]] = {}
        for b in batches:
            c1 = self.comm_model.decode_comm_ms(
                spec, w1, b, use_graph_padding=use_graph_padding, force_backend=force_backend
            )
            c2 = self.comm_model.decode_comm_ms(
                spec, w2, b, use_graph_padding=use_graph_padding, force_backend=force_backend
            )
            cd = self.comm_model.decode_comm_ms(
                spec, dst_tp, b, use_graph_padding=use_graph_padding, force_backend=force_backend
            )
            k1 = self.kv_model.decode_kv_ms(spec, w1, b, seq_len) if strip_kv else 0.0
            k2 = self.kv_model.decode_kv_ms(spec, w2, b, seq_len) if strip_kv else 0.0
            kd = self.kv_model.decode_kv_ms(spec, dst_tp, b, seq_len) if strip_kv else 0.0

            f, W, flags = decompose_dual_width(
                w1,
                s1[b] - c1 - k1,
                w2,
                s2[b] - c2 - k2,
                non_negative_guardrails=non_negative_guardrails,
            )
            preds[b] = float(f + W / float(dst_tp) + cd + kd)
            per_batch[b] = {
                "f_ms": f,
                "W_ms": W,
                "comm_w1_ms": c1,
                "comm_w2_ms": c2,
                "comm_dst_ms": cd,
                "kv_dst_ms": kd,
                **flags,
            }

        diag = {
            "warnings": self.diagnose_decode_anchors(w1, steps_w1, w2, steps_w2),
            "per_batch": per_batch,
        }
        return preds, diag

    def fit_prefill_contention(
        self,
        spec: ModelSpec,
        w1: int,
        prefill_w1: Mapping[int, float],
        w2: int,
        prefill_w2: Mapping[int, float],
        *,
        launch_floor_guardrail: bool = True,
        force_backend: str | None = None,
    ) -> PrefillContentionFit:
        """Fit continuous CPU/GPU Prefill contention model from two anchor widths w1 < w2."""
        if w1 >= w2:
            raise ValueError(f"Expected w1 < w2, got w1={w1}, w2={w2}")
        lens = sorted(set(prefill_w1) & set(prefill_w2))
        if not lens:
            raise ValueError("Anchor prefill tables share no common prompt lengths")

        ns = np.array(lens, dtype=float)
        u = ns / 1024.0
        y1 = np.array([float(prefill_w1[n]) for n in lens], dtype=float)
        y2 = np.array([float(prefill_w2[n]) for n in lens], dtype=float)
        c1_comm = np.array(
            [self.comm_model.prefill_comm_ms(spec, w1, n, force_backend=force_backend) for n in lens],
            dtype=float,
        )
        c2_comm = np.array(
            [self.comm_model.prefill_comm_ms(spec, w2, n, force_backend=force_backend) for n in lens],
            dtype=float,
        )

        # Stage 1: Identify unambiguously CPU-dispatch-bound short lengths on w2.
        has_cpu = bool(launch_floor_guardrail and y2[0] >= 0.90 * y1[0])
        cpu_idx_w2: list[int] = []
        if has_cpu:
            cpu_idx_w2.append(0)
            for i in range(1, len(lens)):
                if y2[i] >= 0.90 * y1[i] or y2[i] <= 1.02 * float(np.max(y2[cpu_idx_w2])):
                    cpu_idx_w2.append(i)
                else:
                    break

        if not cpu_idx_w2:
            a0, a1_u, a0_w1 = 0.0, 0.0, 0.0
            launch_floor_ms: float | None = None
        else:
            idx = np.array(cpu_idx_w2)
            launch_floor_ms = float(y2[0])
            span_tok = float(ns[idx[-1]] - ns[idx[0]])
            rel_rise = float((y2[idx[-1]] - y2[idx[0]]) / y2[idx[0]])
            if len(idx) >= 3 and span_tok >= 768.0 and rel_rise > 0.03:
                A_cpu = np.column_stack([np.ones(len(idx)), u[idx]])
                b_cpu = y2[idx]
                coef_cpu = _solve_nnls_exact(A_cpu / b_cpu[:, None], np.ones(len(idx)))
                a0, a1_u = float(coef_cpu[0]), float(coef_cpu[1])
            else:
                a0 = float(np.median(y2[idx]))
                a1_u = 0.0
            cpu_idx_w1 = [i for i in cpu_idx_w2 if y1[i] <= 1.12 * y1[0]]
            a0_w1 = (
                max(0.0, float(np.median(y1[cpu_idx_w1] - a1_u * u[cpu_idx_w1])))
                if cpu_idx_w1
                else float(y1[0])
            )

        t_cpu_1 = a0_w1 + a1_u * u
        t_cpu_2 = a0 + a1_u * u

        # Stage 2: Fit (f_gpu, c1, c2) >= 0 on clearly GPU-bound points (>= 1.5x CPU floor),
        # subject to the exact physical upper bound T_gpu(w, n) <= y_obs(w, n) on CPU-bound points.
        gpu_mask_1 = np.array(
            [not has_cpu or y1[i] >= 1.5 * max(y1[0], t_cpu_1[i]) for i in range(len(lens))],
            dtype=bool,
        )
        gpu_mask_2 = np.array(
            [not has_cpu or y2[i] >= 1.5 * max(y2[0], t_cpu_2[i]) for i in range(len(lens))],
            dtype=bool,
        )
        cpu_mask_1 = np.array(
            [has_cpu and y1[i] <= 1.12 * max(y1[0], t_cpu_1[i]) for i in range(len(lens))],
            dtype=bool,
        )
        cpu_mask_2 = np.array(
            [has_cpu and y2[i] <= 1.12 * max(y2[0], t_cpu_2[i]) for i in range(len(lens))],
            dtype=bool,
        )

        n_gpu = int(np.sum(gpu_mask_1) + np.sum(gpu_mask_2))
        if n_gpu == 0:
            gpu_mask_1[-1] = True
            gpu_mask_2[-1] = True
            n_gpu = 2

        # Compute exact NNLS initialization from the GPU-bound points.
        # Standard attention uses basis [1, u/w, u^2/w] (f_gpu, c1, c2; d1=0);
        # bounded top-k Sparse MLA uses basis [1, u/w, u] (f_gpu, c1, d1; c2=0).
        use_replicated_linear = bool(spec.is_sparse_mla)
        A_rows: list[list[float]] = []
        b_rows: list[float] = []
        w_rows: list[float] = []
        for mask, w_val, y_arr, c_arr in (
            (gpu_mask_1, w1, y1, c1_comm),
            (gpu_mask_2, w2, y2, c2_comm),
        ):
            for i in np.where(mask)[0]:
                third = float(u[i]) if use_replicated_linear else float(u[i] * u[i]) / float(w_val)
                A_rows.append([1.0, float(u[i]) / float(w_val), third])
                b_rows.append(max(0.0, float(y_arr[i] - c_arr[i])))
                w_rows.append(1.0 / max(float(y_arr[i]), 1.0))

        A_init = np.array(A_rows, dtype=float)
        b_init = np.array(b_rows, dtype=float)
        wt_init = np.array(w_rows, dtype=float)
        if n_gpu < 3:
            coef_lin = _solve_nnls_exact(A_init[:, :2] * wt_init[:, None], b_init * wt_init)
            f_init, c1_init, third_init = float(coef_lin[0]), float(coef_lin[1]), 0.0
        else:
            coef_q = _solve_nnls_exact(A_init * wt_init[:, None], b_init * wt_init)
            f_init, c1_init, third_init = float(coef_q[0]), float(coef_q[1]), float(coef_q[2])

        if not has_cpu:
            f_gpu, c1_u, third_u = f_init, c1_init, third_init
        else:
            allow_third = n_gpu >= 3

            def residuals(th: np.ndarray) -> np.ndarray:
                fg = float(th[0])
                c1_v = float(th[1])
                t3_v = float(th[2]) if allow_third else 0.0
                if use_replicated_linear:
                    tg1 = fg + t3_v * u + (c1_v * u) / float(w1) + c1_comm
                    tg2 = fg + t3_v * u + (c1_v * u) / float(w2) + c2_comm
                else:
                    tg1 = fg + (c1_v * u + t3_v * u * u) / float(w1) + c1_comm
                    tg2 = fg + (c1_v * u + t3_v * u * u) / float(w2) + c2_comm
                r1 = np.where(
                    gpu_mask_1,
                    (tg1 - y1) / y1,
                    np.where(cpu_mask_1, np.maximum(0.0, tg1 - y1) / y1, 0.0),
                )
                r2 = np.where(
                    gpu_mask_2,
                    (tg2 - y2) / y2,
                    np.where(cpu_mask_2, np.maximum(0.0, tg2 - y2) / y2, 0.0),
                )
                return np.concatenate([r1, r2])

            if allow_third:
                lb = np.zeros(3)
                ub = np.array([1e5, 1e5, 1e5])
                starts = [
                    np.array([f_init, c1_init, third_init]),
                    np.array([10.0, max(c1_init, 5.0) * 0.9, max(third_init, 0.5)]),
                    np.array([0.0, max(c1_init, 5.0), 0.0]),
                ]
            else:
                lb = np.zeros(2)
                ub = np.array([1e5, 1e5])
                starts = [
                    np.array([f_init, c1_init]),
                    np.array([0.0, max(c1_init, 5.0)]),
                ]

            best_x = starts[0]
            best_cost = float("inf")
            for x0 in starts:
                x, cost, _ = _projected_lm(residuals, x0, lb, ub)
                if cost < best_cost:
                    best_x, best_cost = x, cost

            f_gpu = float(best_x[0])
            c1_u = float(best_x[1])
            third_u = float(best_x[2]) if allow_third else 0.0

        d1_u = third_u if use_replicated_linear else 0.0
        c2_u = 0.0 if use_replicated_linear else third_u

        return PrefillContentionFit(
            a0_ms=a0,
            a1_ms_per_tok=a1_u / 1024.0,
            f_gpu_ms=f_gpu,
            d1_ms_per_tok=d1_u / 1024.0,
            c1_ms_per_tok=c1_u / 1024.0,
            c2_ms_per_tok2=c2_u / (1024.0 * 1024.0),
            has_cpu_floor=has_cpu,
            launch_floor_ms=launch_floor_ms,
            cpu_anchor_lens=tuple(int(lens[i]) for i in cpu_idx_w2),
            gpu_anchor_points=n_gpu,
        )

    def predict_prefill_batch(
        self,
        spec: ModelSpec,
        fit: PrefillContentionFit,
        dst_tp: int,
        prompt_lens_in_batch: Sequence[int],
        *,
        force_backend: str | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """Predict one Prefill step for a single prompt or packed multi-request batch."""
        req_lens = [int(n) for n in prompt_lens_in_batch]
        if not req_lens or any(n <= 0 for n in req_lens):
            raise ValueError(f"Expected positive prompt lengths, got {prompt_lens_in_batch!r}")
        total_tokens = sum(req_lens)
        sum_sq_tokens = sum(n * n for n in req_lens)

        cd = self.comm_model.prefill_comm_ms(spec, dst_tp, req_lens, force_backend=force_backend)
        t_cpu = fit.a0_ms + fit.a1_ms_per_tok * float(total_tokens) if fit.has_cpu_floor else 0.0
        t_gpu = (
            fit.f_gpu_ms
            + fit.d1_ms_per_tok * float(total_tokens)
            + (fit.c1_ms_per_tok * float(total_tokens) + fit.c2_ms_per_tok2 * float(sum_sq_tokens))
            / float(dst_tp)
            + cd
        )
        pred = max(t_cpu, t_gpu)
        clamped_floor = bool(fit.has_cpu_floor and t_cpu >= t_gpu)
        ratio = (t_gpu / t_cpu) if t_cpu > 0.0 else float("inf")
        if fit.has_cpu_floor and 0.85 <= ratio <= 1.15:
            regime = "knee"
        elif clamped_floor:
            regime = "cpu_bound"
        else:
            regime = "gpu_bound"

        return float(pred), {
            "total_tokens": total_tokens,
            "num_requests": len(req_lens),
            "sum_sq_tokens": sum_sq_tokens,
            "t_cpu_ms": float(t_cpu),
            "t_gpu_ms": float(t_gpu),
            "comm_dst_ms": float(cd),
            "clamped_launch_floor": clamped_floor,
            "regime": regime,
        }

    def fit_mixed_step_calibration(
        self,
        spec: ModelSpec,
        fit: PrefillContentionFit,
        engine: str,
        w1: int,
        mixed_w1: Mapping[str, Any],
        w2: int,
        mixed_w2: Mapping[str, Any],
        *,
        decode_context_w1: Mapping[int, Mapping[int, float]] | None = None,
        decode_context_w2: Mapping[int, Mapping[int, float]] | None = None,
        num_cus: int = 256,
        force_backend: str | None = None,
    ) -> MixedStepCalibration:
        """Fit engine/kernel mixed-step parameters strictly from two small-TP anchor sweeps w1 < w2."""
        if w1 >= w2:
            raise ValueError(f"Expected w1 < w2, got w1={w1}, w2={w2}")

        # 1. Empirical decode KV-read context slope multiplier (>= 1.0) from decode_context anchors.
        kv_ratios: list[float] = []
        for tp, dc in ((w1, decode_context_w1), (w2, decode_context_w2)):
            if not dc:
                continue
            for b, by_len in dc.items():
                pts = sorted((int(L), float(v)) for L, v in by_len.items())
                if len(pts) >= 2 and pts[-1][0] - pts[0][0] >= 2048:
                    lb = self.kv_model.kv_slope_lower_bound_ms_per_tok(spec, tp, int(b))
                    if lb > 1e-9:
                        emp = (pts[-1][1] - pts[0][1]) / float(pts[-1][0] - pts[0][0])
                        if emp > 0.0:
                            kv_ratios.append(emp / lb)
        kv_mult = float(np.clip(np.median(kv_ratios), 1.0, 4.0)) if kv_ratios else 1.0

        # 2. Extract single-chunk and multi-chunk residuals strictly on w1 and w2.
        n_q = spec.n_q_heads
        sc_wave_x: list[float] = []
        sc_gpu_y: list[float] = []
        true_cpu_diffs: list[float] = []
        http_offsets: list[float] = []
        cont_lpre_x: list[float] = []
        cont_y: list[float] = []
        cont_same_q_ratios: list[float] = []
        cont_tail_ratios: list[float] = []
        sg_mc_rows: list[tuple[int, int, int, float, float, list[tuple[int, int]]]] = []

        for tp, md in ((w1, mixed_w1), (w2, mixed_w2)):
            for cap_s, cr in (md.get("chunk_runs") or {}).items():
                cap = int(cap_s)
                for r in cr.get("mixed_steps") or ():
                    P = int(r["prefill_len"])
                    bd = int(r["b_d"])
                    Ld = int(r["eff_L_d_med"])
                    dec = float(r["pure_decode_ms"])
                    ttft = float(r["prefill_ttft_med_ms"])
                    clean = extract_clean_mixed_spikes(r, engine)
                    if clean is not None and len(clean) == 1:
                        obs = clean[0]
                        p0, info = self.predict_mixed_step(
                            spec, fit, tp, [(P, 0)], num_decode=bd, decode_ctx=Ld, force_backend=force_backend
                        )
                        http_offsets.append(max(0.0, ttft - obs - 0.5 * dec))
                        if info["t_gpu_ms"] > info["t_cpu_ms"] + 3.0:
                            waves = math.ceil((max(1, bd) * (n_q / float(tp))) / float(num_cus))
                            sc_wave_x.append(float(waves * Ld))
                            sc_gpu_y.append(float(obs - p0))
                        elif info["t_gpu_ms"] < info["t_cpu_ms"] - 2.0:
                            true_cpu_diffs.append(float(obs - info["t_cpu_ms"]))
                    elif clean is not None and len(clean) >= 2:
                        rem, lp = P, 0
                        chunks: list[tuple[int, int]] = []
                        while rem > 0:
                            q = min(rem, max(1, cap - bd))
                            chunks.append((q, lp))
                            rem -= q
                            lp += q
                        if len(chunks) == len(clean):
                            q0, _ = chunks[0]
                            obs0 = clean[0]
                            p0_0, _ = self.predict_mixed_step(
                                spec, fit, tp, [(q0, 0)], num_decode=bd, decode_ctx=Ld, force_backend=force_backend
                            )
                            for (q, l_pre), obs in zip(chunks[1:], clean[1:]):
                                p0, _ = self.predict_mixed_step(
                                    spec, fit, tp, [(q, l_pre)], num_decode=bd, decode_ctx=Ld, force_backend=force_backend
                                )
                                if l_pre > 0 and obs >= 0.70 * p0:
                                    cont_lpre_x.append(float(l_pre))
                                    cont_y.append(float(obs - p0))
                                    if q == q0:
                                        # Within-injection difference cancels run-level baseline offset
                                        cont_same_q_ratios.append((obs - obs0 - (p0 - p0_0)) / float(l_pre))
                                    elif q < 512:
                                        cont_tail_ratios.append((obs - p0) / float(l_pre))
                    elif engine == "sglang" and int(r["expected_chunks"]) >= 2:
                        rem, lp = P, 0
                        chunks = []
                        while rem > 0:
                            q = min(rem, max(1, cap - bd))
                            chunks.append((q, lp))
                            rem -= q
                            lp += q
                        sg_mc_rows.append((tp, bd, Ld, dec, ttft, chunks))

        gamma_wL = 0.0
        if sc_wave_x:
            xs = np.array(sc_wave_x, dtype=float)
            ys = np.array(sc_gpu_y, dtype=float)
            sl = float(np.dot(xs, ys) / max(1.0, float(np.dot(xs, xs))))
            if sl > 3e-4 and float(np.median(ys)) > 1.0:
                gamma_wL = sl

        host_ms = float(np.median(http_offsets)) if http_offsets else 0.0

        # For overlap-scheduler engines where per-chunk ITL spikes merge (SGLang),
        # extract continuation prefix cost from multi-chunk TTFT residuals on w1/w2.
        if not cont_lpre_x and sg_mc_rows:
            for tp, bd, Ld, dec, ttft, chunks in sg_mc_rows:
                waves = math.ceil((max(1, bd) * (n_q / float(tp))) / float(num_cus))
                base_sum = 0.0
                tot_lp = 0.0
                for q, l_pre in chunks:
                    p0, info = self.predict_mixed_step(
                        spec, fit, tp, [(q, l_pre)], num_decode=bd, decode_ctx=Ld, force_backend=force_backend
                    )
                    tg = info["t_gpu_ms"] + gamma_wL * float(waves * Ld)
                    base_sum += max(info["t_cpu_ms"], tg)
                    tot_lp += float(l_pre)
                if tot_lp > 0.0:
                    cont_lpre_x.append(tot_lp)
                    cont_y.append(ttft - host_ms - 0.5 * dec - base_sum)

        beta_pre = 0.0
        beta_bulk_extra = 0.0
        if cont_same_q_ratios and cont_tail_ratios:
            med_tail = float(np.median(cont_tail_ratios))
            med_same = float(np.median(cont_same_q_ratios))
            beta_pre = med_tail if med_tail > 2e-4 else 0.0
            beta_bulk_extra = max(0.0, med_same - beta_pre) if med_same > 2e-4 else 0.0
        elif cont_lpre_x:
            xs = np.array(cont_lpre_x, dtype=float)
            ys = np.array(cont_y, dtype=float)
            med_r = float(np.median(ys / np.maximum(1.0, xs)))
            if med_r > 2e-4:
                beta_pre = med_r

        cpu_shift = min(0.0, float(np.median(true_cpu_diffs))) if len(true_cpu_diffs) >= 3 else 0.0
        # Triton prefix_prefill grid-padding law: evidenced by quadratic-attention engines with
        # high TP-invariant paged-KV prefix scan cost (> 2 us/tok) on continuation chunks.
        padded_grid = bool(fit.c2_ms_per_tok2 > 1e-6 and (beta_pre + beta_bulk_extra) > 2e-3)

        return MixedStepCalibration(
            kv_context_mult=kv_mult,
            decode_in_prefill_wave_ms_per_tok=gamma_wL,
            prefix_scan_ms_per_tok=beta_pre,
            prefix_bulk_extra_ms_per_tok=beta_bulk_extra,
            padded_prefix_grid=padded_grid,
            mixed_cpu_floor_shift_ms=cpu_shift,
            host_request_overhead_ms=host_ms,
            num_cus=num_cus,
        )

    def predict_mixed_step(
        self,
        spec: ModelSpec,
        fit: PrefillContentionFit,
        dst_tp: int,
        prefill_chunks: Sequence[tuple[int, int]] | Sequence[int],
        num_decode: int = 0,
        decode_ctx: int = 1024,
        *,
        decode_step_ms: float | None = None,
        calibration: MixedStepCalibration | None = None,
        force_backend: str | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """Predict one Chunked-Prefill + Decode mixed step (exits HIP Graph into merged Eager pass).

        Args:
            prefill_chunks: sequence of (chunk_tokens, prefix_kv_len) tuples or plain chunk_tokens
                ints (assuming prefix_kv_len=0). For continuation chunks with L_pre cached tokens,
                exact causal attention work scales as n_p^2 + 2 * n_p * L_pre.
            num_decode: number of resident decode sequences advancing by 1 token in the same step.
            decode_ctx: average KV context length of resident decode sequences.
            decode_step_ms: pure-decode step latency returned if prefill_chunks is empty.
            calibration: optional small-TP MixedStepCalibration capturing decode-in-prefill
                attention waves, paged-KV prefix scan cost, and Triton prefix_prefill grid padding.
        """
        chunks: list[tuple[int, int]] = []
        for item in prefill_chunks:
            if isinstance(item, tuple):
                np_i, l_pre_i = int(item[0]), max(0, int(item[1]))
            else:
                np_i, l_pre_i = int(item), 0
            if np_i > 0:
                chunks.append((np_i, l_pre_i))

        bd = max(0, int(num_decode))
        if not chunks:
            if decode_step_ms is None:
                raise ValueError("decode_step_ms is required when prefill_chunks is empty")
            return float(decode_step_ms), {
                "total_tokens": bd,
                "prefill_tokens": 0,
                "num_decode": bd,
                "exits_cudagraph": False,
                "regime": "pure_decode",
            }

        cal = calibration or MixedStepCalibration()
        prefill_tokens = sum(n for n, _ in chunks)
        total_tokens = prefill_tokens + bd
        max_q = max(n for n, _ in chunks)
        sum_sq_eff = 0
        for n, l_pre in chunks:
            if cal.padded_prefix_grid and len(chunks) >= 2 and l_pre > 0 and n >= 2:
                # Triton prefix_prefill launches cdiv(max_q, BLOCK_M) M-blocks per sequence and
                # runs the L_pre paged-KV loop before checking block_start_loc < q_i.
                sum_sq_eff += n * n + 2 * max_q * l_pre
            else:
                sum_sq_eff += n * n + 2 * n * l_pre
        comm_lens = [n for n, _ in chunks] + ([1] * bd)

        cd = self.comm_model.prefill_comm_ms(spec, dst_tp, comm_lens, force_backend=force_backend)
        max_lpre = max(
            (l_pre for n, l_pre in chunks if (not cal.padded_prefix_grid) or n >= 2),
            default=0,
        )
        bulk_frac = min(1.0, float(prefill_tokens) / 1024.0)
        eff_beta_pre = cal.prefix_scan_ms_per_tok + cal.prefix_bulk_extra_ms_per_tok * bulk_frac
        prefix_scan_ms = eff_beta_pre * float(max_lpre)
        eff_ctx = max(1, int(decode_ctx))
        t_kv = self.kv_model.decode_kv_ms(spec, dst_tp, bd, eff_ctx) if bd > 0 else 0.0
        dec_wave_ms = 0.0
        if bd > 0 and cal.decode_in_prefill_wave_ms_per_tok > 0.0:
            waves = math.ceil((bd * (spec.n_q_heads / float(dst_tp))) / float(max(1, cal.num_cus)))
            dec_wave_ms = cal.decode_in_prefill_wave_ms_per_tok * float(waves * eff_ctx)

        t_cpu_base = fit.a0_ms + fit.a1_ms_per_tok * float(total_tokens) if fit.has_cpu_floor else 0.0
        t_cpu = max(0.0, t_cpu_base + cal.mixed_cpu_floor_shift_ms) + prefix_scan_ms if fit.has_cpu_floor else 0.0
        t_gpu = (
            fit.f_gpu_ms
            + fit.d1_ms_per_tok * float(total_tokens)
            + (fit.c1_ms_per_tok * float(total_tokens) + fit.c2_ms_per_tok2 * float(sum_sq_eff))
            / float(dst_tp)
            + cd
            + t_kv
            + dec_wave_ms
            + prefix_scan_ms
        )
        pred = max(t_cpu, t_gpu)
        clamped_floor = bool(fit.has_cpu_floor and t_cpu >= t_gpu)
        ratio = (t_gpu / t_cpu) if t_cpu > 0.0 else float("inf")
        if fit.has_cpu_floor and 0.85 <= ratio <= 1.15:
            regime = "knee"
        elif clamped_floor:
            regime = "cpu_bound"
        else:
            regime = "gpu_bound"

        return float(pred), {
            "total_tokens": total_tokens,
            "prefill_tokens": prefill_tokens,
            "num_decode": bd,
            "num_prefill_reqs": len(chunks),
            "sum_sq_eff": sum_sq_eff,
            "t_cpu_ms": float(t_cpu),
            "t_gpu_ms": float(t_gpu),
            "comm_dst_ms": float(cd),
            "decode_kv_ms": float(t_kv),
            "decode_wave_ms": float(dec_wave_ms),
            "prefix_scan_ms": float(prefix_scan_ms),
            "clamped_launch_floor": clamped_floor,
            "exits_cudagraph": True,
            "regime": regime,
        }

    def predict_prefill(
        self,
        spec: ModelSpec,
        w1: int,
        prefill_w1: Mapping[int, float],
        w2: int,
        prefill_w2: Mapping[int, float],
        dst_tp: int,
        prompt_lens: Iterable[int],
        *,
        non_negative_guardrails: bool = True,
        launch_floor_guardrail: bool = True,
        force_backend: str | None = None,
    ) -> tuple[dict[int, float], dict[str, Any]]:
        """Predict Prefill latency at arbitrary prompt_lens via explicit CPU/GPU contention."""
        del non_negative_guardrails  # contention parameters are always physically non-negative
        fit = self.fit_prefill_contention(
            spec,
            w1,
            prefill_w1,
            w2,
            prefill_w2,
            launch_floor_guardrail=launch_floor_guardrail,
            force_backend=force_backend,
        )
        preds: dict[int, float] = {}
        per_len: dict[int, dict[str, Any]] = {}
        for n in prompt_lens:
            pred, info = self.predict_prefill_batch(
                spec, fit, dst_tp, [int(n)], force_backend=force_backend
            )
            preds[int(n)] = pred
            per_len[int(n)] = info

        diag = {
            "launch_floor_ms": fit.launch_floor_ms,
            "fit": {
                "a0_ms": fit.a0_ms,
                "a1_ms_per_ktok": fit.a1_ms_per_tok * 1024.0,
                "f_gpu_ms": fit.f_gpu_ms,
                "d1_ms_per_ktok": fit.d1_ms_per_tok * 1024.0,
                "c1_ms_per_ktok": fit.c1_ms_per_tok * 1024.0,
                "c2_ms_per_ktok2": fit.c2_ms_per_tok2 * 1024.0 * 1024.0,
                "cpu_anchor_lens": list(fit.cpu_anchor_lens),
                "gpu_anchor_points": fit.gpu_anchor_points,
            },
            "per_len": per_len,
        }
        return preds, diag

    def predict_prefill_packed(
        self,
        spec: ModelSpec,
        w1: int,
        prefill_w1: Mapping[int, float],
        w2: int,
        prefill_w2: Mapping[int, float],
        dst_tp: int,
        batches_of_lens: Sequence[Sequence[int]],
        *,
        launch_floor_guardrail: bool = True,
        force_backend: str | None = None,
    ) -> tuple[list[float], dict[str, Any]]:
        """Predict packed multi-request Prefill steps from single-request anchor sweeps."""
        fit = self.fit_prefill_contention(
            spec,
            w1,
            prefill_w1,
            w2,
            prefill_w2,
            launch_floor_guardrail=launch_floor_guardrail,
            force_backend=force_backend,
        )
        preds: list[float] = []
        details: list[dict[str, Any]] = []
        for req_lens in batches_of_lens:
            pred, info = self.predict_prefill_batch(
                spec, fit, dst_tp, req_lens, force_backend=force_backend
            )
            preds.append(pred)
            details.append(info)
        return preds, {"fit": fit, "per_batch": details}

    def predict_prefill_pointwise_legacy(
        self,
        spec: ModelSpec,
        w1: int,
        prefill_w1: Mapping[int, float],
        w2: int,
        prefill_w2: Mapping[int, float],
        dst_tp: int,
        prompt_lens: Iterable[int],
        *,
        non_negative_guardrails: bool = True,
        launch_floor_guardrail: bool = True,
        force_backend: str | None = None,
    ) -> tuple[dict[int, float], dict[str, Any]]:
        """Legacy per-length dual-anchor Prefill transfer (kept for baseline comparison)."""
        lens = list(prompt_lens)
        n_min = min(lens)
        launch_floor_ms: float | None = None
        if launch_floor_guardrail and prefill_w2[n_min] >= 0.95 * prefill_w1[n_min]:
            launch_floor_ms = float(prefill_w2[n_min])

        preds: dict[int, float] = {}
        per_len: dict[int, dict[str, float | bool]] = {}
        for n in lens:
            c1 = self.comm_model.prefill_comm_ms(spec, w1, n, force_backend=force_backend)
            c2 = self.comm_model.prefill_comm_ms(spec, w2, n, force_backend=force_backend)
            cd = self.comm_model.prefill_comm_ms(spec, dst_tp, n, force_backend=force_backend)
            f, W, flags = decompose_dual_width(
                w1,
                prefill_w1[n] - c1,
                w2,
                prefill_w2[n] - c2,
                non_negative_guardrails=non_negative_guardrails,
            )
            pred = f + W / float(dst_tp) + cd
            clamped_floor = False
            if launch_floor_ms is not None and pred < launch_floor_ms:
                pred = launch_floor_ms
                clamped_floor = True
            preds[n] = float(pred)
            per_len[n] = {
                "f_ms": f,
                "W_ms": W,
                "comm_w1_ms": c1,
                "comm_w2_ms": c2,
                "comm_dst_ms": cd,
                "clamped_launch_floor": clamped_floor,
                **flags,
            }
        return preds, {"launch_floor_ms": launch_floor_ms, "per_len": per_len}

    def predict_context(
        self,
        spec: ModelSpec,
        tp: int,
        batch: int,
        pts_by_len: Mapping[int, float],
        anchor_lo: int,
        anchor_hi: int,
        target_len: int,
        *,
        use_hbm_lower_bound: bool = True,
    ) -> tuple[float, dict[str, Any]]:
        """Two-point linear context extrapolation anchored at anchor_hi (>=4k recommended)."""
        if anchor_lo >= anchor_hi:
            raise ValueError(f"Expected anchor_lo < anchor_hi, got {anchor_lo} >= {anchor_hi}")
        raw_slope = (pts_by_len[anchor_hi] - pts_by_len[anchor_lo]) / float(anchor_hi - anchor_lo)
        lb = self.kv_model.kv_slope_lower_bound_ms_per_tok(spec, tp, batch)
        slope = raw_slope
        clamped = False
        if use_hbm_lower_bound and slope < lb:
            slope = lb
            clamped = True
        pred = pts_by_len[anchor_hi] + slope * float(target_len - anchor_hi)
        return float(pred), {
            "raw_slope_ms_per_ktok": raw_slope * 1000.0,
            "used_slope_ms_per_ktok": slope * 1000.0,
            "hbm_lb_ms_per_ktok": lb * 1000.0,
            "clamped_hbm_lb": clamped,
        }

    @staticmethod
    def _interp_batch(steps_by_batch: Mapping[int, float], batch: int) -> float:
        b = max(1, int(batch))
        if b in steps_by_batch:
            return float(steps_by_batch[b])
        bs = sorted(steps_by_batch)
        if b <= bs[0]:
            return float(steps_by_batch[bs[0]])
        if b >= bs[-1]:
            if len(bs) >= 2:
                slope = (steps_by_batch[bs[-1]] - steps_by_batch[bs[-2]]) / float(bs[-1] - bs[-2])
                return float(steps_by_batch[bs[-1]] + max(0.0, slope) * (b - bs[-1]))
            return float(steps_by_batch[bs[-1]])
        return float(np.interp(b, bs, [steps_by_batch[x] for x in bs]))

    def predict_decode_topology(
        self,
        spec: ModelSpec,
        w1: int,
        steps_w1: Mapping[int, float],
        w2: int,
        steps_w2: Mapping[int, float],
        dst: Topology,
        total_batches: Iterable[int],
        *,
        seq_len: int = 1024,
        per_rank_batches: Mapping[int, int] | None = None,
        use_graph_padding: bool = True,
        strip_kv: bool = True,
        non_negative_guardrails: bool = True,
        monotone_anchor_smooth: bool = False,
        force_backend: str | None = None,
    ) -> tuple[dict[int, float], dict[str, Any]]:
        """Cross-topology (tp, dp, ep) decode transfer from two small DP=1 anchors w1 < w2.

        Strips anchor comm & KV at effective total batch B_eff = dp * b_rank_eff,
        decomposes T_core(w, B_eff) = f + W / w, splits W analytically via ModelSpec
        into attention_tp-sharded (alpha * W / dst.tp) and EP-sharded ((1 - alpha) * W / dst_ep),
        and restores target (dst.tp, dst.dp, dst_ep) KV + collective communication.
        Reduces identically to predict_decode when dst.dp == 1.
        """
        s1 = enforce_monotone_non_decreasing(steps_w1) if monotone_anchor_smooth else steps_w1
        s2 = enforce_monotone_non_decreasing(steps_w2) if monotone_anchor_smooth else steps_w2
        dst_tp = int(dst.tp)
        dst_dp = int(dst.dp)
        dst_ep = dst.effective_ep(spec)

        preds: dict[int, float] = {}
        per_batch: dict[int, dict[str, float | bool | int]] = {}
        for b_tot in total_batches:
            b_t = max(1, int(b_tot))
            b_rank = (
                int(per_rank_batches[b_t])
                if per_rank_batches is not None and b_t in per_rank_batches
                else max(1, math.ceil(b_t / float(dst_dp)))
            )
            b_rank_eff = spec.padded_decode_batch(b_rank) if use_graph_padding else b_rank
            b_eff_total = b_rank_eff * dst_dp

            # Anchor lookup at the MoE total batch B_eff_total (when dp==1, b_eff_total == b_rank_eff)
            t1_obs = self._interp_batch(s1, b_eff_total)
            t2_obs = self._interp_batch(s2, b_eff_total)
            ep1 = w1 if spec.is_moe else 1
            ep2 = w2 if spec.is_moe else 1
            c1 = self.comm_model.decode_comm_topology_ms(
                spec, w1, 1, ep1, b_eff_total, per_rank_batch=b_eff_total,
                use_graph_padding=False, mode="graph", force_backend=force_backend,
            )
            c2 = self.comm_model.decode_comm_topology_ms(
                spec, w2, 1, ep2, b_eff_total, per_rank_batch=b_eff_total,
                use_graph_padding=False, mode="graph", force_backend=force_backend,
            )
            kv1 = self.kv_model.decode_kv_ms(spec, w1, b_eff_total, seq_len) if strip_kv else 0.0
            kv2 = self.kv_model.decode_kv_ms(spec, w2, b_eff_total, seq_len) if strip_kv else 0.0
            f, W, flags = decompose_dual_width(
                w1,
                t1_obs - c1 - kv1,
                w2,
                t2_obs - c2 - kv2,
                non_negative_guardrails=non_negative_guardrails,
            )

            alpha = spec.attn_tp_weight_fraction(b_eff_total)
            w_tp_part = (alpha * W) / float(dst_tp)
            if dst_tp < w1:
                # Below-anchor TP-sharded weight HBM roofline: when extrapolating below the
                # smallest anchor TP (e.g. TP2 -> TP1), unsharded FP8 linear + MLA + LM-head
                # weights burst above the kernel-launch floor seen at TP >= w1 (verified by
                # 4-GPU TP4/DP1 -> TP2/DP2 -> TP1/DP4 traces).
                tp_bytes = spec.tp_sharded_weight_bytes()
                if tp_bytes > 0.0:
                    # Small-M FP8 linear + MLA effective HBM bandwidth (~45% of peak,
                    # measured directly on 4-GPU TP2/DP2 -> TP1/DP4 trace: 4.12 GB / 1.151 ms = 3.58 TB/s).
                    hbm_eff_gbps = 0.45 * self.kv_model.hbm_peak_gbps
                    w_tp_hbm_floor_ms = (tp_bytes / (hbm_eff_gbps * 1e9)) * 1000.0 / float(dst_tp)
                    w_tp_part = max(w_tp_part, w_tp_hbm_floor_ms)
            w_ep_part = ((1.0 - alpha) * W) / float(dst_ep) if spec.is_moe else 0.0
            kvd = self.kv_model.decode_kv_ms(spec, dst_tp, b_rank_eff, seq_len) if strip_kv else 0.0
            cd = self.comm_model.decode_comm_topology_ms(
                spec, dst_tp, dst_dp, dst_ep, b_eff_total, per_rank_batch=b_rank_eff,
                use_graph_padding=False, mode="graph", force_backend=force_backend,
            )
            pred = f + w_tp_part + w_ep_part + kvd + cd
            preds[b_t] = float(pred)
            per_batch[b_t] = {
                "b_rank": b_rank,
                "b_rank_eff": b_rank_eff,
                "b_eff_total": b_eff_total,
                "f_ms": f,
                "W_ms": W,
                "alpha_attn_tp": alpha,
                "w_tp_ms": w_tp_part,
                "w_ep_ms": w_ep_part,
                "comm_dst_ms": cd,
                "kv_dst_ms": kvd,
                **flags,
            }
        return preds, {"topology": (dst_tp, dst_dp, dst_ep), "per_batch": per_batch}

    def predict_prefill_topology(
        self,
        spec: ModelSpec,
        fit: PrefillContentionFit,
        dst: Topology,
        rank_prompt_lens: int | Sequence[int],
        *,
        total_tokens_all_dp: int | None = None,
        force_backend: str | None = None,
        device_only: bool = False,
    ) -> tuple[float, dict[str, Any]]:
        """Cross-topology (tp, dp, ep) prefill step latency from a DP=1 PrefillContentionFit.

        Separates attention_tp-sharded compute (operating on the busiest DP rank's tokens
        rank_prompt_lens) from EP-sharded MoE compute (operating on total_tokens_all_dp across
        all DP ranks), and adds TP AR + DP AG/RS (or EP All-to-All).
        """
        if isinstance(rank_prompt_lens, Sequence):
            lens = [int(x) for x in rank_prompt_lens if int(x) > 0]
        else:
            val = int(rank_prompt_lens)
            lens = [val] if val > 0 else []
        if not lens:
            return 0.0, {"n_rank": 0, "n_total": 0, "regime": "empty"}

        dst_tp = int(dst.tp)
        dst_dp = int(dst.dp)
        dst_ep = dst.effective_ep(spec)
        n_rank = sum(lens)
        s2_rank = sum(n * n for n in lens)
        n_total = n_rank if total_tokens_all_dp is None else max(n_rank, int(total_tokens_all_dp))

        alpha_p = spec.attn_tp_prefill_fraction()
        lin_tp = (alpha_p * fit.c1_ms_per_tok * float(n_rank)) / float(dst_tp)
        lin_ep = (
            ((1.0 - alpha_p) * fit.c1_ms_per_tok * float(n_total)) / float(dst_ep)
            if spec.is_moe
            else 0.0
        )
        quad_tp = (fit.c2_ms_per_tok2 * float(s2_rank)) / float(dst_tp)
        cd = self.comm_model.prefill_comm_topology_ms(
            spec,
            dst_tp,
            dst_dp,
            dst_ep,
            lens,
            total_tokens_all_dp=n_total,
            mode="eager",
            force_backend=force_backend,
        )
        t_gpu = fit.f_gpu_ms + fit.d1_ms_per_tok * float(n_rank) + lin_tp + lin_ep + quad_tp + cd
        t_cpu = (fit.a0_ms + fit.a1_ms_per_tok * float(n_rank)) if fit.has_cpu_floor else 0.0
        pred = t_gpu if device_only else max(t_cpu, t_gpu)
        clamped_floor = bool((not device_only) and fit.has_cpu_floor and t_cpu >= t_gpu)
        return float(pred), {
            "topology": (dst_tp, dst_dp, dst_ep),
            "n_rank": n_rank,
            "n_total": n_total,
            "alpha_prefill_tp": alpha_p,
            "t_cpu_ms": t_cpu,
            "t_gpu_ms": t_gpu,
            "comm_dst_ms": cd,
            "clamped_launch_floor": clamped_floor,
        }

    def predict_mixed_step_topology(
        self,
        spec: ModelSpec,
        fit: PrefillContentionFit,
        dst: Topology,
        rank_prefill_chunks: Sequence[tuple[int, int]] | Sequence[int],
        *,
        total_prefill_tokens: int | None = None,
        num_decode_total: int = 0,
        num_decode_rank: int | None = None,
        decode_ctx: int = 1024,
        decode_step_ms: float | None = None,
        calibration: MixedStepCalibration | None = None,
        force_backend: str | None = None,
        device_only: bool = False,
    ) -> tuple[float, dict[str, Any]]:
        """Cross-topology (tp, dp, ep) mixed Chunked-Prefill + Decode step prediction."""
        if dst.dp == 1 and not device_only:
            return self.predict_mixed_step(
                spec,
                fit,
                dst.tp,
                rank_prefill_chunks,
                num_decode=num_decode_total,
                decode_ctx=decode_ctx,
                decode_step_ms=decode_step_ms,
                calibration=calibration,
                force_backend=force_backend,
            )

        chunks: list[tuple[int, int]] = []
        for item in rank_prefill_chunks:
            if isinstance(item, tuple):
                np_i, l_pre_i = int(item[0]), max(0, int(item[1]))
            else:
                np_i, l_pre_i = int(item), 0
            if np_i > 0:
                chunks.append((np_i, l_pre_i))

        bd_tot = max(0, int(num_decode_total))
        if not chunks:
            if decode_step_ms is None:
                raise ValueError("decode_step_ms is required when prefill chunks are empty")
            return float(decode_step_ms), {
                "topology": (dst.tp, dst.dp, dst.effective_ep(spec)),
                "exits_cudagraph": False,
                "regime": "pure_decode",
            }

        cal = calibration or MixedStepCalibration()
        dst_tp = int(dst.tp)
        dst_dp = int(dst.dp)
        dst_ep = dst.effective_ep(spec)
        bd_rank = int(num_decode_rank) if num_decode_rank is not None else (
            max(1, math.ceil(bd_tot / float(dst_dp))) if bd_tot > 0 else 0
        )
        prefill_rank = sum(n for n, _ in chunks)
        prefill_all = prefill_rank if total_prefill_tokens is None else max(prefill_rank, int(total_prefill_tokens))
        n_rank = prefill_rank + bd_rank
        n_total = prefill_all + bd_tot

        max_q = max(n for n, _ in chunks)
        sum_sq_eff = 0
        for n, l_pre in chunks:
            if cal.padded_prefix_grid and len(chunks) >= 2 and l_pre > 0 and n >= 2:
                sum_sq_eff += n * n + 2 * max_q * l_pre
            else:
                sum_sq_eff += n * n + 2 * n * l_pre

        comm_rank_lens = [n for n, _ in chunks] + ([1] * bd_rank)
        cd = self.comm_model.prefill_comm_topology_ms(
            spec,
            dst_tp,
            dst_dp,
            dst_ep,
            comm_rank_lens,
            total_tokens_all_dp=n_total,
            mode="eager",
            force_backend=force_backend,
        )

        alpha_p = spec.attn_tp_prefill_fraction()
        lin_tp = (alpha_p * fit.c1_ms_per_tok * float(n_rank)) / float(dst_tp)
        lin_ep = (
            ((1.0 - alpha_p) * fit.c1_ms_per_tok * float(n_total)) / float(dst_ep)
            if spec.is_moe
            else 0.0
        )
        quad_tp = (fit.c2_ms_per_tok2 * float(sum_sq_eff)) / float(dst_tp)

        max_lpre = max(
            (l_pre for n, l_pre in chunks if (not cal.padded_prefix_grid) or n >= 2),
            default=0,
        )
        bulk_frac = min(1.0, float(prefill_rank) / 1024.0)
        eff_beta_pre = cal.prefix_scan_ms_per_tok + cal.prefix_bulk_extra_ms_per_tok * bulk_frac
        prefix_scan_ms = eff_beta_pre * float(max_lpre)
        eff_ctx = max(1, int(decode_ctx))
        t_kv = self.kv_model.decode_kv_ms(spec, dst_tp, bd_rank, eff_ctx) if bd_rank > 0 else 0.0
        dec_wave_ms = 0.0
        if bd_rank > 0 and cal.decode_in_prefill_wave_ms_per_tok > 0.0:
            waves = math.ceil((bd_rank * (spec.n_q_heads / float(dst_tp))) / float(max(1, cal.num_cus)))
            dec_wave_ms = cal.decode_in_prefill_wave_ms_per_tok * float(waves * eff_ctx)

        t_cpu_base = fit.a0_ms + fit.a1_ms_per_tok * float(n_rank) if fit.has_cpu_floor else 0.0
        t_cpu = max(0.0, t_cpu_base + cal.mixed_cpu_floor_shift_ms) + prefix_scan_ms if fit.has_cpu_floor else 0.0
        t_gpu = (
            fit.f_gpu_ms
            + fit.d1_ms_per_tok * float(n_rank)
            + lin_tp
            + lin_ep
            + quad_tp
            + cd
            + t_kv
            + dec_wave_ms
            + prefix_scan_ms
        )
        pred = t_gpu if device_only else max(t_cpu, t_gpu)
        return float(pred), {
            "topology": (dst_tp, dst_dp, dst_ep),
            "n_rank": n_rank,
            "n_total": n_total,
            "t_cpu_ms": t_cpu,
            "t_gpu_ms": t_gpu,
            "comm_dst_ms": cd,
            "exits_cudagraph": True,
        }
