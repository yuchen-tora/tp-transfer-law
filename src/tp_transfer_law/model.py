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

from pathlib import Path
from typing import Any, Iterable, Mapping

from .comm import AnalyticalCommModel, AnalyticalKVModel
from .schema import ModelSpec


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

        diag = {
            "launch_floor_ms": launch_floor_ms,
            "per_len": per_len,
        }
        return preds, diag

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
