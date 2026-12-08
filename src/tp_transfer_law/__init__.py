"""Dual-anchor TP transfer law with analytical communication & KV stripping."""

from .baselines import (
    predict_decode_appendix_b1,
    predict_decode_eq1,
    predict_decode_naive_dual_width,
    predict_prefill_naive_dual_width,
    predict_prefill_paper_quadratic,
)
from .comm import AnalyticalCommModel, AnalyticalKVModel
from .inferasim_bridge import build_inferasim_anchor
from .model import DualAnchorTransferModel, decompose_dual_width, enforce_monotone_non_decreasing
from .schema import AnchorMeasurement, ModelSpec, load_measurement, validate_anchor_pair

__all__ = [
    "AnalyticalCommModel",
    "AnalyticalKVModel",
    "AnchorMeasurement",
    "DualAnchorTransferModel",
    "ModelSpec",
    "build_inferasim_anchor",
    "decompose_dual_width",
    "enforce_monotone_non_decreasing",
    "load_measurement",
    "predict_decode_appendix_b1",
    "predict_decode_eq1",
    "predict_decode_naive_dual_width",
    "predict_prefill_naive_dual_width",
    "predict_prefill_paper_quadratic",
    "validate_anchor_pair",
]
