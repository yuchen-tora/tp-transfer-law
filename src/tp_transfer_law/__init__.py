"""Dual-anchor TP transfer law with analytical communication & KV stripping."""

from .baselines import (
    predict_decode_appendix_b1,
    predict_decode_eq1,
    predict_decode_naive_dual_width,
    predict_prefill_naive_dual_width,
    predict_prefill_paper_quadratic,
)
from .comm import AnalyticalCommModel, AnalyticalKVModel
from .inferasim_bridge import build_inferasim_anchor, patch_inferasim_des_mixed_step
from .model import (
    DualAnchorTransferModel,
    MixedStepCalibration,
    PrefillContentionFit,
    decompose_dual_width,
    enforce_monotone_non_decreasing,
    extract_clean_mixed_spikes,
)
from .schema import AnchorMeasurement, ModelSpec, Topology, load_measurement, validate_anchor_pair

__all__ = [
    "AnalyticalCommModel",
    "AnalyticalKVModel",
    "AnchorMeasurement",
    "DualAnchorTransferModel",
    "MixedStepCalibration",
    "ModelSpec",
    "PrefillContentionFit",
    "Topology",
    "build_inferasim_anchor",
    "decompose_dual_width",
    "enforce_monotone_non_decreasing",
    "extract_clean_mixed_spikes",
    "load_measurement",
    "patch_inferasim_des_mixed_step",
    "predict_decode_appendix_b1",
    "predict_decode_eq1",
    "predict_decode_naive_dual_width",
    "predict_prefill_naive_dual_width",
    "predict_prefill_paper_quadratic",
    "validate_anchor_pair",
]
