"""Pure-CPU unit tests for tp_transfer_law (0 GPU, zero external data dependency)."""

from __future__ import annotations

from pathlib import Path
import pytest

from tp_transfer_law import (
    AnalyticalCommModel,
    AnalyticalKVModel,
    AnchorMeasurement,
    DualAnchorTransferModel,
    ModelSpec,
    build_inferasim_anchor,
    decompose_dual_width,
    enforce_monotone_non_decreasing,
    validate_anchor_pair,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
COMM_PROFILE = REPO_ROOT / "profiles" / "comm_mi355.json"
MODEL_PROFILES = REPO_ROOT / "profiles" / "models.json"


def _make_model(bw_source: str = "local_aiter") -> DualAnchorTransferModel:
    return DualAnchorTransferModel.from_hardware_profile(COMM_PROFILE, bw_source=bw_source)


def test_anchor_identity_exact_decode_and_prefill() -> None:
    """Predicting at either anchor width w1 or w2 must recover the exact anchor measurement."""
    spec = ModelSpec.load_profile(MODEL_PROFILES, "qwen3_32b_vllm")
    model = _make_model()
    batches = [1, 4, 8, 16, 64]
    # Construct synthetic anchors with f > 0, W > 0 + true nonlinear comm + KV
    s2 = {b: 1.8 + 10.5 / 2 + model.comm_model.decode_comm_ms(spec, 2, b) + model.kv_model.decode_kv_ms(spec, 2, b, 1024) for b in batches}
    s4 = {b: 1.8 + 10.5 / 4 + model.comm_model.decode_comm_ms(spec, 4, b) + model.kv_model.decode_kv_ms(spec, 4, b, 1024) for b in batches}

    pred_at_2, _ = model.predict_decode(spec, 2, s2, 4, s4, 2, batches, seq_len=1024)
    pred_at_4, _ = model.predict_decode(spec, 2, s2, 4, s4, 4, batches, seq_len=1024)
    for b in batches:
        assert pred_at_2[b] == pytest.approx(s2[b], rel=1e-9)
        assert pred_at_4[b] == pytest.approx(s4[b], rel=1e-9)

    lens = [128, 1024, 4096]
    p2 = {n: 15.0 + 0.08 * n / 2 + model.comm_model.prefill_comm_ms(spec, 2, n) for n in lens}
    p4 = {n: 15.0 + 0.08 * n / 4 + model.comm_model.prefill_comm_ms(spec, 4, n) for n in lens}
    pp_at_2, _ = model.predict_prefill(spec, 2, p2, 4, p4, 2, lens)
    pp_at_4, _ = model.predict_prefill(spec, 2, p2, 4, p4, 4, lens)
    for n in lens:
        assert pp_at_2[n] == pytest.approx(p2[n], rel=1e-9)
        assert pp_at_4[n] == pytest.approx(p4[n], rel=1e-9)


def test_exact_recovery_under_nonlinear_comm_jump() -> None:
    """Stripping nonlinear comm must exactly recover TP8 from TP1 + TP2 anchors."""
    spec = ModelSpec.load_profile(MODEL_PROFILES, "qwen3_32b_vllm")
    model = _make_model("table19")
    batches = [1, 8, 64]

    def synth_decode(tp: int, b: int) -> float:
        return (
            (1.5 + 0.05 * b)
            + (9.0 + 0.1 * b) / tp
            + model.comm_model.decode_comm_ms(spec, tp, b)
            + model.kv_model.decode_kv_ms(spec, tp, b, 1024)
        )

    s1 = {b: synth_decode(1, b) for b in batches}
    s2 = {b: synth_decode(2, b) for b in batches}
    s8_true = {b: synth_decode(8, b) for b in batches}

    s8_pred, _ = model.predict_decode(spec, 1, s1, 2, s2, 8, batches, seq_len=1024)
    for b in batches:
        assert s8_pred[b] == pytest.approx(s8_true[b], rel=1e-9)


def test_non_negative_guardrails() -> None:
    # Wider anchor slower -> W clamped to 0, f anchored to t2
    f, W, flags = decompose_dual_width(2, 10.0, 4, 11.0, non_negative_guardrails=True)
    assert W == 0.0 and f == 11.0 and flags["clamped_W"] is True and flags["clamped_f"] is False

    # Super-linear speedup -> f clamped to 0, W anchored to t2 * w2
    f, W, flags = decompose_dual_width(2, 20.0, 4, 8.0, non_negative_guardrails=True)
    assert f == 0.0 and W == 32.0 and flags["clamped_f"] is True and flags["clamped_W"] is False


def test_prefill_launch_floor_guardrail() -> None:
    """When n_min is already CPU-launch-saturated, prediction cannot dip below launch floor."""
    spec = ModelSpec.load_profile(MODEL_PROFILES, "qwen3_32b_vllm")
    model = _make_model()
    p1 = {128: 23.25, 256: 27.86, 4096: 299.37}
    p2 = {128: 25.85, 256: 27.44, 4096: 254.21}
    preds, diag = model.predict_prefill(spec, 1, p1, 2, p2, 4, [128, 256, 4096], launch_floor_guardrail=True)
    assert diag["launch_floor_ms"] == pytest.approx(25.85)
    assert preds[256] >= 25.85
    assert diag["per_len"][256]["clamped_launch_floor"] is True


def test_context_hbm_slope_lower_bound() -> None:
    spec = ModelSpec.load_profile(MODEL_PROFILES, "qwen3_32b_vllm")
    model = _make_model()
    # Artificially flat MALL-cached slope between 1k and 2k (0.05 ms/kTok < 0.262 ms/kTok HBM peak LB)
    pts = {1024: 10.0, 2048: 10.05}
    pred, diag = model.predict_context(spec, tp=2, batch=16, pts_by_len=pts, anchor_lo=1024, anchor_hi=2048, target_len=32768)
    assert diag["clamped_hbm_lb"] is True
    assert diag["used_slope_ms_per_ktok"] == pytest.approx(diag["hbm_lb_ms_per_ktok"])
    assert pred > 10.05 + 0.05 * 30.0


def test_monotone_smoothing_and_boundary_diagnostics() -> None:
    dipped = {1: 6.67, 2: 6.34, 3: 6.42, 4: 6.50, 5: 7.00, 8: 7.14}
    smoothed = enforce_monotone_non_decreasing(dipped)
    vals = [smoothed[k] for k in sorted(smoothed)]
    assert vals == sorted(vals)
    # Normal anchor endpoints are preserved intact; dipped interior points are linearly interpolated
    assert smoothed[1] == pytest.approx(6.67)
    assert smoothed[5] == pytest.approx(7.00)
    assert smoothed[3] == pytest.approx(0.5 * (6.67 + 7.00))

    # Already monotone curves must remain completely unchanged
    clean = {1: 4.5, 4: 5.0, 16: 6.2}
    assert enforce_monotone_non_decreasing(clean) == clean

    # Tail dips clamp cleanly to the running maximum
    tail_dip = {1: 5.0, 4: 6.0, 8: 5.8}
    assert enforce_monotone_non_decreasing(tail_dip)[8] == pytest.approx(6.0)

    model = _make_model()
    warnings = model.diagnose_decode_anchors(2, {1: 6.68, 2: 6.84}, 4, {1: 6.30, 2: 6.00})
    assert len(warnings) == 2  # both flat-b1 MoE warning and non-monotonic dip warning


def test_validate_anchor_pair_rejects_mismatches() -> None:
    base = dict(
        model="/models/qwen", engine="vllm", dtype="bfloat16", dp=1, prefix_caching=False,
        cudagraph_capture_sizes=(1, 2, 4), decode_prompt_len=1024,
        decode_batch={1: 10.0, 4: 12.0}, prefill={128: 25.0, 4096: 200.0},
        decode_context={}, min_overlap_steps=30,
    )
    a2 = AnchorMeasurement(tp=2, **base)
    a4 = AnchorMeasurement(tp=4, **base)
    validate_anchor_pair(a2, a4)

    with pytest.raises(ValueError, match="Prefix/radix caching"):
        validate_anchor_pair(a2, AnchorMeasurement(tp=4, **{**base, "prefix_caching": True}))
    with pytest.raises(ValueError, match="engine"):
        validate_anchor_pair(a2, AnchorMeasurement(tp=4, **{**base, "engine": "sglang"}))
    with pytest.raises(ValueError, match="overlap"):
        validate_anchor_pair(a2, AnchorMeasurement(tp=4, **{**base, "min_overlap_steps": 8}))


def test_inferasim_anchor_export_schema() -> None:
    out = build_inferasim_anchor(
        tp=8, ep=1, kv_cache_dtype="bf16", capture_sizes=[1, 4, 16],
        decode_by_batch={1: 4.3, 4: 4.8, 16: 6.5},
        prefill_by_len={512: 28.0, 1024: 33.0, 4096: 93.0, 16384: 382.0},
    )
    assert out["meta"]["tp"] == 8 and out["meta"]["prefix_caching"] is False
    assert len(out["sweep"]) == 3
    assert out["meta"]["prefill_anchor"]["curve_fit"]["fixed_ms"] > 0.0
