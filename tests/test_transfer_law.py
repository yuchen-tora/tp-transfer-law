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


def test_prefill_contention_arbitrary_lengths_and_knee() -> None:
    """Contention model must recover synthetic CPU/GPU knee, rising CPU floor, and unseen lengths."""
    spec = ModelSpec.load_profile(MODEL_PROFILES, "qwen3_32b_vllm")
    model = _make_model()
    anchor_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    a0, a1_k = 90.0, 4.0
    f_gpu, c1_k, c2_k = 12.0, 56.0, 4.0

    def synth(tp: int, n: int) -> float:
        u = n / 1024.0
        t_cpu = a0 + a1_k * u
        t_gpu = f_gpu + (c1_k * u + c2_k * u * u) / tp + model.comm_model.prefill_comm_ms(spec, tp, n)
        return max(t_cpu, t_gpu)

    p2 = {n: synth(2, n) for n in anchor_lens}
    p4 = {n: synth(4, n) for n in anchor_lens}
    unseen_lens = [768, 1536, 3072, 6144, 12288, 24576]
    preds, diag = model.predict_prefill(spec, 2, p2, 4, p4, 8, unseen_lens)
    for n in unseen_lens:
        assert preds[n] == pytest.approx(synth(8, n), rel=1e-6)
    assert diag["per_len"][768]["clamped_launch_floor"] is True
    assert diag["per_len"][24576]["regime"] == "gpu_bound"
    assert diag["fit"]["a1_ms_per_ktok"] == pytest.approx(a1_k, rel=1e-6)


def test_prefill_packed_batch_quadratic_and_swa_comm() -> None:
    """Packed 4x1024 must be faster than 1x4096 by exact quadratic attention delta."""
    spec = ModelSpec.load_profile(MODEL_PROFILES, "qwen3_32b_vllm")
    model = _make_model()
    anchor_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    f_gpu, c1_k, c2_k = 12.0, 56.0, 4.0

    def synth(tp: int, n: int) -> float:
        u = n / 1024.0
        return f_gpu + (c1_k * u + c2_k * u * u) / tp + model.comm_model.prefill_comm_ms(spec, tp, n)

    p2 = {n: synth(2, n) for n in anchor_lens}
    p4 = {n: synth(4, n) for n in anchor_lens}
    preds, _ = model.predict_prefill_packed(
        spec, 2, p2, 4, p4, 8, [[4096], [1024, 1024, 1024, 1024], [512] * 8]
    )
    # 1x4096 has S2 = 16 kTok^2, 4x1024 has S2 = 4 kTok^2 -> delta = 4.0 * 12 / 8 = 6.0 ms
    assert preds[0] - preds[1] == pytest.approx(6.0, rel=1e-6)
    # 8x512 has S2 = 2 kTok^2 -> delta vs 1x4096 = 4.0 * 14 / 8 = 7.0 ms
    assert preds[0] - preds[2] == pytest.approx(7.0, rel=1e-6)

    # SWA bounded replay: packed 4x1024 sends 4*128=512 tail tokens vs 128 for 1x4096
    swa_spec = ModelSpec.load_profile(MODEL_PROFILES, "deepseek_v41_flash_vllm")
    c_single = model.comm_model.prefill_comm_ms(swa_spec, 4, [4096])
    c_packed = model.comm_model.prefill_comm_ms(swa_spec, 4, [1024, 1024, 1024, 1024])
    assert c_packed > c_single


def test_prefill_sparse_mla_replicated_linear_recovery() -> None:
    """Sparse MLA models must fit (f_gpu, d1, c1) with c2=0 and extrapolate linearly."""
    spec = ModelSpec.load_profile(MODEL_PROFILES, "deepseek_v41_flash_vllm")
    model = _make_model()
    anchor_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    a0, a1_k = 90.0, 2.0
    f_gpu, d1_k, c1_k = 20.0, 3.5, 24.0

    def synth(tp: int, n: int) -> float:
        u = n / 1024.0
        t_cpu = a0 + a1_k * u
        t_gpu = f_gpu + d1_k * u + (c1_k * u) / tp + model.comm_model.prefill_comm_ms(spec, tp, n)
        return max(t_cpu, t_gpu)

    p2 = {n: synth(2, n) for n in anchor_lens}
    p4 = {n: synth(4, n) for n in anchor_lens}
    unseen = [3072, 6144, 12288, 24576]
    preds, diag = model.predict_prefill(spec, 2, p2, 4, p4, 8, unseen)
    assert diag["fit"]["c2_ms_per_ktok2"] == 0.0
    assert diag["fit"]["d1_ms_per_ktok"] == pytest.approx(d1_k, rel=1e-5)
    for n in unseen:
        assert preds[n] == pytest.approx(synth(8, n), rel=1e-5)


def test_predict_mixed_step_merged_eager_and_chunk_conservation() -> None:
    """Mixed step must merge GEMM/comm on (n_p + b_d), add decode KV, and conserve quadratic attn."""
    spec = ModelSpec.load_profile(MODEL_PROFILES, "qwen3_32b_vllm")
    model = _make_model()
    anchor_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    f_gpu, c1_k, c2_k = 12.0, 56.0, 4.0

    def synth(tp: int, n: int) -> float:
        u = n / 1024.0
        return f_gpu + (c1_k * u + c2_k * u * u) / tp + model.comm_model.prefill_comm_ms(spec, tp, n)

    p2 = {n: synth(2, n) for n in anchor_lens}
    p4 = {n: synth(4, n) for n in anchor_lens}
    fit = model.fit_prefill_contention(spec, 2, p2, 4, p4)

    # 1. Pure prefill (b_d=0, L_pre=0) matches predict_prefill_batch identically
    t_pf, _ = model.predict_prefill_batch(spec, fit, 8, [2048])
    t_mx0, info0 = model.predict_mixed_step(spec, fit, 8, [(2048, 0)], num_decode=0, decode_ctx=1024)
    assert t_mx0 == pytest.approx(t_pf, rel=1e-9)
    assert info0["exits_cudagraph"] is True

    # 2. Mixed step adds linear (b_d) + comm + decode KV, NOT full decode step
    t_mx16_1k, info1 = model.predict_mixed_step(spec, fit, 8, [(2048, 0)], num_decode=16, decode_ctx=1024)
    t_mx16_8k, info8 = model.predict_mixed_step(spec, fit, 8, [(2048, 0)], num_decode=16, decode_ctx=8192)
    kv_delta = model.kv_model.decode_kv_ms(spec, 8, 16, 8192) - model.kv_model.decode_kv_ms(spec, 8, 16, 1024)
    assert t_mx16_8k - t_mx16_1k == pytest.approx(kv_delta, rel=1e-6)
    assert info8["decode_kv_ms"] > info1["decode_kv_ms"]

    # 3. Continuation chunk conservation: sum(n_j^2 + 2*n_j*L_pre_j) == P^2
    _, c1_info = model.predict_mixed_step(spec, fit, 8, [(2048, 0)], num_decode=0)
    _, c2_info = model.predict_mixed_step(spec, fit, 8, [(2048, 2048)], num_decode=0)
    _, c3_info = model.predict_mixed_step(spec, fit, 8, [(2048, 4096)], num_decode=0)
    assert c1_info["sum_sq_eff"] + c2_info["sum_sq_eff"] + c3_info["sum_sq_eff"] == 6144 * 6144

    # 4. Empty prefill_chunks falls back cleanly to pure decode step
    t_dec, d_info = model.predict_mixed_step(spec, fit, 8, [], num_decode=16, decode_ctx=1024, decode_step_ms=5.2)
    assert t_dec == pytest.approx(5.2) and d_info["exits_cudagraph"] is False


def test_mixed_step_calibration_padded_prefix_grid_and_wave_occupancy() -> None:
    """Verify Triton padded_prefix_grid (q>=2 padded, q=1 skipped) and SGLang wave-occupancy L_d."""
    from tp_transfer_law import MixedStepCalibration, extract_clean_mixed_spikes

    spec = ModelSpec.load_profile(MODEL_PROFILES, "qwen3_32b_vllm")
    model = _make_model()
    anchor_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    f_gpu, c1_k, c2_k = 12.0, 56.0, 4.0

    def synth(tp: int, n: int) -> float:
        u = n / 1024.0
        return f_gpu + (c1_k * u + c2_k * u * u) / tp + model.comm_model.prefill_comm_ms(spec, tp, n)

    fit = model.fit_prefill_contention(spec, 2, {n: synth(2, n) for n in anchor_lens}, 4, {n: synth(4, n) for n in anchor_lens})

    # 1. Padded prefix grid: q_tail=1 is skipped (SKIP_DECODE), q_tail=8 pads to max_q=4080
    cal_pad = MixedStepCalibration(prefix_scan_ms_per_tok=0.004, padded_prefix_grid=True)
    t_q1, info_q1 = model.predict_mixed_step(spec, fit, 8, [(1, 4095), (4094, 0)], num_decode=1, calibration=cal_pad)
    t_q8, info_q8 = model.predict_mixed_step(spec, fit, 8, [(8, 4088), (4080, 0)], num_decode=8, calibration=cal_pad)
    assert info_q1["prefix_scan_ms"] == 0.0
    assert info_q8["prefix_scan_ms"] == pytest.approx(0.004 * 4088, rel=1e-6)
    assert t_q8 > t_q1 + 25.0

    # 2. Wave-occupancy decode-in-prefill attention: at TP8 (8 Q-heads/GPU, 256 CUs), b=16 & b=32 = 1 wave, b=64 = 2 waves
    cal_wav = MixedStepCalibration(decode_in_prefill_wave_ms_per_tok=0.002, num_cus=256)
    _, i16 = model.predict_mixed_step(spec, fit, 8, [(2048, 0)], num_decode=16, decode_ctx=4096, calibration=cal_wav)
    _, i32 = model.predict_mixed_step(spec, fit, 8, [(2048, 0)], num_decode=32, decode_ctx=4096, calibration=cal_wav)
    _, i64 = model.predict_mixed_step(spec, fit, 8, [(2048, 0)], num_decode=64, decode_ctx=4096, calibration=cal_wav)
    assert i16["decode_wave_ms"] == pytest.approx(8.192, rel=1e-6)
    assert i32["decode_wave_ms"] == pytest.approx(8.192, rel=1e-6)
    assert i64["decode_wave_ms"] == pytest.approx(16.384, rel=1e-6)

    # 3. Clean spike recovery handles SGLang 2-spike split and vLLM 2-token SSE coalescing
    assert extract_clean_mixed_spikes(
        {"chunk_mixed_med_ms": [42.0, 98.0], "pure_decode_ms": 10.0, "prefill_ttft_med_ms": 140.0, "expected_chunks": 1},
        "sglang",
    ) == [pytest.approx(130.0)]
    assert extract_clean_mixed_spikes(
        {"chunk_mixed_med_ms": [77.4], "pure_decode_ms": 5.4, "prefill_ttft_med_ms": 162.4, "expected_chunks": 1},
        "vllm",
    ) == [pytest.approx(149.4)]


def test_patch_inferasim_des_mixed_step_restores_hooks() -> None:
    """Context manager hooks _CostKernel + _set_host_ms and restores everything cleanly on exit."""
    from types import SimpleNamespace
    from tp_transfer_law import MixedStepCalibration, patch_inferasim_des_mixed_step

    class DummyKernel:
        @staticmethod
        def recording() -> bool:
            return False

        def decode_step_ms(self, batch: int, ctx: int, *a, **kw) -> float:
            return 999.0

        def mixed_step_ms(self, *a, **kw) -> float:
            return 999.0

    def dummy_set_host(reqs, req_cfg, projectors=()):
        for r in reqs:
            r.host_ms = 1.0

    des_mod = SimpleNamespace(_CostKernel=DummyKernel, _set_host_ms=dummy_set_host)
    spec = ModelSpec.load_profile(MODEL_PROFILES, "qwen3_32b_vllm")
    model = _make_model()
    anchor_lens = [128, 256, 512, 1024, 2048, 4096, 8192]
    p2 = {n: 12.0 + 0.03 * n + model.comm_model.prefill_comm_ms(spec, 2, n) for n in anchor_lens}
    p4 = {n: 12.0 + 0.015 * n + model.comm_model.prefill_comm_ms(spec, 4, n) for n in anchor_lens}
    fit = model.fit_prefill_contention(spec, 2, p2, 4, p4)
    cal = MixedStepCalibration(kv_context_mult=1.5, host_request_overhead_ms=10.5)

    with patch_inferasim_des_mixed_step(
        des_mod, model, spec, fit, 8, {1: 4.0, 8: 6.0, 16: 6.5}, calibration=cal
    ):
        assert DummyKernel.recording() is True
        k = DummyKernel()
        d1k = k.decode_step_ms(16, 1024)
        d4k = k.decode_step_ms(16, 4096)
        assert d1k == pytest.approx(6.5)
        assert d4k > d1k
        m_ms = k.mixed_step_ms(8, 2048, 1024, 2048, 1, decode_kvs=[1024] * 8, prefill_seqs=[(2048, 0)])
        assert m_ms > 0.0 and m_ms < 500.0
        reqs = [SimpleNamespace(host_ms=0.0)]
        des_mod._set_host_ms(reqs, None)
        assert reqs[0].host_ms == pytest.approx(11.5)

    assert DummyKernel.recording() is False
    assert DummyKernel().decode_step_ms(16, 1024) == 999.0
    reqs2 = [SimpleNamespace(host_ms=0.0)]
    des_mod._set_host_ms(reqs2, None)
    assert reqs2[0].host_ms == pytest.approx(1.0)


def test_mi355_collectives_all_primitives_and_modes() -> None:
    """Verify MI355 comm profile provides AR, AG, RS, A2A in Graph & Eager across 2/4/8 GPUs."""
    comm = AnalyticalCommModel.from_profile_json(COMM_PROFILE)
    for w in (2, 4, 8):
        for b in (8192, 1024 * 1024, 40 * 1024 * 1024, 64 * 1024 * 1024):
            ar_g = comm.collective_call_ms("all_reduce", w, b, mode="graph", backend="rccl")
            ar_e = comm.collective_call_ms("all_reduce", w, b, mode="eager", backend="rccl")
            ag_g = comm.all_gather_ms(w, b, mode="graph", backend="rccl")
            rs_g = comm.reduce_scatter_ms(w, b, mode="graph", backend="rccl")
            a2a_g = comm.all_to_all_ms(w, b, mode="graph", backend="rccl")
            assert ar_e >= ar_g > 0.0
            assert ag_g > 0.0 and rs_g > 0.0 and a2a_g > 0.0
        # Bandwidth-bound sanity: 64 MiB must take strictly longer than 8 KiB
        assert comm.all_gather_ms(w, 64 * 1024 * 1024) > 10.0 * comm.all_gather_ms(w, 8192)
        assert comm.reduce_scatter_ms(w, 64 * 1024 * 1024) > 10.0 * comm.reduce_scatter_ms(w, 8192)
        assert comm.all_to_all_ms(w, 64 * 1024 * 1024) > 10.0 * comm.all_to_all_ms(w, 8192)
    assert comm.all_gather_ms(1, 1024 * 1024) == 0.0
    assert comm.reduce_scatter_ms(1, 1024 * 1024) == 0.0
    assert comm.all_to_all_ms(1, 1024 * 1024) == 0.0


def test_dp_ep_comm_primitives_distinguished() -> None:
    """Verify (tp, dp, ep) explicitly distinguishes AR, AG+RS, and All-to-All."""
    spec_agrs = ModelSpec.load_profile(MODEL_PROFILES, "deepseek_v41_flash_vllm")
    spec_a2a = ModelSpec(**{**spec_agrs.__dict__, "ep_comm_mode": "all2all"})
    comm = AnalyticalCommModel.from_profile_json(COMM_PROFILE)

    # DP=1 under ag_rs: 0 AG/RS, only TP AR
    assert comm.dp_ep_comm_ms(spec_agrs, 8, 1, 8, 32) == 0.0
    assert comm.decode_comm_topology_ms(spec_agrs, 8, 1, 8, 32) == pytest.approx(
        comm.decode_comm_ms(spec_agrs, 8, 32), rel=1e-9
    )

    # DP=8, TP=1 under ag_rs: 0 TP AR, strictly 40*(AG(8) + RS(8)) + 3-phase graph barrier skew
    c_tp1_dp8 = comm.decode_comm_topology_ms(spec_agrs, 1, 8, 8, 32, use_graph_padding=False)
    expected_dp8 = 40.0 * (
        comm.all_gather_ms(8, 32 * 5120 * 2, mode="graph")
        + comm.reduce_scatter_ms(8, 32 * 5120 * 2, mode="graph")
        + 3.0 * comm.graph_barrier_skew_us(8) / 1000.0
    )
    assert c_tp1_dp8 == pytest.approx(expected_dp8, rel=1e-9)

    # All-to-All mode charges 40 * 2 * A2A(ep) even at DP=1
    c_a2a = comm.dp_ep_comm_ms(spec_a2a, 8, 1, 8, 32, mode="graph")
    assert c_a2a > 0.0


def test_cross_topology_decode_and_prefill_consistency() -> None:
    """Verify predict_decode_topology and predict_prefill_topology reduce exactly at DP=1 and conserve MoE/Attn scaling."""
    from tp_transfer_law import Topology

    spec = ModelSpec.load_profile(MODEL_PROFILES, "deepseek_v41_flash_vllm")
    model = _make_model()

    # Synthetic clean DP=1 anchors (TP2/DP1/EP2 and TP4/DP1/EP4)
    batches = [1, 2, 4, 8, 16, 32]
    d2 = {b: 5.0 + (20.0 + 0.5 * b) / 2.0 + model.comm_model.decode_comm_ms(spec, 2, b) for b in batches}
    d4 = {b: 5.0 + (20.0 + 0.5 * b) / 4.0 + model.comm_model.decode_comm_ms(spec, 4, b) for b in batches}

    # Exact identity at DP=1 (TP8/DP1/EP8)
    pred_dp1, _ = model.predict_decode(spec, 2, d2, 4, d4, 8, batches)
    pred_topo, _ = model.predict_decode_topology(spec, 2, d2, 4, d4, Topology(8, 1, 8), batches)
    for b in batches:
        assert pred_topo[b] == pytest.approx(pred_dp1[b], rel=1e-9)

    # Prefill cross-topology: all-DP parallel prefill cancels dp in EP term -> same linear rate as TP=tp'
    lens = [256, 512, 1024, 2048, 4096, 8192]
    p2 = {n: 20.0 + 0.002 * n + (0.04 * n) / 2.0 + model.comm_model.prefill_comm_ms(spec, 2, n) for n in lens}
    p4 = {n: 20.0 + 0.002 * n + (0.04 * n) / 4.0 + model.comm_model.prefill_comm_ms(spec, 4, n) for n in lens}
    fit = model.fit_prefill_contention(spec, 2, p2, 4, p4, launch_floor_guardrail=False)

    # DP=1 identity
    val_base, _ = model.predict_prefill_batch(spec, fit, 8, [4096])
    val_topo, _ = model.predict_prefill_topology(spec, fit, Topology(8, 1, 8), 4096)
    assert val_topo == pytest.approx(val_base, rel=1e-9)

    # On TP2/DP4/EP8: 1 active rank (n_total=4096) must be strictly faster in GPU compute than 4 active ranks (n_total=16384)
    t_1rank, info_1 = model.predict_prefill_topology(spec, fit, Topology(2, 4, 8), 4096, total_tokens_all_dp=4096, device_only=True)
    t_4rank, info_4 = model.predict_prefill_topology(spec, fit, Topology(2, 4, 8), 4096, total_tokens_all_dp=16384, device_only=True)
    assert t_4rank > t_1rank and info_4["comm_dst_ms"] > info_1["comm_dst_ms"]


def test_bench_collectives_merge_profile_roundtrip(tmp_path: Path) -> None:
    """Verify bench_collectives.py --merge-profile builds a valid profile loadable by AnalyticalCommModel."""
    import importlib.util
    import json

    script_path = Path(__file__).resolve().parents[1] / "collectors" / "bench_collectives.py"
    spec_mod = importlib.util.spec_from_file_location("bench_collectives", script_path)
    assert spec_mod and spec_mod.loader
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    for w in (2, 4, 8):
        pts_g = [{"bytes": b, "gpu_ms": 0.008 + b / (100e9 * (w / 2)) * 1000.0} for b in (8192, 2097152, 41943040)]
        pts_e = [{"bytes": b, "gpu_ms": 0.030 + b / (100e9 * (w / 2)) * 1000.0} for b in (8192, 2097152, 41943040)]
        payload = {
            "world_size": w,
            "collectives": {
                "rccl_all_reduce": {"graph": pts_g, "eager": pts_e},
                "rccl_all_gather": {"graph": pts_g, "eager": pts_e},
                "rccl_reduce_scatter": {"graph": pts_g, "eager": pts_e},
                "rccl_all_to_all": {"graph": pts_g, "eager": pts_e},
                "aiter_all_reduce": {"graph": pts_g, "eager": pts_e},
            },
        }
        (tmp_path / f"collectives_w{w}.json").write_text(json.dumps(payload))

    out_prof = tmp_path / "comm_mi325.json"
    prof = mod.merge_collective_jsons_to_profile(tmp_path, hardware="mi325x", hbm_peak_gbps=6000.0)
    out_prof.write_text(json.dumps(prof))

    comm = AnalyticalCommModel.from_profile_json(out_prof)
    kv = AnalyticalKVModel.from_profile_json(out_prof)
    assert kv.hbm_peak_gbps == pytest.approx(6000.0)
    assert comm.all_gather_ms(4, 4 * 1024 * 1024, mode="graph") > 0.0
    assert comm.all_to_all_ms(8, 4 * 1024 * 1024, mode="eager") > 0.0
