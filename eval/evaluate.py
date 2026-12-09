"""Parameterized 0-GPU offline evaluator for the dual-anchor TP transfer law.

Supports:
  1. Single blind transfer evaluation from two anchor measurements -> target measurement
     (with optional export of an InferaSim --load-benchmark JSON).
  2. Full multi-suite reproduction via --reproduce-mi355 (requires --phase1-dir and --stage2-dir).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from tp_transfer_law import (
    DualAnchorTransferModel,
    ModelSpec,
    build_inferasim_anchor,
    load_measurement,
    predict_decode_appendix_b1,
    predict_decode_eq1,
    predict_decode_naive_dual_width,
    predict_prefill_naive_dual_width,
    predict_prefill_paper_quadratic,
    validate_anchor_pair,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COMM = REPO_ROOT / "profiles" / "comm_mi355.json"
DEFAULT_MODELS = REPO_ROOT / "profiles" / "models.json"


def _pct(pred: float, actual: float) -> float:
    return (pred - actual) / actual * 100.0


def _summarize(preds: dict[int, float], actual: dict[int, float], keys: list[int]) -> dict[str, Any]:
    signed = {k: _pct(preds[k], actual[k]) for k in keys}
    av = [abs(signed[k]) for k in keys]
    worst = max(keys, key=lambda k: abs(signed[k]))
    return {
        "med_abs_err_pct": float(np.median(av)),
        "max_abs_err_pct": float(np.max(av)),
        "worst_key": int(worst),
        "worst_signed_err_pct": float(signed[worst]),
    }


def evaluate_transfer(
    comm_profile: Path,
    model_profiles: Path,
    model_key: str,
    anchor1_path: Path,
    anchor2_path: Path,
    target_path: Path,
    *,
    bw_source: str = "local_aiter",
    smooth_anchor_dips: bool = False,
    export_anchor_path: Path | None = None,
) -> dict[str, Any]:
    a1 = load_measurement(anchor1_path)
    a2 = load_measurement(anchor2_path)
    tgt = load_measurement(target_path)
    validate_anchor_pair(a1, a2)
    validate_anchor_pair(a2, tgt)

    spec = ModelSpec.load_profile(model_profiles, model_key)
    model = DualAnchorTransferModel.from_hardware_profile(comm_profile, bw_source=bw_source)

    batches = sorted(a1.decode_batch)
    b_hi = [b for b in batches if b >= 5]
    ns = sorted(a1.prefill)

    # Strictly blind: target measurement is NEVER passed to any predictor
    d_new, d_diag = model.predict_decode(
        spec,
        a1.tp,
        a1.decode_batch,
        a2.tp,
        a2.decode_batch,
        tgt.tp,
        batches,
        seq_len=a1.decode_prompt_len,
        monotone_anchor_smooth=smooth_anchor_dips,
    )
    d_eq1 = predict_decode_eq1(a2.tp, a2.decode_batch, tgt.tp, batches)
    d_b1 = predict_decode_appendix_b1(a1.tp, a1.decode_batch, a2.tp, a2.decode_batch, tgt.tp, batches)
    d_nv = predict_decode_naive_dual_width(a1.tp, a1.decode_batch, a2.tp, a2.decode_batch, tgt.tp, batches)

    p_new, p_diag = model.predict_prefill(spec, a1.tp, a1.prefill, a2.tp, a2.prefill, tgt.tp, ns)
    p_leg, _ = model.predict_prefill_pointwise_legacy(spec, a1.tp, a1.prefill, a2.tp, a2.prefill, tgt.tp, ns)
    p_paper = predict_prefill_paper_quadratic(a2.tp, a2.prefill, tgt.tp, ns)
    p_nv = predict_prefill_naive_dual_width(a1.tp, a1.prefill, a2.tp, a2.prefill, tgt.tp, ns)

    if export_anchor_path is not None:
        anchor_json = build_inferasim_anchor(
            tp=tgt.tp,
            ep=tgt.tp if spec.is_sparse_mla else 1,
            kv_cache_dtype="fp8" if spec.kv_dtype_bytes == 1 else "bf16",
            capture_sizes=spec.cudagraph_capture_sizes,
            decode_by_batch=d_new,
            prefill_by_len=p_new,
            backend=a1.engine,
            base_prompt_len=a1.decode_prompt_len,
        )
        export_anchor_path.parent.mkdir(parents=True, exist_ok=True)
        export_anchor_path.write_text(json.dumps(anchor_json, indent=2) + "\n")

    return {
        "model_key": model_key,
        "engine": a1.engine,
        "transfer": f"TP{a1.tp}+TP{a2.tp}->TP{tgt.tp}",
        "bw_source": bw_source,
        "warnings": d_diag["warnings"],
        "decode": {
            "eq1_default": _summarize(d_eq1, tgt.decode_batch, batches),
            "appendix_b1": _summarize(d_b1, tgt.decode_batch, batches),
            "naive_dual_width": _summarize(d_nv, tgt.decode_batch, batches),
            "dual_anchor_stripped": _summarize(d_new, tgt.decode_batch, batches),
            "dual_anchor_stripped_b_ge5": _summarize(d_new, tgt.decode_batch, b_hi),
        },
        "prefill": {
            "paper_quadratic": _summarize(p_paper, tgt.prefill, ns),
            "naive_dual_width": _summarize(p_nv, tgt.prefill, ns),
            "legacy_pointwise": _summarize(p_leg, tgt.prefill, ns),
            "dual_anchor_stripped": _summarize(p_new, tgt.prefill, ns),
        },
    }


def _print_result(res: dict[str, Any]) -> None:
    print(f"\n=== {res['model_key']} | {res['transfer']} (bw={res['bw_source']}) ===")
    if res["warnings"]:
        for w in res["warnings"]:
            print(f"  [WARN] {w}")
    d = res["decode"]
    print(
        f"  Decode  med/max: Eq.1={d['eq1_default']['med_abs_err_pct']:.2f}%/{d['eq1_default']['max_abs_err_pct']:.2f}% | "
        f"AppB1={d['appendix_b1']['med_abs_err_pct']:.2f}%/{d['appendix_b1']['max_abs_err_pct']:.2f}% | "
        f"Naive={d['naive_dual_width']['med_abs_err_pct']:.2f}%/{d['naive_dual_width']['max_abs_err_pct']:.2f}% | "
        f"Ours={d['dual_anchor_stripped']['med_abs_err_pct']:.2f}%/{d['dual_anchor_stripped']['max_abs_err_pct']:.2f}% "
        f"(b>=5: {d['dual_anchor_stripped_b_ge5']['med_abs_err_pct']:.2f}%)"
    )
    p = res["prefill"]
    print(
        f"  Prefill med/max: Paper={p['paper_quadratic']['med_abs_err_pct']:.2f}%/{p['paper_quadratic']['max_abs_err_pct']:.2f}% | "
        f"Naive={p['naive_dual_width']['med_abs_err_pct']:.2f}%/{p['naive_dual_width']['max_abs_err_pct']:.2f}% | "
        f"Legacy={p['legacy_pointwise']['med_abs_err_pct']:.2f}%/{p['legacy_pointwise']['max_abs_err_pct']:.2f}% | "
        f"Ours={p['dual_anchor_stripped']['med_abs_err_pct']:.2f}%/{p['dual_anchor_stripped']['max_abs_err_pct']:.2f}%"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate dual-anchor communication-stripped TP transfer.")
    ap.add_argument("--comm-profile", type=Path, default=DEFAULT_COMM)
    ap.add_argument("--model-profiles", type=Path, default=DEFAULT_MODELS)
    ap.add_argument("--bw-source", choices=("local_aiter", "table19"), default="local_aiter")
    ap.add_argument(
        "--smooth-anchor-dips",
        action="store_true",
        help="Skip local non-monotonic anchor dips and linearly interpolate before solving.",
    )
    ap.add_argument("--model-key", type=str)
    ap.add_argument("--anchor1", type=Path)
    ap.add_argument("--anchor2", type=Path)
    ap.add_argument("--target", type=Path)
    ap.add_argument("--export-anchor", type=Path)
    ap.add_argument("--reproduce-mi355", action="store_true")
    ap.add_argument("--phase1-dir", type=Path)
    ap.add_argument("--stage2-dir", type=Path)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()

    results: list[dict[str, Any]] = []
    if args.reproduce_mi355:
        if not args.phase1_dir or not args.stage2_dir:
            ap.error("--reproduce-mi355 requires --phase1-dir and --stage2-dir")
        cases = [
            ("qwen3_32b_vllm", args.phase1_dir / "tp1-full/measurements.json", args.phase1_dir / "tp2-full/measurements.json", args.phase1_dir / "tp4-full/measurements.json"),
            ("qwen3_32b_vllm", args.phase1_dir / "tp1-full/measurements.json", args.phase1_dir / "tp2-full/measurements.json", args.phase1_dir / "tp8-full/measurements.json"),
            ("qwen3_32b_vllm", args.phase1_dir / "tp2-full/measurements.json", args.phase1_dir / "tp4-full/measurements.json", args.phase1_dir / "tp8-full/measurements.json"),
            ("qwen3_32b_sglang", args.stage2_dir / "sglang-qwen32b-tp2/measurements.json", args.stage2_dir / "sglang-qwen32b-tp4/measurements.json", args.stage2_dir / "sglang-qwen32b-tp8/measurements.json"),
            ("deepseek_v41_flash_vllm", args.stage2_dir / "vllm-dsv41-tp2/measurements.json", args.stage2_dir / "vllm-dsv41-tp4/measurements.json", args.stage2_dir / "vllm-dsv41-tp8/measurements.json"),
        ]
        for mkey, p1, p2, pt in cases:
            res = evaluate_transfer(
                args.comm_profile,
                args.model_profiles,
                mkey,
                p1,
                p2,
                pt,
                bw_source=args.bw_source,
                smooth_anchor_dips=args.smooth_anchor_dips,
            )
            _print_result(res)
            results.append(res)
    else:
        if not all((args.model_key, args.anchor1, args.anchor2, args.target)):
            ap.error("Provide --model-key, --anchor1, --anchor2, --target (or --reproduce-mi355)")
        res = evaluate_transfer(
            args.comm_profile,
            args.model_profiles,
            args.model_key,
            args.anchor1,
            args.anchor2,
            args.target,
            bw_source=args.bw_source,
            smooth_anchor_dips=args.smooth_anchor_dips,
            export_anchor_path=args.export_anchor,
        )
        _print_result(res)
        results.append(res)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
