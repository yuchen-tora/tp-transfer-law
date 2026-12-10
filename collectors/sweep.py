"""Unified single-wave measurement collector for vLLM and SGLang across TP widths.

Usage:
    python3 collectors/sweep.py --preset sglang-qwen32b --tp 2 --out ./out
    python3 collectors/sweep.py --preset vllm-dsv41 --tp 4 --out ./out
    python3 collectors/sweep.py --preset vllm-qwen32b --tp 2 --out ./out
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import re
import socket
import statistics
import threading
import time
from typing import Any

from common import (
    DEFAULT_CONTEXT_BATCHES,
    DEFAULT_CONTEXT_LENS,
    DEFAULT_DECODE_BATCHES,
    DEFAULT_DECODE_PROMPT_LEN,
    DEFAULT_PREFILL_LENS,
    ManagedContainer,
    make_prompt,
    pick_free_port,
    post_json,
    quantile,
    resolve_slurm_gpus,
    run_decode_wave,
    verify_image_and_gpus,
    wait_vram_clear,
)

MAX_MODEL_LEN = 36864
MAX_BATCHED_TOKENS = 16384
MAX_NUM_SEQS = 64


def stream_vllm(port: int, served_model: str, prompt_ids: list[int], max_tokens: int, barrier: threading.Barrier) -> dict[str, Any]:
    payload = json.dumps({
        "model": served_model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    barrier.wait()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600.0)
    token_ts: list[float] = []
    usage: dict[str, Any] = {}
    try:
        conn.connect()
        if conn.sock is not None:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.request("POST", "/v1/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"vLLM stream failed ({resp.status}): {resp.read().decode(errors='replace')[:400]}")
        while True:
            line = resp.readline()
            if not line:
                break
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            ts = time.perf_counter()
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices and choices[0].get("text") is not None:
                if choices[0]["text"] != "" or choices[0].get("finish_reason") is None:
                    token_ts.append(ts)
    finally:
        conn.close()
    return {"token_ts": token_ts, "usage": usage}


def stream_sglang(port: int, prompt_ids: list[int], max_tokens: int, barrier: threading.Barrier) -> dict[str, Any]:
    payload = json.dumps({
        "input_ids": prompt_ids,
        "sampling_params": {"max_new_tokens": max_tokens, "temperature": 0.0, "ignore_eos": True},
        "stream": True,
    }).encode()
    barrier.wait()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600.0)
    token_ts: list[float] = []
    pt = ct = 0
    try:
        conn.connect()
        if conn.sock is not None:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.request("POST", "/generate", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"SGLang stream failed ({resp.status}): {resp.read().decode(errors='replace')[:400]}")
        while True:
            line = resp.readline()
            if not line:
                break
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if not data or data == b"[DONE]":
                if data == b"[DONE]":
                    break
                continue
            ts = time.perf_counter()
            meta = json.loads(data).get("meta_info") or {}
            if meta.get("prompt_tokens"):
                pt = int(meta["prompt_tokens"])
            new_ct = int(meta.get("completion_tokens") or 0)
            if new_ct > ct:
                delta = new_ct - ct
                if delta == 1 or not token_ts:
                    token_ts.extend([ts] * delta)
                else:
                    prev_t = token_ts[-1]
                    token_ts.extend(prev_t + (ts - prev_t) * (j / delta) for j in range(1, delta + 1))
                ct = new_ct
    finally:
        conn.close()
    return {"token_ts": token_ts, "usage": {"prompt_tokens": pt, "completion_tokens": ct}}


def build_docker_cmd(
    preset: str,
    tp: int,
    port: int,
    assigned: list[Path],
    name: str,
    *,
    image_override: str | None = None,
    model_dir_override: Path | None = None,
) -> tuple[list[str], dict[str, Any]]:
    gpu_args = ["--device=/dev/kfd"] + [f"--device={d}" for d in assigned]
    visible = ",".join(str(i) for i in range(len(assigned)))
    base = [
        "docker", "run", "--detach", "--pull=never", "--name", name,
        *gpu_args, "--group-add", "video", "--security-opt", "seccomp=unconfined",
        "--ipc=host", "--network", "host",
        "--env", f"ROCR_VISIBLE_DEVICES={visible}",
        "--env", "OMP_NUM_THREADS=16",
        "--env", "HF_HUB_OFFLINE=1", "--env", "TRANSFORMERS_OFFLINE=1",
    ]

    if preset == "vllm-qwen32b":
        image = image_override or "vllm/vllm-openai-rocm:v0.34.0"
        model_dir = model_dir_override or Path("/data/checkpoints/Qwen/Qwen3-32B")
        cache = Path.home() / ".cache/transfer-law-vllm0340"
        for sub in ("triton", "inductor", "xdg"):
            (cache / sub).mkdir(parents=True, exist_ok=True)
        cmd = base + [
            "--env", "TRITON_CACHE_DIR=/cache/triton",
            "--env", "TORCHINDUCTOR_CACHE_DIR=/cache/inductor",
            "--env", "XDG_CACHE_HOME=/cache/xdg",
            "--mount", f"type=bind,src={model_dir},dst=/models/model,readonly",
            "--mount", f"type=bind,src={cache},dst=/cache",
            "--entrypoint", "vllm", image, "serve", "/models/model",
            "--host", "127.0.0.1", "--port", str(port), "--served-model-name", "qwen3-32b",
            "--tensor-parallel-size", str(tp), "--dtype", "bfloat16",
            "--max-model-len", str(MAX_MODEL_LEN), "--max-num-batched-tokens", str(MAX_BATCHED_TOKENS),
            "--max-num-seqs", str(MAX_NUM_SEQS), "--gpu-memory-utilization", "0.9",
            "--no-enable-prefix-caching", "--disable-log-requests",
            "--compilation-config", json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"}),
        ]
        meta = dict(engine="vllm", dtype="bfloat16", model=str(model_dir), image=image, served="qwen3-32b", log="vllm.log")
    elif preset == "sglang-qwen32b":
        image = image_override or "lmsysorg/sglang:v0.5.23-rocm10-mi35x"
        model_dir = model_dir_override or Path("/data/checkpoints/Qwen/Qwen3-32B")
        cache = Path.home() / ".cache/dual-anchor-sglang0523"
        for sub in ("triton", "inductor", "xdg", "aiter", "tmp"):
            (cache / sub).mkdir(parents=True, exist_ok=True)
        cmd = base + [
            "--ulimit", "memlock=-1",
            "--env", "SGLANG_SET_CPU_AFFINITY=0",
            "--env", "TRITON_CACHE_DIR=/cache/triton",
            "--env", "TORCHINDUCTOR_CACHE_DIR=/cache/inductor",
            "--env", "XDG_CACHE_HOME=/cache/xdg",
            "--env", "AITER_JIT_DIR=/cache/aiter", "--env", "TMPDIR=/cache/tmp",
            "--mount", f"type=bind,src={model_dir},dst=/models/model,readonly",
            "--mount", f"type=bind,src={cache},dst=/cache",
            "--entrypoint", "python3", image, "-m", "sglang.launch_server",
            "--model-path", "/models/model", "--served-model-name", "qwen3-32b",
            "--host", "127.0.0.1", "--port", str(port), "--tp-size", str(tp), "--dtype", "bfloat16",
            "--context-length", str(MAX_MODEL_LEN), "--chunked-prefill-size", str(MAX_BATCHED_TOKENS),
            "--max-running-requests", str(MAX_NUM_SEQS), "--mem-fraction-static", "0.85",
            "--disable-radix-cache", "--cuda-graph-backend-decode", "full",
            "--cuda-graph-backend-prefill", "disabled", "--watchdog-timeout", "3600",
        ]
        meta = dict(engine="sglang", dtype="bfloat16", model=str(model_dir), image=image, served="qwen3-32b", log="sglang.log")
    elif preset == "vllm-dsv41":
        image = image_override or "vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616"
        model_dir = model_dir_override or Path("/data/checkpoints/deepseek-ai/DeepSeek-V4.1-Flash-1017")
        cache = Path.home() / ".cache/v41-bench/mi355x-96c884e58773-8be45ce04760"
        for sub in ("vllm", "triton", "inductor", "tilelang", "tmp"):
            (cache / sub).mkdir(parents=True, exist_ok=True)
        cmd = base + [
            "--env", "VLLM_ROCM_USE_AITER=1", "--env", "VLLM_ROCM_USE_AITER_MOE=1",
            "--env", "VLLM_ROCM_USE_AITER_MLA=0", "--env", "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=0",
            "--env", "VLLM_WORKER_MULTIPROC_METHOD=spawn", "--env", "VLLM_ENGINE_READY_TIMEOUT_S=1800",
            "--env", "VLLM_CACHE_ROOT=/bench-cache/vllm", "--env", "TRITON_CACHE_DIR=/bench-cache/triton",
            "--env", "TORCHINDUCTOR_CACHE_DIR=/bench-cache/inductor", "--env", "TILELANG_CACHE_DIR=/bench-cache/tilelang",
            "--env", "TMPDIR=/bench-cache/tmp",
            "--mount", f"type=bind,src={model_dir},dst=/models/model,readonly",
            "--mount", f"type=bind,src={cache},dst=/bench-cache",
            "--entrypoint", "vllm", image, "serve", "/models/model",
            "--host", "127.0.0.1", "--port", str(port), "--served-model-name", "deepseek-v4.1-flash",
            "--tokenizer-mode", "deepseek_v41", "--tensor-parallel-size", str(tp), "--data-parallel-size", "1",
            "--enable-expert-parallel", "--load-format", "safetensors",
            "--max-model-len", str(MAX_MODEL_LEN), "--max-num-batched-tokens", str(MAX_BATCHED_TOKENS),
            "--max-num-seqs", str(MAX_NUM_SEQS), "--gpu-memory-utilization", "0.9", "--block-size", "128",
            "--moe-backend", "aiter", "--engram-config", json.dumps({"cpu_offload": True}),
            "--compilation-config", json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"}),
            "--attention-config", json.dumps({"indexer_kv_dtype": "mxfp4", "indexer_sparse_logits": True}),
            "--language-model-only", "--no-enable-prefix-caching", "--disable-log-requests",
        ]
        meta = dict(engine="vllm", dtype="fp8_fp4_moe_bf16_act", model=str(model_dir), image=image, served="deepseek-v4.1-flash", log="vllm.log")
    else:
        raise ValueError(f"Unknown preset: {preset}")
    return cmd, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=("vllm-qwen32b", "sglang-qwen32b", "vllm-dsv41"))
    ap.add_argument("--tp", type=int, required=True, choices=(1, 2, 4, 8))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", default=None, help="Optional Docker image override for another machine/build")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional checkpoint directory override")
    args = ap.parse_args()

    out_dir = args.out / f"{args.preset}-tp{args.tp}"
    assigned, bdfs = resolve_slurm_gpus(args.tp)
    vram = wait_vram_clear(assigned)
    port = pick_free_port(29100 + args.tp * 10)
    cname = f"tplaw-{args.preset}-tp{args.tp}-{os.environ.get('SLURM_JOB_ID', os.getpid())}-{port}"
    cmd, meta = build_docker_cmd(
        args.preset,
        args.tp,
        port,
        assigned,
        cname,
        image_override=args.image,
        model_dir_override=args.model_dir,
    )
    image_id = verify_image_and_gpus(meta["image"], Path(meta["model"]), assigned, bdfs)

    is_sglang = meta["engine"] == "sglang"
    stream_fn = (
        (lambda p, mt, bar: stream_sglang(port, p, mt, bar))
        if is_sglang
        else (lambda p, mt, bar: stream_vllm(port, meta["served"], p, mt, bar))
    )

    t0 = time.monotonic()
    with ManagedContainer(cname, cmd, port, assigned, out_dir, meta["log"]) as srv:
        log_text = srv.dump_logs()
        m_sizes = re.findall(r"cudagraph_capture_sizes[^0-9\[]*(\[[0-9,\s]+\])", log_text)
        startup_info: dict[str, Any] = {}
        if m_sizes:
            startup_info["cudagraph_capture_sizes"] = json.loads(m_sizes[-1])

        payload: dict[str, Any] = {
            "engine": meta["engine"],
            "dtype": meta["dtype"],
            "tp": args.tp,
            "dp": 1,
            "model": meta["model"],
            "image_tag": meta["image"],
            "image_id": image_id,
            "gpu_bdfs": bdfs,
            "vram_before_mib": vram,
            "prefix_caching": False,
            "ready_seconds": srv.ready_seconds,
            "startup_info": startup_info,
            "prefill": [],
            "decode_batch": [],
            "decode_context": [],
        }

        def flush() -> None:
            payload["elapsed_seconds"] = time.monotonic() - t0
            (out_dir / "measurements.json").write_text(json.dumps(payload, indent=2))

        # Prefill sweep (2 warmup + 7 measured, max_tokens=1)
        for idx, n in enumerate(DEFAULT_PREFILL_LENS):
            samples: list[float] = []
            for rep in range(9):
                prompt = make_prompt(n, 10000 * args.tp + idx * 100 + rep)
                t_req = time.perf_counter()
                if is_sglang:
                    res = post_json(port, "/generate", {
                        "input_ids": prompt,
                        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
                        "stream": False,
                    })
                    u = res["meta_info"]
                else:
                    res = post_json(port, "/v1/completions", {
                        "model": meta["served"], "prompt": prompt, "max_tokens": 1, "temperature": 0, "ignore_eos": True,
                    })
                    u = res["usage"]
                dt_ms = (time.perf_counter() - t_req) * 1000.0
                assert u["prompt_tokens"] == n and u["completion_tokens"] == 1, u
                if rep >= 2:
                    samples.append(dt_ms)
            payload["prefill"].append({
                "prompt_len": n,
                "median_ms": statistics.median(samples),
                "p10_ms": quantile(samples, 0.10),
                "p90_ms": quantile(samples, 0.90),
                "samples_ms": samples,
            })
        flush()

        # Decode batch sweep (1 warmup + 3 measured waves)
        for idx, b in enumerate(DEFAULT_DECODE_BATCHES):
            run_decode_wave(stream_fn, b, DEFAULT_DECODE_PROMPT_LEN, 28, MAX_BATCHED_TOKENS, 200000 * args.tp + idx * 1000)
            waves = [
                run_decode_wave(stream_fn, b, DEFAULT_DECODE_PROMPT_LEN, 44, MAX_BATCHED_TOKENS, 200000 * args.tp + idx * 1000 + (r + 1) * 100)
                for r in range(3)
            ]
            meds = [w["median_itl_ms"] for w in waves]
            payload["decode_batch"].append({
                "batch_size": b,
                "prompt_len": DEFAULT_DECODE_PROMPT_LEN,
                "median_step_ms": statistics.median(meds),
                "wave_medians_ms": meds,
                "min_overlap_steps": min(w["min_overlap_steps"] for w in waves),
            })
        flush()

        # Context sweep
        for bi, b in enumerate(DEFAULT_CONTEXT_BATCHES):
            for li, ctx in enumerate(DEFAULT_CONTEXT_LENS):
                base = 500000 * args.tp + bi * 100000 + li * 5000
                if ctx <= 8192:
                    run_decode_wave(stream_fn, b, ctx, 20, MAX_BATCHED_TOKENS, base)
                n_reps = 3 if ctx <= 8192 else 2
                waves = [
                    run_decode_wave(stream_fn, b, ctx, 36 if ctx <= 8192 else 30, MAX_BATCHED_TOKENS, base + (r + 1) * 500)
                    for r in range(n_reps)
                ]
                meds = [w["median_itl_ms"] for w in waves]
                payload["decode_context"].append({
                    "batch_size": b,
                    "prompt_len": ctx,
                    "skipped": False,
                    "median_step_ms": statistics.median(meds),
                    "wave_medians_ms": meds,
                    "min_overlap_steps": min(w["min_overlap_steps"] for w in waves),
                })
        flush()


if __name__ == "__main__":
    main()
