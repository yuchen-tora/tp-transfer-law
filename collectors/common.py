"""Shared single-wave timing, Slurm GPU verification, and Docker container lifecycle."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import socket
import statistics
import subprocess
import threading
import time
from typing import Any, Callable

DEFAULT_PREFILL_LENS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
DEFAULT_DECODE_BATCHES = (1, 2, 3, 4, 5, 6, 8, 9, 12, 16, 17, 24, 32, 33, 40, 48, 64)
DEFAULT_DECODE_PROMPT_LEN = 1024
DEFAULT_CONTEXT_BATCHES = (8, 16)
DEFAULT_CONTEXT_LENS = (1024, 4096, 8192, 16384, 32768)
MIN_OVERLAP_STEPS = 15


def pick_free_port(start: int = 29100) -> int:
    for port in range(start, start + 300):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("No free TCP port found")


def resolve_slurm_gpus(want: int) -> tuple[list[Path], list[str]]:
    raw = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS")
    if not raw:
        raise RuntimeError("SLURM_STEP_GPUS/SLURM_JOB_GPUS not set; run under srun/sbatch")
    indices = [int(x) for x in raw.split(",")]
    if len(set(indices)) < want:
        raise RuntimeError(f"Requested tp={want} GPUs but Slurm allocated {indices}")
    indices = indices[:want]

    devices = sorted(
        re.findall(
            r"^Name=gpu File=(/dev/dri/renderD\d+)",
            Path("/etc/slurm/gres.conf").read_text(),
            re.M,
        ),
        key=lambda p: int(p.split("renderD")[1]),
    )
    assigned = [Path(devices[i]) for i in indices]
    bdfs: list[str] = []
    for dev in assigned:
        os.close(os.open(dev, os.O_RDWR))
        pci = os.path.realpath(f"/sys/class/drm/{dev.name}/device")
        bdfs.append(os.path.basename(pci).lower())
    return assigned, bdfs


def wait_vram_clear(assigned: list[Path], max_mib: float = 2048.0, timeout_s: float = 180.0) -> dict[str, float]:
    deadline = time.monotonic() + timeout_s
    while True:
        used = {
            d.name: int(Path("/sys/class/drm", d.name, "device/mem_info_vram_used").read_text()) / (1024**2)
            for d in assigned
        }
        if max(used.values()) <= max_mib:
            return used
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Assigned GPUs still hold >{max_mib:.0f} MiB VRAM: {used}")
        time.sleep(2)


def verify_image_and_gpus(image_tag: str, model_dir: Path, assigned: list[Path], expected_bdfs: list[str]) -> str:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model checkpoint missing: {model_dir}")
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image_tag],
        text=True,
    ).strip()

    gpu_args = ["--device=/dev/kfd"] + [f"--device={d}" for d in assigned]
    visible = ",".join(str(i) for i in range(len(assigned)))
    probe = (
        'import ctypes, sys\n'
        'hip = ctypes.CDLL("libamdhip64.so")\n'
        'count = ctypes.c_int()\n'
        'assert hip.hipGetDeviceCount(ctypes.byref(count)) == 0\n'
        'bdfs = []\n'
        'for i in range(count.value):\n'
        '    buf = ctypes.create_string_buffer(32)\n'
        '    assert hip.hipDeviceGetPCIBusId(buf, len(buf), i) == 0\n'
        '    bdfs.append(buf.value.decode().lower())\n'
        'expected = [b.lower() for b in sys.argv[1:]]\n'
        'assert sorted(bdfs) == sorted(expected), (bdfs, expected)\n'
    )
    subprocess.run(
        [
            "docker", "run", "--rm", "--pull=never",
            *gpu_args, "--group-add", "video", "--security-opt", "seccomp=unconfined",
            "--env", f"ROCR_VISIBLE_DEVICES={visible}",
            "--entrypoint", "python3", image_tag, "-c", probe, *expected_bdfs,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return image_id


def post_json(port: int, path: str, body: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    payload = json.dumps(body).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"POST {path} failed ({resp.status}): {raw.decode(errors='replace')[:500]}")
        return json.loads(raw) if raw.strip() else {}
    finally:
        conn.close()


def make_prompt(length: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 100000) for _ in range(length)]


def quantile(vals: list[float], q: float) -> float:
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (idx - lo)


class ManagedContainer:
    """Docker server context manager with /health readiness wait and SIGTERM cleanup."""

    def __init__(
        self,
        name: str,
        cmd: list[str],
        port: int,
        assigned: list[Path],
        out_dir: Path,
        log_filename: str,
        ready_timeout_s: float = 1200.0,
    ) -> None:
        self.name = name
        self.cmd = cmd
        self.port = port
        self.assigned = assigned
        self.out_dir = out_dir
        self.log_filename = log_filename
        self.ready_timeout_s = ready_timeout_s
        self.ready_seconds = 0.0

    def __enter__(self) -> "ManagedContainer":
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "docker-cmd.json").write_text(json.dumps(self.cmd, indent=2))
        started = time.monotonic()
        self._prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _on_sigterm(signum, frame):
            subprocess.run(["docker", "rm", "-f", self.name], check=False, capture_output=True)
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, _on_sigterm)
        subprocess.run(self.cmd, check=True)

        deadline = started + self.ready_timeout_s
        while time.monotonic() < deadline:
            state = subprocess.check_output(
                ["docker", "inspect", "--format", "{{.State.Running}}", self.name],
                text=True,
            ).strip()
            if state != "true":
                self.dump_logs()
                raise RuntimeError(f"Container {self.name} exited before ready; see {self.out_dir / self.log_filename}")
            try:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2.0)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                resp.read()
                conn.close()
                if resp.status == 200:
                    self.ready_seconds = time.monotonic() - started
                    return self
            except OSError:
                pass
            time.sleep(2.5)
        self.dump_logs()
        raise RuntimeError(f"Container {self.name} did not become ready within {self.ready_timeout_s}s")

    def dump_logs(self) -> str:
        res = subprocess.run(["docker", "logs", self.name], capture_output=True, text=True, check=False)
        text = res.stdout + "\n" + res.stderr
        (self.out_dir / self.log_filename).write_text(text)
        return text

    def __exit__(self, exc_type, exc, tb) -> None:
        self.dump_logs()
        subprocess.run(["docker", "rm", "-f", self.name], check=False, capture_output=True)
        if hasattr(self, "_prev_sigterm"):
            signal.signal(signal.SIGTERM, self._prev_sigterm)
        wait_vram_clear(self.assigned)


def run_decode_wave(
    stream_fn: Callable[[list[int], int, threading.Barrier], dict[str, Any]],
    batch_size: int,
    prompt_len: int,
    steady_steps: int,
    max_batched_tokens: int,
    seed_base: int,
) -> dict[str, Any]:
    """Launch a synchronized batch wave and extract the pure-decode steady overlap window."""
    chunks = math.ceil(batch_size * prompt_len / max_batched_tokens)
    max_tokens = chunks + steady_steps
    prompts = [make_prompt(prompt_len, seed_base + i) for i in range(batch_size)]
    barrier = threading.Barrier(batch_size)

    with ThreadPoolExecutor(max_workers=batch_size) as pool:
        futs = [pool.submit(stream_fn, prompts[i], max_tokens, barrier) for i in range(batch_size)]
        results = [f.result() for f in futs]

    for idx, r in enumerate(results):
        u = r["usage"]
        if u.get("prompt_tokens") != prompt_len:
            raise AssertionError(f"req {idx}: expected prompt_tokens={prompt_len}, got {u}")
        if u.get("completion_tokens") != max_tokens:
            raise AssertionError(f"req {idx}: expected completion_tokens={max_tokens}, got {u}")
        if len(r["token_ts"]) < max(1, int(max_tokens * 0.85)):
            raise AssertionError(f"req {idx}: insufficient streamed timestamps ({len(r['token_ts'])}/{max_tokens})")

    t_all_prefill_done = max(r["token_ts"][0] for r in results)
    t_first_finish = min(r["token_ts"][-1] for r in results)
    if t_first_finish <= t_all_prefill_done:
        raise RuntimeError(f"No pure-decode overlap window for b={batch_size}, L={prompt_len}")

    per_req_medians: list[float] = []
    pooled_deltas_ms: list[float] = []
    overlap_counts: list[int] = []
    for r in results:
        ts = r["token_ts"]
        after = [k for k, t in enumerate(ts) if t > t_all_prefill_done and t <= t_first_finish]
        deltas = [(ts[k] - ts[k - 1]) * 1000.0 for k in after[1:] if k >= 1 and ts[k - 1] > t_all_prefill_done]
        overlap_counts.append(len(deltas))
        if deltas:
            per_req_medians.append(statistics.median(deltas))
            pooled_deltas_ms.extend(deltas)

    min_overlap = min(overlap_counts)
    if min_overlap < MIN_OVERLAP_STEPS:
        raise RuntimeError(f"Too few pure-decode overlap steps ({min_overlap} < {MIN_OVERLAP_STEPS})")

    return {
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "max_tokens": max_tokens,
        "min_overlap_steps": min_overlap,
        "median_itl_ms": statistics.median(per_req_medians),
        "pooled_p10_itl_ms": quantile(pooled_deltas_ms, 0.10),
        "pooled_p90_itl_ms": quantile(pooled_deltas_ms, 0.90),
    }
