"""Intra-node collective microbenchmark (2 / 4 / 8 GPUs, 8 KiB - 64 MiB, Graph & Eager).

Measures both HIP/CUDA Graph capture and Eager modes for:
  - RCCL/NCCL AllReduce, AllGather, ReduceScatter, All-to-All
  - AITER Custom AllReduce, AllGather, ReduceScatter (where eligible on ROCm)

Usage:
  1) Measure each world size W in {2, 4, 8} inside the ROCm/CUDA container:
     torchrun --standalone --nproc_per_node=2 collectors/bench_collectives.py --out ./comm/collectives_w2.json
     torchrun --standalone --nproc_per_node=4 collectors/bench_collectives.py --out ./comm/collectives_w4.json
     torchrun --standalone --nproc_per_node=8 collectors/bench_collectives.py --out ./comm/collectives_w8.json

  2) Merge the measured JSONs into a ready-to-use hardware profile (pure CPU, no torch needed):
     python3 collectors/bench_collectives.py --merge-profile \
       --in-dir ./comm --hardware mi325x --hbm-peak-gbps 6000 \
       --out profiles/comm_mi325.json
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any, Callable

# 8 KiB to 64 MiB (total buffer bytes, all multiples of 16 bytes and world_size * 2).
# Includes 40 MiB (41943040 = 4096 * 5120 * 2, exact 4K BF16 hidden state for 5120-dim models).
MSG_SIZES_BYTES: tuple[int, ...] = (
    8 * 1024,
    16 * 1024,
    32 * 1024,
    64 * 1024,
    128 * 1024,
    256 * 1024,
    524288,
    1 * 1024 * 1024,
    2 * 1024 * 1024,
    4 * 1024 * 1024,
    8 * 1024 * 1024,
    16 * 1024 * 1024,
    32 * 1024 * 1024,
    40 * 1024 * 1024,
    64 * 1024 * 1024,
)

COLLECTIVE_NAMES: tuple[str, ...] = (
    "rccl_all_reduce",
    "rccl_all_gather",
    "rccl_reduce_scatter",
    "rccl_all_to_all",
    "aiter_all_reduce",
    "aiter_all_gather",
    "aiter_reduce_scatter",
)


def _fit_linear_floor_and_bw(pts: list[list[float]]) -> dict[str, float]:
    """Fit floor_us (from smallest message) and effective bandwidth bw_gbps (from >= 2 MiB)."""
    if not pts:
        raise ValueError("Cannot fit floor/bw from empty collective curve")
    pts_sorted = sorted(pts, key=lambda x: x[0])
    floor_us = float(pts_sorted[0][1]) * 1000.0
    large = [p for p in pts_sorted if p[0] >= 2 * 1024 * 1024]
    if len(large) >= 2:
        b0, t0 = float(large[0][0]), float(large[0][1]) / 1000.0
        b1, t1 = float(large[-1][0]), float(large[-1][1]) / 1000.0
        slope_s_per_b = max(1e-15, (t1 - t0) / max(1.0, b1 - b0))
    else:
        b1, t1 = float(pts_sorted[-1][0]), float(pts_sorted[-1][1]) / 1000.0
        slope_s_per_b = max(1e-15, t1 / max(1.0, b1))
    bw_gbps = (1.0 / slope_s_per_b) / 1e9
    return {"floor_us": round(floor_us, 3), "bw_gbps": round(bw_gbps, 2)}


def merge_collective_jsons_to_profile(
    in_dir: Path,
    *,
    hardware: str,
    hbm_peak_gbps: float,
    custom_ar_max_bytes: int = 8 * 1024 * 1024,
    world_sizes: tuple[int, ...] = (2, 4, 8),
    source: str | None = None,
) -> dict[str, Any]:
    """Merge collectives_w{2,4,8}.json into a profiles/comm_<arch>.json dictionary."""
    collectives: dict[str, dict[str, dict[str, list[list[float]]]]] = {
        c: {"graph": {}, "eager": {}} for c in COLLECTIVE_NAMES
    }
    local_custom_ar: dict[str, dict[str, float]] = {}

    for w in world_sizes:
        p = in_dir / f"collectives_w{w}.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing collective measurement file: {p}")
        raw = json.loads(p.read_text())["collectives"]
        for c in COLLECTIVE_NAMES:
            if c not in raw:
                continue
            for mode in ("graph", "eager"):
                rows = raw[c].get(mode) or []
                if rows:
                    collectives[c][mode][str(w)] = [
                        [int(r["bytes"]), float(r["gpu_ms"])] for r in rows
                    ]
        # Prefer AITER custom AR graph curve when available; otherwise fall back to RCCL AR graph
        ar_pts = collectives["aiter_all_reduce"]["graph"].get(str(w)) or collectives["rccl_all_reduce"]["graph"].get(str(w))
        if not ar_pts:
            raise ValueError(f"No graph AllReduce curve found for world_size={w} in {p}")
        local_custom_ar[str(w)] = _fit_linear_floor_and_bw(ar_pts)

    # Drop empty optional collective blocks (e.g. if AITER was unavailable on a non-ROCm host)
    non_empty_collectives = {
        c: by_mode
        for c, by_mode in collectives.items()
        if any(by_mode[m] for m in ("graph", "eager"))
    }

    return {
        "hardware": str(hardware),
        "hbm_peak_gbps": float(hbm_peak_gbps),
        "custom_ar_max_bytes": int(custom_ar_max_bytes),
        "table19_custom_ar": local_custom_ar,
        "local_aiter_ar": local_custom_ar,
        "rccl_ar_ms": non_empty_collectives["rccl_all_reduce"]["eager"],
        "collectives": non_empty_collectives,
        "source": source
        or (
            f"{hardware} intra-node collective microbenchmark "
            f"(world_sizes={list(world_sizes)}, 8 KiB-64 MiB, Graph & Eager)"
        ),
    }


def _run_benchmark(out_path: Path) -> None:
    import torch
    import torch.distributed as dist

    def _sync_max_ms(local_ms: float, device: torch.device) -> float:
        t = torch.tensor([local_ms], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return float(t.item())

    def _bench_eager(
        fn: Callable[[], None],
        device: torch.device,
        *,
        iters: int,
        trials: int = 5,
        warmup: int = 8,
    ) -> dict[str, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        dist.barrier()

        gpu_samples: list[float] = []
        wall_samples: list[float] = []
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        for _ in range(trials):
            dist.barrier()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            start_ev.record()
            for _ in range(iters):
                fn()
            end_ev.record()
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            gpu_samples.append(start_ev.elapsed_time(end_ev) / float(iters))
            wall_samples.append(((t1 - t0) * 1000.0) / float(iters))

        gpu_med = _sync_max_ms(statistics.median(gpu_samples), device)
        wall_med = _sync_max_ms(statistics.median(wall_samples), device)
        return {"gpu_ms": round(gpu_med, 6), "wall_ms": round(wall_med, 6), "iters": iters}

    def _bench_graph(
        fn: Callable[[], None],
        device: torch.device,
        *,
        iters: int,
        trials: int = 5,
        warmup: int = 6,
        capture_ctx_factory: Callable[[], Any] | None = None,
    ) -> dict[str, float] | None:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                fn()
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        ctx = capture_ctx_factory() if capture_ctx_factory is not None else nullcontext()
        try:
            with ctx:
                with torch.cuda.graph(graph, stream=stream):
                    for _ in range(iters):
                        fn()
        except Exception as exc:
            if dist.get_rank() == 0:
                print(f"  [warn] graph capture failed: {exc}", flush=True)
            return None

        for _ in range(4):
            graph.replay()
        torch.cuda.synchronize(device)
        dist.barrier()

        gpu_samples: list[float] = []
        wall_samples: list[float] = []
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        for _ in range(trials):
            dist.barrier()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            start_ev.record()
            graph.replay()
            end_ev.record()
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            gpu_samples.append(start_ev.elapsed_time(end_ev) / float(iters))
            wall_samples.append(((t1 - t0) * 1000.0) / float(iters))

        del graph
        torch.cuda.synchronize(device)
        gpu_med = _sync_max_ms(statistics.median(gpu_samples), device)
        wall_med = _sync_max_ms(statistics.median(wall_samples), device)
        return {"gpu_ms": round(gpu_med, 6), "wall_ms": round(wall_med, 6), "iters": iters}

    def _make_aiter_comm(cpu_group: Any, device: torch.device) -> Any | None:
        try:
            from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
                AiterCustomAllreduce,
            )

            comm = AiterCustomAllreduce(cpu_group, device)
            return None if comm.disabled else comm
        except Exception as exc:
            if dist.get_rank() == 0:
                print(f"[warn] AiterCustomAllreduce unavailable: {exc}", flush=True)
            return None

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    cpu_group = dist.new_group(backend="gloo")

    aiter_comm = _make_aiter_comm(cpu_group, device)
    if rank == 0:
        print(
            f"[info] world_size={world_size}, device={torch.cuda.get_device_name(device)}, "
            f"torch={torch.__version__}, hip={getattr(torch.version, 'hip', None)}, "
            f"aiter_custom={'enabled' if aiter_comm is not None else 'disabled'}",
            flush=True,
        )

    results: dict[str, dict[str, list[dict[str, Any]]]] = {
        c: {"eager": [], "graph": []} for c in COLLECTIVE_NAMES
    }

    dtype = torch.bfloat16
    elem_bytes = 2

    for nbytes in MSG_SIZES_BYTES:
        iters = 20 if nbytes <= 4 * 1024 * 1024 else 10
        total_elems = (nbytes // elem_bytes // world_size) * world_size
        local_elems = total_elems // world_size
        actual_bytes = total_elems * elem_bytes

        cols = 5120 if (local_elems % 5120 == 0) else (256 if local_elems % 256 == 0 else 64)
        local_rows = local_elems // cols
        total_rows = total_elems // cols

        buf_full = torch.ones((total_rows, cols), dtype=dtype, device=device)
        buf_full_out = torch.empty_like(buf_full)
        buf_local = torch.ones((local_rows, cols), dtype=dtype, device=device)
        buf_local_out = torch.empty_like(buf_local)

        # 1. RCCL/NCCL AllReduce
        e_ar = _bench_eager(lambda: dist.all_reduce(buf_full), device, iters=iters)
        g_ar = _bench_graph(lambda: dist.all_reduce(buf_full), device, iters=iters)
        results["rccl_all_reduce"]["eager"].append({"bytes": actual_bytes, **e_ar})
        if g_ar is not None:
            results["rccl_all_reduce"]["graph"].append({"bytes": actual_bytes, **g_ar})

        # 2. RCCL/NCCL AllGather (total output = actual_bytes)
        e_ag = _bench_eager(
            lambda: dist.all_gather_into_tensor(buf_full_out, buf_local), device, iters=iters
        )
        g_ag = _bench_graph(
            lambda: dist.all_gather_into_tensor(buf_full_out, buf_local), device, iters=iters
        )
        results["rccl_all_gather"]["eager"].append({"bytes": actual_bytes, **e_ag})
        if g_ag is not None:
            results["rccl_all_gather"]["graph"].append({"bytes": actual_bytes, **g_ag})

        # 3. RCCL/NCCL ReduceScatter (total input = actual_bytes)
        e_rs = _bench_eager(
            lambda: dist.reduce_scatter_tensor(buf_local_out, buf_full), device, iters=iters
        )
        g_rs = _bench_graph(
            lambda: dist.reduce_scatter_tensor(buf_local_out, buf_full), device, iters=iters
        )
        results["rccl_reduce_scatter"]["eager"].append({"bytes": actual_bytes, **e_rs})
        if g_rs is not None:
            results["rccl_reduce_scatter"]["graph"].append({"bytes": actual_bytes, **g_rs})

        # 4. RCCL/NCCL All-to-All (uniform split, per-rank buffer = actual_bytes)
        e_a2a = _bench_eager(
            lambda: dist.all_to_all_single(buf_full_out, buf_full), device, iters=iters
        )
        g_a2a = _bench_graph(
            lambda: dist.all_to_all_single(buf_full_out, buf_full), device, iters=iters
        )
        results["rccl_all_to_all"]["eager"].append({"bytes": actual_bytes, **e_a2a})
        if g_a2a is not None:
            results["rccl_all_to_all"]["graph"].append({"bytes": actual_bytes, **g_a2a})

        # 5. AITER Custom AR / AG / RS (when eligible)
        if aiter_comm is not None:
            cap_factory = getattr(aiter_comm._impl, "capture", None)

            if aiter_comm.should_custom_ar(buf_full):
                e_car = _bench_eager(lambda: aiter_comm.custom_all_reduce(buf_full), device, iters=iters)
                g_car = _bench_graph(
                    lambda: aiter_comm.custom_all_reduce(buf_full),
                    device,
                    iters=iters,
                    capture_ctx_factory=cap_factory,
                )
                results["aiter_all_reduce"]["eager"].append({"bytes": actual_bytes, **e_car})
                if g_car is not None:
                    results["aiter_all_reduce"]["graph"].append({"bytes": actual_bytes, **g_car})

            if hasattr(aiter_comm, "should_custom_ag") and aiter_comm.should_custom_ag(buf_local):
                e_cag = _bench_eager(
                    lambda: aiter_comm.custom_all_gather(buf_local, dim=0), device, iters=iters
                )
                g_cag = _bench_graph(
                    lambda: aiter_comm.custom_all_gather(buf_local, dim=0),
                    device,
                    iters=iters,
                    capture_ctx_factory=cap_factory,
                )
                results["aiter_all_gather"]["eager"].append({"bytes": actual_bytes, **e_cag})
                if g_cag is not None:
                    results["aiter_all_gather"]["graph"].append({"bytes": actual_bytes, **g_cag})

            if hasattr(aiter_comm, "should_custom_rs") and aiter_comm.should_custom_rs(buf_full, dim=0):
                e_crs = _bench_eager(
                    lambda: aiter_comm.custom_reduce_scatter(buf_full, buf_local_out, dim=0),
                    device,
                    iters=iters,
                )
                g_crs = _bench_graph(
                    lambda: aiter_comm.custom_reduce_scatter(buf_full, buf_local_out, dim=0),
                    device,
                    iters=iters,
                    capture_ctx_factory=cap_factory,
                )
                results["aiter_reduce_scatter"]["eager"].append({"bytes": actual_bytes, **e_crs})
                if g_crs is not None:
                    results["aiter_reduce_scatter"]["graph"].append({"bytes": actual_bytes, **g_crs})

        if rank == 0:
            car_s = (
                f"aiter_ar={results['aiter_all_reduce']['graph'][-1]['gpu_ms']:.4f}"
                if results["aiter_all_reduce"]["graph"]
                and results["aiter_all_reduce"]["graph"][-1]["bytes"] == actual_bytes
                else "aiter_ar=n/a"
            )
            print(
                f"  bytes={actual_bytes:>10d} | graph_ms: "
                f"ar={g_ar['gpu_ms'] if g_ar else -1:.4f} "
                f"ag={g_ag['gpu_ms'] if g_ag else -1:.4f} "
                f"rs={g_rs['gpu_ms'] if g_rs else -1:.4f} "
                f"a2a={g_a2a['gpu_ms'] if g_a2a else -1:.4f} {car_s}",
                flush=True,
            )

        del buf_full, buf_full_out, buf_local, buf_local_out
        torch.cuda.empty_cache()

    if aiter_comm is not None:
        aiter_comm.close()

    if rank == 0:
        payload = {
            "world_size": world_size,
            "device": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "hip_version": getattr(torch.version, "hip", None),
            "dtype": "bfloat16",
            "collectives": results,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[done] wrote {out_path}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser(description="Intra-node collective microbenchmark & profile merger")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON path")
    ap.add_argument(
        "--merge-profile",
        action="store_true",
        help="Merge collectives_w{2,4,8}.json from --in-dir into a profiles/comm_<arch>.json file",
    )
    ap.add_argument("--in-dir", type=Path, help="Directory containing collectives_w{2,4,8}.json (for --merge-profile)")
    ap.add_argument("--hardware", default="mi325x", help="Hardware name for profile (e.g. mi325x, mi355x)")
    ap.add_argument("--hbm-peak-gbps", type=float, default=6000.0, help="Peak HBM bandwidth in GB/s (MI325X=6000, MI355X=8000)")
    ap.add_argument("--custom-ar-max-bytes", type=int, default=8 * 1024 * 1024, help="Default custom AR byte cap")
    ap.add_argument("--source", default=None, help="Optional provenance string written into profile JSON")
    args = ap.parse_args()

    if args.merge_profile:
        if args.in_dir is None:
            ap.error("--merge-profile requires --in-dir")
        prof = merge_collective_jsons_to_profile(
            args.in_dir,
            hardware=args.hardware,
            hbm_peak_gbps=args.hbm_peak_gbps,
            custom_ar_max_bytes=args.custom_ar_max_bytes,
            source=args.source,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(prof, indent=2) + "\n")
        print(f"[done] merged profile -> {args.out}")
        return

    _run_benchmark(args.out)


if __name__ == "__main__":
    main()
