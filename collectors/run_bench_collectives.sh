#!/usr/bin/env bash
# Slurm wrapper to run collectors/bench_collectives.py on W in {2, 4, 8} GPUs.
#
# Example (run sequentially on an 8-GPU ROCm node):
#   IMAGE=vllm/vllm-openai-rocm:v0.34.0 OUT_DIR=./comm_out \
#     sbatch -p gpu-batch --gres=gpu:2 collectors/run_bench_collectives.sh 2
#   IMAGE=vllm/vllm-openai-rocm:v0.34.0 OUT_DIR=./comm_out \
#     sbatch -p gpu-batch --gres=gpu:4 collectors/run_bench_collectives.sh 4
#   IMAGE=vllm/vllm-openai-rocm:v0.34.0 OUT_DIR=./comm_out \
#     sbatch -p gpu-batch --gres=gpu:8 collectors/run_bench_collectives.sh 8

#SBATCH --job-name=tplaw-comm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00

set -Eeuo pipefail

W="${1:?Usage: sbatch --gres=gpu:<W> collectors/run_bench_collectives.sh <W>}"
IMAGE="${IMAGE:?Set IMAGE=<rocm-container-image>}"
OUT_DIR="${OUT_DIR:-$(pwd)/comm_results}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p "$OUT_DIR"

DEV_ARGS=$(python3 - "$W" <<'PY'
import os, re, sys, time
from pathlib import Path

w = int(sys.argv[1])
raw = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS")
assert raw, "Missing SLURM_STEP_GPUS/SLURM_JOB_GPUS; run under sbatch/srun"
indices = [int(x) for x in raw.split(",")][:w]
assert len(indices) == w, (indices, w)
devices = sorted(
    re.findall(r"^Name=gpu File=(/dev/dri/renderD\d+)", Path("/etc/slurm/gres.conf").read_text(), re.M),
    key=lambda p: int(p.split("renderD")[1]),
)
assigned = [Path(devices[i]) for i in indices]
deadline = time.monotonic() + 60
while True:
    used = [int(Path("/sys/class/drm", d.name, "device/mem_info_vram_used").read_text()) for d in assigned]
    if max(used) <= 1024**3:
        break
    if time.monotonic() >= deadline:
        raise RuntimeError(f"Assigned GPUs did not clear VRAM: {used}")
    time.sleep(2)
print(" ".join(f"--device={d}" for d in assigned))
PY
)

VIS=$(python3 -c "print(','.join(str(i) for i in range($W)))")
echo "[info] job=${SLURM_JOB_ID:-local} W=$W IMAGE=$IMAGE OUT_DIR=$OUT_DIR VIS=$VIS"

docker run --rm --pull=never \
    --device=/dev/kfd $DEV_ARGS \
    --group-add video --security-opt seccomp=unconfined \
    --ipc=host --network host \
    --env "ROCR_VISIBLE_DEVICES=$VIS" \
    --env OMP_NUM_THREADS=4 \
    --env VLLM_ROCM_USE_AITER=1 \
    --mount "type=bind,src=$REPO_DIR/collectors,dst=/collectors,readonly" \
    --mount "type=bind,src=$OUT_DIR,dst=/out" \
    --entrypoint torchrun "$IMAGE" \
    --standalone --nproc_per_node="$W" \
    /collectors/bench_collectives.py --out "/out/collectives_w${W}.json"

echo "[done] finished W=$W -> $OUT_DIR/collectives_w${W}.json"
