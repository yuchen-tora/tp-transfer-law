#!/usr/bin/env bash
#SBATCH --job-name=tp-transfer-sweep
#SBATCH --partition=gpu-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -Eeuo pipefail
cd "$SLURM_SUBMIT_DIR"
export TZ=Asia/Shanghai
export OMP_NUM_THREADS=16
export PYTHONUNBUFFERED=1

PRESET="${1:?Usage: sbatch --gres=gpu:<tp> collectors/run_slurm.sh <preset> <tp> <out_dir>}"
TP="${2:?Missing tp}"
OUT_DIR="${3:?Missing out_dir}"
mkdir -p logs "$OUT_DIR"

srun --ntasks=1 --gres="gpu:$TP" python3 collectors/sweep.py \
    --preset "$PRESET" --tp "$TP" --out "$OUT_DIR"
