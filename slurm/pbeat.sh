#!/bin/bash -l
# One shard of LlMBO/scripts/pbeat.py (GP refit per LlMBO snapshot for the θ = 0 rule). Usage: sbatch slurm/pbeat.sh; then `uv run ... pbeat.py --merge`.
#SBATCH -J pbeat
#SBATCH -a 0-39%20
#SBATCH -p cpu,cpu-preempt
#SBATCH --requeue
#SBATCH -c 1
#SBATCH --mem=6G
#SBATCH -t 04:00:00
#SBATCH -o .slurm-logs/%x-%A-%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
hostname; date
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
"$HOME/.local/bin/uv" run --with matplotlib LlMBO/scripts/pbeat.py --shard "$SLURM_ARRAY_TASK_ID/${SLURM_ARRAY_TASK_COUNT:?}"
