#!/bin/bash -l
# Test-set eval, results under eval@K; --skip-existing makes a rerun resume.
#   adapters, one engine load: ADAPTERS="outputs/runs/.../snapshots/step-000393 ..." [TASKS="gsm8k math500"] [SAMPLES=4] sbatch slurm/eval.sh
#   base models, one load per model and K: MODEL="qwen2.5-7b qwen2.5-7b-math" [SAMPLES="1 4"] [SHOW=5] [TP=2] sbatch slurm/eval.sh
#SBATCH -J eval
#SBATCH -p gpu-highvram,gpu-preempt-highvram
#SBATCH --requeue
#SBATCH --gpus=1
#SBATCH --constraint=a40|l40s|a100-40g|a100-80g|h100|h200
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH -t 04:00:00
#SBATCH -o .slurm-logs/%x-%j.out

source "${SLURM_SUBMIT_DIR:?}/slurm/env.sh"

common=(--tasks ${TASKS:-gsm8k} --tp "${TP:-1}" --skip-existing ${SHOW:+--show $SHOW})
if [ -n "$ADAPTERS" ]; then
    "$UV" run -m turbolora.eval --adapters $ADAPTERS --samples "${SAMPLES:-1}" "${common[@]}"
    exit
fi
for model in ${MODEL:?set ADAPTERS or MODEL}; do
    for samples in ${SAMPLES:-1}; do
        "$UV" run -m turbolora.eval --model "$model" --samples "$samples" "${common[@]}"
        release_gpu
    done
done
