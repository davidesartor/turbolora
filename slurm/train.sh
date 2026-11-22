#!/bin/bash -l
# Seed array of one grid cell, seed = array index. Usage: RUN=outputs/runs/<family>/<model>/<adapter>/<cfg> TASK=hard sbatch [-a 0] slurm/train.sh [extra args]
# <adapter> picks the trainer; <cfg> = r<rank>[-u<proj_dim>][-b<batch>][-t1][-<tag>] sets --rank/--proj-dim/--batch, -t1 = --no-greedy.
# 1.5B fits an L4: sbatch --constraint='l4|a40|l40s|a100-40g|a100-80g|h100|h200'
#SBATCH -J train
#SBATCH -a 0-2
#SBATCH -p gpu-highvram,gpu-preempt-highvram,gpu,gpu-preempt
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --gpus=1
#SBATCH --constraint=a40|l40s|a100-40g|a100-80g|h100|h200
#SBATCH -c 2  # jobs keep ~1 core busy; 8 left GPUs stranded on CPU-full nodes
#SBATCH --mem=60G
#SBATCH -t 24:00:00
#SBATCH -o .slurm-logs/%x-%A-%a.out

source "${SLURM_SUBMIT_DIR:?}/slurm/env.sh"

declare -A TRAINER=([lora-grpo]=train_lora [loraxs-grpo]=train_loraxs [tinylora-grpo]=train_tinylora [tinylora-turbo]=train_turbolora [tinylora-sobol]=train_sobol)
read -r MODEL ADAPTER CFG <<< "$(awk -F/ '{print $(NF-2), $(NF-1), $NF}' <<< "${RUN:?}")"
[[ $CFG =~ ^r([0-9]+)(-u([0-9]+))?(-b([0-9]+))?(-t1)? ]] || { echo "bad cfg $CFG" >&2; exit 1; }
size=(--rank "${BASH_REMATCH[1]}" ${BASH_REMATCH[3]:+--proj-dim ${BASH_REMATCH[3]}} ${BASH_REMATCH[5]:+--batch ${BASH_REMATCH[5]}} ${BASH_REMATCH[6]:+--no-greedy})

# seed dir tagged into the task's comment, which sweep.py reads via squeue %k
OUT="$RUN/seed${SLURM_ARRAY_TASK_ID:?}"
scontrol update job="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" comment="$OUT" || true

run -m "turbolora.${TRAINER[$ADAPTER]:?no trainer for $ADAPTER}" --model "$MODEL" --task "${TASK:?}" --out "$OUT" --seed "$SLURM_ARRAY_TASK_ID" "${size[@]}" "$@"
