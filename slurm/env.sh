# Unity job environment, sourced by train.sh and eval.sh (both run from the stored copy, this file from the live tree).

set -e
cd "${SLURM_SUBMIT_DIR:?}"
module load cuda/13.1
export HF_HOME="$PWD/.hf-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1  # everything is cached; mass starts hit the HF 429 rate limit
export UNSLOTH_COMPILE_LOCATION=/tmp/unsloth-cache TRITON_CACHE_DIR=/tmp/triton VLLM_CACHE_ROOT=/tmp/vllm  # job-private: shared over NFS they hit ESTALE
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
UV="$HOME/.local/bin/uv"

# `uv run` with Slurm's stop signals (preemption TERM with 900 s grace, wall-limit USR1) forwarded as USR1 so python checkpoints;
# a trapped signal returns `wait` early (128+sig, fatal under set -e), so keep waiting until python exits and return its status
run() {
    "$UV" run "$@" &
    local pid=$! status=0
    trap 'kill -USR1 "$pid"' USR1 TERM
    while kill -0 "$pid" 2>/dev/null; do wait "$pid" && status=0 || status=$?; done
    return "$status"
}

# eval.py exits via os._exit, so the vLLM engine core can outlive it and keep the GPU; the next engine wants 90% of it
release_gpu() {
    for _ in $(seq 12); do
        [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ] && return
        sleep 5
    done
    nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9
    sleep 5
}
