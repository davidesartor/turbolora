#!/bin/bash -l
# Requeue watcher, run on a login node: resubmits every seed the sweep is short of, until done or LIFETIME_H runs out.
# Usage: [MAX_SLICE_H=12] [MIN_SLICE_H=2] [WATCH_MIN=10] [LIFETIME_H=48] \
#   setsid nohup slurm/watch.sh > .slurm-logs/sweep_watch-$(hostname)-$(date +%m%d-%H%M).out 2>&1 &
# Each pass picks the longest slice that still fits before the next cluster-wide maintenance window; whatever
# times out comes back as `partial` and this picks it up next pass.
# MAX_SLICE_H trades reload cost against schedulability: a short walltime backfills into gaps a long one cannot fit,
# but every slice re-pays ~10-20 min of init plus a full queue wait, which dominates once only a few seeds are left.

set -e
cd "$(dirname "$0")/.."
UV="$HOME/.local/bin/uv"
MAX_SLICE_H=${MAX_SLICE_H:-12}  # each slice re-pays model load and a fresh queue wait, so keep it long while few seeds are left
MIN_SLICE_H=${MIN_SLICE_H:-2}
WATCH_MIN=${WATCH_MIN:-10}
stop_at=$(($(date +%s) + ${LIFETIME_H:-48} * 3600))
submits=.slurm-logs/sweep_watch-submits.log

# Slurm never starts a job that would run into a cluster-wide maintenance window, so a slice longer than the gap
# just sits pending: take the longest that fits, capped at MAX_SLICE_H and floored at MIN_SLICE_H.
slice_hours() {
    local now next gap soonest=
    now=$(date +%s)
    for next in $(scontrol show res --oneliner 2>/dev/null |
        awk '/Flags=[^ ]*MAINT/ && /ALL_NODES/ {match($0, /StartTime=[^ ]+/); print substr($0, RSTART + 10, RLENGTH - 10)}'); do
        gap=$(($(date -d "$next" +%s) - now))
        [ "$gap" -gt 0 ] && { [ -z "$soonest" ] || [ "$gap" -lt "$soonest" ]; } && soonest=$gap
    done
    gap=$MAX_SLICE_H
    [ -n "$soonest" ] && gap=$(((soonest - 1800) / 3600))  # half an hour of margin for queue wait and model load
    [ "$gap" -gt "$MAX_SLICE_H" ] && gap=$MAX_SLICE_H
    [ "$gap" -lt "$MIN_SLICE_H" ] && gap=$MIN_SLICE_H
    echo "$gap"
}

# Sobol baseline, outside sweep.py's grid: resubmit seeds SOBOL_SEEDS of every existing cfg dir whose run.json lacks "steps" (final_adapter is rewritten every slice) and
# have no live job (a running task's comment is its seed dir, a pending one's is the cfg dir plus the array index)
SOBOL_SEEDS=${SOBOL_SEEDS:-0 1 2}
sobol_submit() {
    local live d s seeds task gpus
    live=$(squeue -u "$USER" -h -r -n tinylora-sobol -o "%k %K") || { echo "WARN squeue failed; skipping sobol"; return 0; }
    live=$(awk '{print ($1 ~ /seed[0-9]+$/) ? $1 : $1 "/seed" $2}' <<< "$live")
    for d in outputs/runs/*/*/tinylora-sobol/*/; do
        d=${d%/} seeds=
        for s in $SOBOL_SEEDS; do
            grep -qs '"steps"' "$d/seed$s/run.json" && continue
            grep -qxF "$d/seed$s" <<< "$live" || seeds+=",$s"
        done
        [ -n "$seeds" ] || continue
        # BO-style runs keep no training state, so 7-8B fits a 24 GB L4 and 1.5B a 16 GB A16
        gpus="l4|a40|l40s|a100-40g|a100-80g|h100|h200"; task=hard; [[ $d == *1.5b* ]] && { task=easy; gpus="a16|$gpus"; }
        echo "RUN=$d TASK=$task sbatch -J tinylora-sobol -a ${seeds#,} -t $JOB_TIME ${EXCLUDE:+-x $EXCLUDE}"
        sbatch --export=ALL,RUN="$d",TASK="$task" -J tinylora-sobol -a "${seeds#,}" -t "$JOB_TIME" --comment="$d" \
            -p gpu-highvram,gpu-preempt-highvram,gpu,gpu-preempt --constraint="$gpus" \
            ${EXCLUDE:+-x "$EXCLUDE"} slurm/train.sh
    done
}

sobol_missing() {
    local d s n=0
    for d in outputs/runs/*/*/tinylora-sobol/*; do
        for s in $SOBOL_SEEDS; do grep -qs '"steps"' "$d/seed$s/run.json" || n=$((n + 1)); done
    done
    echo "$n"
}

while :; do
    echo "== $(date -u +%FT%TZ)"
    # exclude a node only once >=2 of my jobs died there in 24 h with a GPU fault at the end of their log; one-offs are transient
    node_fault='busy or unavailable|No CUDA GPUs are available|cudaErrorDevicesUnavailable|error 805|CUDA driver initialization failed'
    bad=$(sacct -u "$USER" -X -n -P -S now-24hours --format=JobID,JobName,State,NodeList |
        while IFS="|" read -r id name state node; do
            [ "$state" = FAILED ] && tail -n 50 ".slurm-logs/$name-${id/_/-}.out" 2>/dev/null | grep -qE "$node_fault" && echo "$node"
        done | sort | uniq -c | awk '$1 >= 2 {print $2}' | paste -sd,)
    if [ -n "$bad" ]; then export EXCLUDE="$bad"; echo "excluding $bad"; else unset EXCLUDE; fi

    JOB_TIME="$(slice_hours):00:00"
    echo "slice $JOB_TIME"
    # the counts line is `done=N` alone only when every grid seed is finished; a status that errored says nothing,
    # so never read it as completion -- that once exited the watcher and left the grid idle for days
    if ! summary=$("$UV" run slurm/sweep.py status); then
        echo "WARN sweep.py status failed; skipping this pass"
    elif [ -z "$(echo "$summary" | tail -1 | sed 's/done=[0-9]*//' | tr -d ' ')" ]; then
        sobol_submit | tee -a "$submits"
        left=$(sobol_missing)
        [ "$left" -eq 0 ] && { echo "training grid and sobol complete"; exit 0; }
        echo "training grid complete; $left sobol seeds left"
    else
        sobol_submit | tee -a "$submits"
        "$UV" run slurm/sweep.py submit --go --time "$JOB_TIME" | tee -a "$submits"
        # a pending seed submitted under a shorter slice than we can now afford would idle until the window: stretch it
        squeue -u "$USER" -h -t PENDING -n lora-grpo,loraxs-grpo,tinylora-grpo,tinylora-turbo,tinylora-sobol,train_tinylora,train_turbo,train_lora,train_loraxs -o "%i %l" |
            awk -v want="$JOB_TIME" '$2 != want && $2 !~ /-/ {print $1}' |
            while read -r j; do scontrol update JobId="$j" TimeLimit="$JOB_TIME" 2>/dev/null || true; done
        # a seed relaunched many times is failing in minutes, not training: flag it, the log line names the cfg and seed
        grep -E '^(RUN|MODEL)=' "$submits" | sed 's/ --begin=[^ ]*//' | sort | uniq -c | awk '$1 >= 5 {print "WARN relaunched", $1, "times:", $0}'
    fi

    [ "$(date +%s)" -lt "$stop_at" ] || { echo "== lifetime over, restart by hand"; exit 0; }
    sleep $((WATCH_MIN * 60))
done

