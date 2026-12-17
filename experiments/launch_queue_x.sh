#!/usr/bin/env bash
# Runs the jobs in a job file one after another. Each job waits for a GPU that has NEED MiB free and does not
# already run one of our training processes (so two of our runs never share a GPU), then runs with up to
# TRIES attempts (default 3). Several of these queues can run at once; a lock stops two of them picking the same GPU.
# EXCLUDE="2" makes the queue skip GPU 2 (our runs there were killed from outside on 12 Nov 2026).
# SHARE=1 lets a run start on a GPU that already runs one of ours (only EXCLUDE and NEED apply).
# usage: tmux new-session -d -s <name> "bash launch_queue.sh <name> <job file> >> ../logs/queue_<name>.log 2>&1"
# job file: one job per line: <log name> <main.py arguments...>
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the repository root (the folder above experiments/)
mkdir -p "$P/logs"
NAME=$1
JOBS=$2
NEED=${NEED:-9000}
LOCK="$P/logs/.gpu_pick.lock"
ME=$(id -u)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f "$P/activate.sh" ] && source "$P/activate.sh"  # optional: put your own environment setup in activate.sh
cd "$P/code" || exit 1

our_gpus() {  # indices of GPUs that already run one of our main.py processes
  local map
  map=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | tr -d ' ')
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | tr -d ' ' | while IFS=, read -r uuid pid; do
    read -r uid args <<< "$(ps -o uid=,args= -p "$pid" 2>/dev/null)"
    if [ "$uid" = "$ME" ] && [[ "$args" == *main.py* ]]; then echo "$map" | grep "$uuid" | cut -d, -f1; fi
  done | sort -u
}

pick_gpu() {  # sets GPU and FREE, and returns while holding the lock on fd 9
  while true; do
    exec 9>"$LOCK"
    flock 9
    local busy
    busy=" $([ -n "${SHARE:-}" ] || our_gpus | tr '\n' ' ') ${EXCLUDE:-} "  # EXCLUDE: GPU indices this queue never uses
    read -r GPU FREE <<< "$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ' |
      while read -r i f; do [[ "$busy" == *" $i "* ]] || echo "$i $f"; done | sort -k2 -nr | head -1)"
    if [ -n "$GPU" ] && [ "$FREE" -ge "$NEED" ]; then return; fi
    flock -u 9
    echo "$(date '+%F %T') [$NAME] waiting: no GPU with $NEED MiB free and none of our runs (best: GPU ${GPU:-none}, ${FREE:-0} MiB)"
    sleep 120
  done
}

while read -r LOG ARGS; do
  [ -z "$LOG" ] && continue
  case "$LOG" in \#*) continue ;; esac
  ok=0
  for attempt in $(seq 1 "${TRIES:-3}"); do
    pick_gpu
    echo "$(date '+%F %T') [$NAME] starting $LOG, attempt $attempt, on GPU $GPU ($FREE MiB free)"
    CUDA_VISIBLE_DEVICES=$GPU python -u main.py $ARGS < /dev/null > "$P/logs/$LOG.log" 2>&1 9>&- &
    PID=$!
    sleep 120  # let the run take its GPU memory before another queue picks a GPU
    flock -u 9
    wait $PID
    if grep -q "clean_test_hit@20" "$P/logs/$LOG.log"; then
      echo "$(date '+%F %T') [$NAME] finished $LOG"
      ok=1
      break
    fi
    echo "$(date '+%F %T') [$NAME] $LOG failed; log kept as $LOG.attempt$attempt.log"
    cp "$P/logs/$LOG.log" "$P/logs/$LOG.attempt$attempt.log"
    sleep 300
  done
  [ "$ok" = 1 ] || echo "$(date '+%F %T') [$NAME] giving up on $LOG after ${TRIES:-3} attempts"
done < "$JOBS"
echo "$(date '+%F %T') [$NAME] queue done"
