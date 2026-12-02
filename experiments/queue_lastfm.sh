#!/usr/bin/env bash
# LastFM ablation queue: waits for a GPU with 21 GB free, runs step A, then step B, one at a time.
#   step A: same settings as the LightGCN-teacher distillation run, with distillation off (the control)
#   step B: same settings, with the physics-inspired BSPM model as the teacher
# usage: tmux new-session -d -s tokenrec_queue "bash experiments/queue_lastfm.sh >> logs/queue_lastfm.log 2>&1"
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the repository root (the folder above experiments/)
mkdir -p "$P/logs"
# The GPUs are shared and nearly full. Gradient checkpointing keeps the same math and batch size; its measured peak
# is 3.8 GiB. The cap stops PyTorch's cache from holding more than 6 GiB, and asking for 9 GB free leaves room for
# the other users' jobs.
NEED=9000  # MiB
COMMON=(--dataset LastFM --cf_model lgnprop --loss softmax --tau 0.1 --mask_known --fast --valid_mode holdout
        --valid_every 10 --save_last --eval_clean --epochs 100 --batch 128 --grad_ckpt --gpu_mem_gib 6)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less fragmentation from the varying prompt lengths
[ -f "$P/activate.sh" ] && source "$P/activate.sh"  # optional: put your own environment setup in activate.sh
cd "$P/code" || exit 1

wait_gpu() {
  while true; do
    read -r GPU FREE <<< "$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | tr ',' ' ')"
    if [ "$FREE" -ge "$NEED" ]; then echo "$(date '+%F %T') GPU $GPU has $FREE MiB free"; return; fi
    echo "$(date '+%F %T') waiting for a free GPU: best is GPU $GPU with $FREE MiB free"
    sleep 120
  done
}

run_step() {  # label, log name, extra flags
  local label=$1 log=$2
  shift 2
  for attempt in 1 2 3; do
    wait_gpu
    echo "$(date '+%F %T') starting $label, attempt $attempt, on GPU $GPU"
    CUDA_VISIBLE_DEVICES=$GPU python -u main.py "${COMMON[@]}" "$@" > "$P/logs/$log.log" 2>&1
    if grep -q "clean_test_hit@20" "$P/logs/$log.log"; then
      echo "$(date '+%F %T') finished $label"
      return 0
    fi
    echo "$(date '+%F %T') $label failed; keeping its log as $log.attempt$attempt.log"
    cp "$P/logs/$log.log" "$P/logs/$log.attempt$attempt.log"
    sleep 300
  done
  echo "$(date '+%F %T') giving up on $label after 3 attempts"
  return 1
}

run_step "step A (distillation off)" lastfm_maskknown --run_name _maskknown || exit 1
run_step "step B (BSPM teacher)" lastfm_kd_bspm --kd_teacher ../src/teacher/bspm-LastFM.pt --kd_weight 1.0 --run_name _kd_bspm
echo "$(date '+%F %T') queue done"
