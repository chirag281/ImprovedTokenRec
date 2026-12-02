#!/usr/bin/env bash
# Phase 2: Clothing and Beauty, one run at a time on one shared GPU.
# Starts when the LastFM queue and the teacher prep are both done. The teacher is chosen by a rule fixed before
# step B's result existed: BSPM if its LastFM clean NDCG@20 is at least the LightGCN teacher's, else LightGCN.
# Order: Clothing KD, Beauty KD (the headline numbers), then Clothing and Beauty without distillation (control).
# usage: tmux new-session -d -s tokenrec_phase2 "bash experiments/queue_phase2.sh >> logs/queue_phase2.log 2>&1"
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the repository root (the folder above experiments/)
mkdir -p "$P/logs"
NEED=9000  # MiB free on one GPU before a run starts
COMMON=(--n_token 512 --cf_model lgnprop --loss softmax --tau 0.1 --mask_known --fast --valid_mode holdout
        --valid_every 10 --save_last --eval_clean --epochs 100 --batch 128 --grad_ckpt --gpu_mem_gib 6)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f "$P/activate.sh" ] && source "$P/activate.sh"  # optional: put your own environment setup in activate.sh
cd "$P/code" || exit 1

until grep -q "queue done" "$P/logs/queue_lastfm.log" 2>/dev/null && grep -q "prep done" "$P/logs/prep_teachers.log" 2>/dev/null; do
  echo "$(date '+%F %T') waiting for the LastFM queue and the teacher prep to finish"
  sleep 600
done

ndcg() { tr '\r' '\n' < "$P/logs/$1.log" 2>/dev/null | grep -oP 'clean_test_ndcg@20 = \K[0-9.]+' | tail -1; }
LGN=$(ndcg lastfm_kd_lgn)
BSPM=$(ndcg lastfm_kd_bspm)
TEACHER=lgn
if [ -n "$BSPM" ] && [ -n "$LGN" ] && python -c "import sys; sys.exit(0 if float('$BSPM') >= float('$LGN') else 1)"; then
  TEACHER=bspm
fi
echo "$(date '+%F %T') LastFM clean NDCG@20: LightGCN teacher ${LGN:-missing}, BSPM teacher ${BSPM:-missing} -> teacher = $TEACHER"
for d in Clothing Beauty; do
  test -f "$P/src/teacher/$TEACHER-$d.pt" || { echo "$(date '+%F %T') missing teacher file for $d; stopping"; exit 1; }
done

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

for d in Clothing Beauty; do
  run_step "$d KD ($TEACHER teacher)" "${d,,}_kd_$TEACHER" --dataset "$d" \
    --kd_teacher "../src/teacher/$TEACHER-$d.pt" --kd_weight 1.0 --run_name "_kd_$TEACHER"
done
for d in Clothing Beauty; do
  run_step "$d control (no distillation)" "${d,,}_maskknown" --dataset "$d" --run_name _maskknown
done
echo "$(date '+%F %T') phase 2 done"
