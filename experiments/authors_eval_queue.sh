#!/bin/bash
# Evaluate the authors' released backbones (checkpoints/backbone/<D>_authors) with the
# released test path: T5Tokenizer(legacy=False) under transformers 4.35.0 (the version in
# the checkpoints' config.json), fp32, max_length padding, shipped lgn vectors and codebooks.
# usage: authors_eval_queue.sh <gpu> <dataset> [<dataset> ...]
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the repository root (the folder above experiments/)
mkdir -p "$P/logs"
[ -f "$P/activate.sh" ] && source "$P/activate.sh"  # optional: put your own environment setup in activate.sh
PY435="${PY435:-python}"  # a Python with transformers 4.35.0, which the released checkpoints need
cd "$P/code" || exit 1
GPU=$1; shift
for D in "$@"; do
  for CAP in 100 50; do
    LOG="$P/logs/authors_eval_${D}_cap${CAP}.log"
    while true; do  # shared GPU: start only with >= 4 GB free
      FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
      [ "$FREE" -ge 4000 ] && break
      sleep 120
    done
    echo "$(date '+%F %T') start $D cap$CAP on GPU $GPU (free ${FREE} MiB)"
    CUDA_VISIBLE_DEVICES=$GPU "$PY435" -u main.py --dataset "$D" --no_train \
      --item_limit "$CAP" --eval_clean --slow_tokenizer --batch 32 --gpu_mem_gib 3 \
      --run_name _authors --cuda 0 > "$LOG" 2>&1
    echo "$(date '+%F %T') done $D cap$CAP exit $?"
  done
done
