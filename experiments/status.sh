#!/usr/bin/env bash
# Progress of one TokenRec run.  usage: bash status.sh <log name without .log>, e.g. bash status.sh lastfm_maskknown
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the repository root (the folder above experiments/)
L="$P/logs/$1.log"
date +%T
tmux ls 2>&1
for q in "$P"/logs/queue_*.log; do
  [ -f "$q" ] && echo "queue: $(tail -1 "$q")"
done
if [ ! -f "$L" ]; then echo "no log yet: $L"; exit 0; fi
tr '\r' '\n' < "$L" | grep -E 'distillation|mean_train_loss|final-epoch|protocol|test_hit|Traceback|Error|nan' | tail -14 | cut -c1-140
