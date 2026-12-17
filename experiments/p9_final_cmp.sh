#!/usr/bin/env bash
# Phase 9 final comparisons (17 Dec 2026): 3 seeds of the order-aware method, with and without distillation, against
# the authors' released model, LightGCN, BSPM and SASRec, with paired bootstrap intervals.
# usage: bash p9_final_cmp.sh <cap: 100 or 50> <gpu>   (100 = the paper's setting, for the main table)
# Needs the authors' checkpoints (README, "Comparing runs") and results/sasrec_<Dataset>.pt from sasrec.py.
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the repository root (the folder above experiments/)
CAP=$1
export CUDA_VISIBLE_DEVICES=$2
[ -f "$P/activate.sh" ] && source "$P/activate.sh"  # optional: put your own environment setup in activate.sh
cd "$P/experiments" || exit 1
PY="${PY435:-python}"  # a Python with transformers 4.35.0, which the released checkpoints need
[ "$CAP" = 100 ] && export ITEM_LIMIT=100
R="_kd_recent:lgnprop:recent _kd_recent_s2025:lgnprop:recent _kd_recent_s2026:lgnprop:recent"
R="$R _maskknown_recent:lgnprop:recent _maskknown_recent_s2025:lgnprop:recent _maskknown_recent_s2026:lgnprop:recent"
echo "$(date "+%F %T") cap$CAP on GPU $CUDA_VISIBLE_DEVICES"
for d in LastFM Beauty Clothing; do
  "$PY" -u compare_runs.py $d _authors:lgn:slow $R +sasrec > results/cmp_$(echo $d | tr A-Z a-z)_p9_cap$CAP.log 2>&1
  rc=$?
  echo "$(date "+%F %T") $d cap$CAP done, exit $rc"
done
echo "$(date "+%F %T") cap$CAP ALLDONE"
