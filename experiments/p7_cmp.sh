#!/usr/bin/env bash
# Phase 7 comparisons (14 Dec 2026): order-aware pilot runs and SASRec, with paired bootstrap intervals.
# Usage: bash p7_cmp.sh <gpu>. Cap 50 first (the decision rule), then cap 100.
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the repository root (the folder above experiments/)
cd "$P/experiments" || exit 1
export CUDA_VISIBLE_DEVICES=$1
PY="${PY435:-python}"  # a Python with transformers 4.35.0, which the released checkpoints need
for cap in 50 100; do
  E=""; [ $cap = 100 ] && E="ITEM_LIMIT=100"
  env $E "$PY" -u compare_runs.py LastFM _authors:lgn:slow _maskknown _kd_bspm _kd_recent:lgnprop:recent +sasrec > results/cmp_lastfm_p7_cap$cap.log 2>&1
  env $E "$PY" -u compare_runs.py Beauty _authors:lgn:slow _maskknown _kd_bspm _kd_recent:lgnprop:recent +sasrec > results/cmp_beauty_p7_cap$cap.log 2>&1
  env $E "$PY" -u compare_runs.py Clothing _authors:lgn:slow _kd_bspm +sasrec > results/cmp_clothing_p7_cap$cap.log 2>&1
done
echo ALLDONE >> results/cmp_clothing_p7_cap100.log
