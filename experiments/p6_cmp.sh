#!/usr/bin/env bash
# Phase 6 comparisons (13 Dec 2026): the per-user teacher trust pilots (_kd_trust) and the LightGCN-vectors-only runs,
# against the authors' released model and the earlier design, at history 100 and 50, with paired bootstrap intervals.
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the repository root (the folder above experiments/)
cd "$P/experiments" || exit 1
export CUDA_VISIBLE_DEVICES=0
PY="${PY435:-python}"  # a Python with transformers 4.35.0, which the released checkpoints need
for cap in 100 50; do
  E=""; [ $cap = 100 ] && E="ITEM_LIMIT=100"
  env $E "$PY" -u compare_runs.py Beauty _authors:lgn:slow _baseline:lgn _vectors_only _maskknown _kd_bspm _kd_trust > results/cmp_beauty_p6_cap$cap.log 2>&1
  env $E "$PY" -u compare_runs.py LastFM _authors:lgn:slow _maskknown _kd_bspm _kd_trust > results/cmp_lastfm_p6_cap$cap.log 2>&1
  env $E "$PY" -u compare_runs.py Clothing _authors:lgn:slow _baseline:lgn _vectors_only _maskknown _kd_bspm > results/cmp_clothing_p6_cap$cap.log 2>&1
done
echo ALLDONE >> results/cmp_clothing_p6_cap50.log
