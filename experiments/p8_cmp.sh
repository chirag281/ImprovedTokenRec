#!/usr/bin/env bash
# Comparisons after phases 6-8, 15 Dec 2026. Beauty clean-validation check first (no test numbers), then the ML1M
# order-aware runs (phase 7) and the ML1M seeds of the earlier design (phase 6).
# Usage: bash p8_cmp.sh <gpu>
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the repository root (the folder above experiments/)
[ -f "$P/activate.sh" ] && source "$P/activate.sh"  # optional: put your own environment setup in activate.sh
cd "$P/experiments" || exit 1
PY="${PY435:-python}"  # a Python with transformers 4.35.0, which the released checkpoints need
export CUDA_VISIBLE_DEVICES=$1
echo "$(date "+%F %T") GPU $CUDA_VISIBLE_DEVICES"
# LastFM's clean-validation check ran on its own on 14 Dec, with the same arguments:
#   VALID=1 "$PY" -u compare_runs.py LastFM _kd_recent_ho:lgnho:recent:nouser _kd_recent:lgnprop:recent +sasrec > results/cmp_lastfm_p8_valid.log 2>&1
VALID=1 "$PY" -u compare_runs.py Beauty _kd_recent_ho:lgnho:recent:nouser _kd_recent:lgnprop:recent +sasrec > results/cmp_beauty_p8_valid.log 2>&1
echo "$(date "+%F %T") beauty valid done"
"$PY" -u compare_runs.py ML1M _authors:lgn:slow _maskknown _kd_bspm _kd_recent:lgnprop:recent _maskknown_recent:lgnprop:recent +sasrec > results/cmp_ml1m_p7_cap50.log 2>&1
ITEM_LIMIT=100 "$PY" -u compare_runs.py ML1M _authors:lgn:slow _maskknown _kd_bspm _kd_recent:lgnprop:recent _maskknown_recent:lgnprop:recent +sasrec > results/cmp_ml1m_p7_cap100.log 2>&1
echo "$(date "+%F %T") ml1m order-aware done"
"$PY" -u compare_runs.py ML1M _maskknown _maskknown_s2025 _maskknown_s2026 _kd_bspm _kd_bspm_s2025 _kd_bspm_s2026 > results/cmp_ml1m_3seeds_cap50.log 2>&1
ITEM_LIMIT=100 "$PY" -u compare_runs.py ML1M _authors:lgn:slow _maskknown _maskknown_s2025 _maskknown_s2026 _kd_bspm _kd_bspm_s2025 _kd_bspm_s2026 > results/cmp_ml1m_3seeds_cap100.log 2>&1
echo "$(date "+%F %T") ALLDONE"
