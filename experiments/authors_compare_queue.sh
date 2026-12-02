#!/bin/bash
# Paired comparisons (cap 100, the paper's history cap) of the authors' released checkpoints against our runs.
# Runs under env435 (transformers 4.35) because the released checkpoints need T5Tokenizer(legacy=False) there.
# usage: authors_compare_queue.sh <gpu>
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the repository root (the folder above experiments/)
[ -f "$P/activate.sh" ] && source "$P/activate.sh"  # optional: put your own environment setup in activate.sh
PY435="${PY435:-python}"  # a Python with transformers 4.35.0, which the released checkpoints need
cd "$P/experiments" || exit 1
GPU=$1
R="$P/experiments/results"
wait_exact() { while tmux has-session -t "=$1" 2>/dev/null; do sleep 30; done; }  # '=' = exact name match
run() {  # run <log> <dataset> <runs...>
  local log=$1; shift
  echo "$(date '+%F %T') start compare $*"
  CUDA_VISIBLE_DEVICES=$GPU ITEM_LIMIT=100 "$PY435" -u compare_runs.py "$@" > "$R/$log" 2>&1
  echo "$(date '+%F %T') done compare $1 exit $?"
}
wait_exact tr_auth1
run cmp_lastfm_authors_cap100.log LastFM _authors:lgn:slow _baseline:lgn _kd_bspm _kd_bspm_s2025 _kd_bspm_s2026
run cmp_ml1m_authors_cap100.log ML1M _authors:lgn:slow _maskknown
run cmp_beauty_authors_cap100.log Beauty _authors:lgn:slow _baseline:lgn _maskknown _kd_bspm
wait_exact tr_authC
run cmp_clothing_authors_cap100.log Clothing _authors:lgn:slow _baseline:lgn _maskknown _kd_bspm
