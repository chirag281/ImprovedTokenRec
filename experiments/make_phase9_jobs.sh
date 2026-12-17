#!/usr/bin/env bash
# Phase 9 (approved by Chirag, 15 Dec 2026: "do it but we have only 2 days"): 3 seeds of the order-aware method,
# with and without distillation, on LastFM, Beauty and Clothing (16 runs). ML1M repeats are skipped: they take
# 1-1.5 days each and would not finish in time. Each job copies the phase 7 order-aware job lines; only the dataset,
# seed, run name and the distillation flags change. Epochs keep the old runs' number of training samples:
# LastFM 49, Beauty 97, Clothing 100 (100 x 120,941 / 121,129 rounds to 100).
set -e
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jobs"
COMMON="--fast --valid_mode holdout --valid_every 10 --save_last --eval_clean --epochs 100 --batch 128 --grad_ckpt --gpu_mem_gib 6"
OURS="--cf_model lgnprop --loss softmax --tau 0.1 --mask_known"
kd() { echo "--kd_teacher ../src/teacher/bspm-$1.pt --kd_weight 1.0"; }
nt() { case $1 in Beauty|Clothing) echo "--n_token 512 ";; ML1M) echo "--n_token 256 ";; *) echo "";; esac; }
ep() { case $1 in LastFM) echo 49;; Beauty) echo 97;; Clothing) echo 100;; ML1M) echo 26;; esac; }
rec() { echo "${COMMON/--epochs 100/--epochs $(ep $1)} --resume --recent --no_shuffle"; }
lc() { echo "$1" | tr A-Z a-z; }
job() {  # dataset, kd or ctrl, seed (2024 = the default seed, no flag)
  local d=$1 v=$2 s=$3 name flags seedflag="" suffix=""
  if [ "$s" != 2024 ]; then seedflag=" --seed $s"; suffix="_s$s"; fi
  if [ "$v" = kd ]; then name=kd_recent; flags="$OURS $(kd $d)"; else name=maskknown_recent; flags="$OURS"; fi
  echo "$(lc $d)_${name}${suffix} --dataset $d $(nt $d)$flags $(rec $d)$seedflag --run_name _${name}${suffix}"
}
check() { grep -qxF "$1" "$2" || { echo "self-check FAILED: $1"; exit 1; }; }
check "$(job Beauty kd 2024)" "$D/p7_b.txt"
check "$(job LastFM kd 2024)" "$D/p7_b.txt"
check "$(job ML1M ctrl 2024)" "$D/p7_c.txt"
echo "self-check ok: the template reproduces the phase 7 job lines"

q() { local f="$D/$1.txt"; shift; : > "$f"; while [ $# -gt 0 ]; do job $1 $2 $3 >> "$f"; shift 3; done; }
# Longest jobs first; the 4 missing seed-2024 cells lead queues 1-4.
q p9_q1 Beauty ctrl 2024 Clothing kd 2025
q p9_q2 Clothing kd 2024 Beauty kd 2025
q p9_q3 Clothing ctrl 2024 Beauty ctrl 2025
q p9_q4 LastFM ctrl 2024 Beauty kd 2026 Clothing ctrl 2025
q p9_q5 LastFM kd 2025 LastFM ctrl 2025 Beauty ctrl 2026 LastFM kd 2026
q p9_q6 Clothing kd 2026 Clothing ctrl 2026 LastFM ctrl 2026
for f in "$D"/p9_q*.txt; do echo "== $(basename $f)"; cut -d' ' -f1 "$f"; done
cat "$D"/p9_q*.txt | wc -l
