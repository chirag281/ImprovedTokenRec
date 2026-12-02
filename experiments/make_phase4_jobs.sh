#!/usr/bin/env bash
# Writes the phase 4 job files (runs 1-3 approved by Chirag, 11 Nov 2026). Same template as make_phase3_jobs.sh:
# each new run copies an existing run's settings and changes only the seed and run name. Run 1 also swaps in the
# LightGCN teacher, whose temperature (0.5) comes from its teacher file by the same label-free rule as BSPM's.
# The old LastFM _kd_lgn ran on code from before 7 Nov 15:04, so run 1 repeats seed 2024 too (_kd_lgnmk).
# Nothing here is chosen from test results.
set -e
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jobs"
COMMON="--fast --valid_mode holdout --valid_every 10 --save_last --eval_clean --epochs 100 --batch 128 --grad_ckpt --gpu_mem_gib 6"
OURS="--cf_model lgnprop --loss softmax --tau 0.1 --mask_known"
kd() { echo "--kd_teacher ../src/teacher/$1-$2.pt --kd_weight 1.0"; }  # teacher, dataset

# self-check: the template must reproduce an existing phase 3 job line exactly
CHECK="lastfm_kd_bspm_s2025 --dataset LastFM $OURS $(kd bspm LastFM) $COMMON --seed 2025 --run_name _kd_bspm_s2025"
grep -qxF "$CHECK" "$D/lastfm_seeds.txt" || { echo "self-check FAILED"; exit 1; }
echo "self-check ok: template reproduces lastfm_kd_bspm_s2025"

lgn() {  # seed suffix flags
  echo "lastfm_kd_lgnmk$1 --dataset LastFM $OURS $(kd lgn LastFM) $COMMON $2--run_name _kd_lgnmk$1"
}
bc() {  # dataset seed kind(kd|ctrl)
  local d=$1 s=$2 lo
  lo=$(echo "$d" | tr '[:upper:]' '[:lower:]')
  if [ "$3" = kd ]; then
    echo "${lo}_kd_bspm_s$s --dataset $d --n_token 512 $OURS $(kd bspm "$d") $COMMON --seed $s --run_name _kd_bspm_s$s"
  else
    echo "${lo}_maskknown_s$s --dataset $d --n_token 512 $OURS $COMMON --seed $s --run_name _maskknown_s$s"
  fi
}

# run 3: cap-100 measurement. Distillation args, history 100, 40 batches of 1 epoch, 12 GiB cap to see the real peak.
DRY="--fast --valid_mode holdout --valid_every 10 --eval_clean --epochs 1 --batch 128 --grad_ckpt --gpu_mem_gib 12 --item_limit 100 --max_batches 40"
{
  echo "lastfm_dry100_kd --dataset LastFM $OURS $(kd bspm LastFM) $DRY --run_name _dry100_kd"
  echo "ml1m_dry100_kd --dataset ML1M --n_token 256 $OURS $(kd bspm ML1M) $DRY --run_name _dry100_kd"
} > "$D/p4_q0.txt"

# runs 1 and 2, spread over four queues; each queue starts with a LastFM run so run 1 goes first
{ lgn "" ""; bc Beauty 2025 kd; bc Beauty 2026 ctrl; } > "$D/p4_q1.txt"
{ lgn _s2025 "--seed 2025 "; bc Clothing 2025 kd; bc Clothing 2026 ctrl; } > "$D/p4_q2.txt"
{ lgn _s2026 "--seed 2026 "; bc Beauty 2025 ctrl; bc Beauty 2026 kd; } > "$D/p4_q3.txt"
{ bc Clothing 2025 ctrl; bc Clothing 2026 kd; } > "$D/p4_q4.txt"
wc -l "$D"/p4_q*.txt
