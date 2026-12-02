#!/usr/bin/env bash
# Writes the phase 3 job files. Same settings as the earlier runs: 100 epochs, batch 128, final-epoch checkpoint,
# gradient checkpointing and a 6 GiB GPU memory cap, both test protocols. Nothing is tuned on test results.
set -e
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jobs"
mkdir -p "$D"
COMMON="--fast --valid_mode holdout --valid_every 10 --save_last --eval_clean --epochs 100 --batch 128 --grad_ckpt --gpu_mem_gib 6"
OURS="--cf_model lgnprop --loss softmax --tau 0.1 --mask_known"

echo "ml1m_kd_bspm --dataset ML1M --n_token 256 $OURS --kd_teacher ../src/teacher/bspm-ML1M.pt --kd_weight 1.0 $COMMON --run_name _kd_bspm" > "$D/ml1m_kd.txt"
echo "ml1m_maskknown --dataset ML1M --n_token 256 $OURS $COMMON --run_name _maskknown" > "$D/ml1m_ctrl.txt"
echo "beauty_baseline --dataset Beauty --n_token 512 $COMMON --run_name _baseline" > "$D/beauty_base.txt"
echo "clothing_baseline --dataset Clothing --n_token 512 $COMMON --run_name _baseline" > "$D/clothing_base.txt"
: > "$D/lastfm_seeds.txt"
for s in 2025 2026; do
  echo "lastfm_kd_bspm_s$s --dataset LastFM $OURS --kd_teacher ../src/teacher/bspm-LastFM.pt --kd_weight 1.0 $COMMON --seed $s --run_name _kd_bspm_s$s" >> "$D/lastfm_seeds.txt"
  echo "lastfm_maskknown_s$s --dataset LastFM $OURS $COMMON --seed $s --run_name _maskknown_s$s" >> "$D/lastfm_seeds.txt"
done
wc -l "$D"/*.txt
