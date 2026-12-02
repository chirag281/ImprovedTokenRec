#!/usr/bin/env bash
# Runs 4 and 5 (approved by Chirag, 14 Nov 2026): our method trained at history 100, the paper's setting (Table I's
# interaction counts are histories capped at 100), with and without BSPM distillation, on LastFM and ML1M.
# Each job copies an existing seed-2024 run and changes only the run name, --item_limit (50 -> 100) and
# --gpu_mem_gib (6 -> 10; the history-100 dry runs peaked at 8.7 GiB). Nothing is chosen from test results.
set -e
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jobs"
COMMON="--fast --valid_mode holdout --valid_every 10 --save_last --eval_clean --epochs 100 --batch 128 --grad_ckpt --gpu_mem_gib 6"
OURS="--cf_model lgnprop --loss softmax --tau 0.1 --mask_known"
kd() { echo "--kd_teacher ../src/teacher/bspm-$1.pt --kd_weight 1.0"; }  # dataset

# self-check: the template must reproduce the existing jobs exactly
check() { grep -qxF "$1" "$2" || { echo "self-check FAILED for $2"; exit 1; }; }
check "ml1m_kd_bspm --dataset ML1M --n_token 256 $OURS $(kd ML1M) $COMMON --run_name _kd_bspm" "$D/ml1m_kd.txt"
check "ml1m_maskknown --dataset ML1M --n_token 256 $OURS $COMMON --run_name _maskknown" "$D/ml1m_ctrl.txt"
check "lastfm_kd_bspm_s2025 --dataset LastFM $OURS $(kd LastFM) $COMMON --seed 2025 --run_name _kd_bspm_s2025" "$D/lastfm_seeds.txt"
echo "self-check ok: the template reproduces the existing ML1M and LastFM jobs"

C100="${COMMON/--gpu_mem_gib 6/--gpu_mem_gib 10} --item_limit 100"
echo "ml1m_kd_bspm_cap100 --dataset ML1M --n_token 256 $OURS $(kd ML1M) $C100 --run_name _kd_bspm_cap100" > "$D/p5_ml1m_kd.txt"
echo "ml1m_maskknown_cap100 --dataset ML1M --n_token 256 $OURS $C100 --run_name _maskknown_cap100" > "$D/p5_ml1m_ctrl.txt"
echo "lastfm_kd_bspm_cap100 --dataset LastFM $OURS $(kd LastFM) $C100 --run_name _kd_bspm_cap100" > "$D/p5_lastfm_kd.txt"
echo "lastfm_maskknown_cap100 --dataset LastFM $OURS $C100 --run_name _maskknown_cap100" > "$D/p5_lastfm_ctrl.txt"
cat "$D"/p5_ml1m_kd.txt "$D"/p5_ml1m_ctrl.txt "$D"/p5_lastfm_kd.txt "$D"/p5_lastfm_ctrl.txt
