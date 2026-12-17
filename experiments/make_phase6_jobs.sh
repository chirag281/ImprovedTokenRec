#!/usr/bin/env bash
# Phase 6 (approved by Chirag, 12 Dec 2026), all at history 50 with --resume (save every epoch, continue on restart):
#   trust pilots, seed 2024: distillation with per-user teacher trust (--kd_trust) on ML1M, Beauty, LastFM
#   step-by-step ablation:   LightGCN-vectors-only runs on Beauty and Clothing (as lastfm_vectors_only)
#   ML1M seeds 2025, 2026:   with and without distillation
# Each job copies an existing job line; only the dataset, seed, run name and the new flags change.
set -e
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jobs"
COMMON="--fast --valid_mode holdout --valid_every 10 --save_last --eval_clean --epochs 100 --batch 128 --grad_ckpt --gpu_mem_gib 6"
OURS="--cf_model lgnprop --loss softmax --tau 0.1 --mask_known"
kd() { echo "--kd_teacher ../src/teacher/bspm-$1.pt --kd_weight 1.0"; }
nt() { case $1 in Beauty|Clothing) echo "--n_token 512 ";; ML1M) echo "--n_token 256 ";; *) echo "";; esac; }

check() { grep -qxF "$1" "$2" || { echo "self-check FAILED for $2"; exit 1; }; }
check "ml1m_kd_bspm --dataset ML1M $(nt ML1M)$OURS $(kd ML1M) $COMMON --run_name _kd_bspm" "$D/ml1m_kd.txt"
check "ml1m_maskknown --dataset ML1M $(nt ML1M)$OURS $COMMON --run_name _maskknown" "$D/ml1m_ctrl.txt"
for d in Beauty LastFM; do l=$(echo $d | tr A-Z a-z)
  cat "$D"/*.txt | grep -qxF "${l}_kd_bspm_s2025 --dataset $d $(nt $d)$OURS $(kd $d) $COMMON --seed 2025 --run_name _kd_bspm_s2025" ||
    { echo "self-check FAILED for ${l}_kd_bspm_s2025"; exit 1; }
done
check "lastfm_vectors_only --dataset LastFM $(nt LastFM)--cf_model lgnprop $COMMON --run_name _vectors_only" "$D/lastfm_ablate.txt"
echo "self-check ok: the templates reproduce the existing jobs"

R="$COMMON --resume"
trust() { echo "${2}_kd_trust --dataset $1 $(nt $1)$OURS $(kd $1) --kd_trust ../src/teacher/trust-bspm-$1.pt $R --run_name _kd_trust"; }
trust ML1M ml1m > "$D/p6_trust_ml1m.txt"
{ trust Beauty beauty; trust LastFM lastfm; } > "$D/p6_trust_beauty_lastfm.txt"
{ for d in Beauty Clothing; do l=$(echo $d | tr A-Z a-z)
    echo "${l}_vectors_only --dataset $d $(nt $d)--cf_model lgnprop $R --run_name _vectors_only"; done; } > "$D/p6_ablate.txt"
for s in 2025 2026; do
  { echo "ml1m_kd_bspm_s$s --dataset ML1M $(nt ML1M)$OURS $(kd ML1M) $R --seed $s --run_name _kd_bspm_s$s"
    echo "ml1m_maskknown_s$s --dataset ML1M $(nt ML1M)$OURS $R --seed $s --run_name _maskknown_s$s"; } > "$D/p6_ml1m_s$s.txt"
done
cat "$D"/p6_*.txt
