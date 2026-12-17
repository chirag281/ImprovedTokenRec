#!/usr/bin/env bash
# Phase 7 (approved by Chirag, 13 Dec 2026): order-aware pilot, seed 2024, history 50.
#   --recent --no_shuffle: train on every position with its most recent 50 items in their real order; the holdout
#   and clean tests prompt with the most recent 50 items. Epochs give the same number of training samples as the
#   old runs (100 x old samples / new samples, at most 100): ML1M 26, LastFM 49, Beauty 97.
#   ml1m_maskknown_recent (no distillation) shows whether distillation helps once the student sees the order.
# The two old-design ML1M seed runs still waiting in p6_ml1m_s2025/s2026 are moved behind the pilot runs.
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
echo "self-check ok: the templates reproduce the existing jobs"

rec() { echo "${COMMON/--epochs 100/--epochs $1} --resume --recent --no_shuffle"; }  # epochs
OLD25=$(grep "^ml1m_maskknown_s2025 " "$D/p6_ml1m_s2025.txt")
OLD26=$(grep "^ml1m_maskknown_s2026 " "$D/p6_ml1m_s2026.txt")
{ echo "ml1m_kd_recent --dataset ML1M $(nt ML1M)$OURS $(kd ML1M) $(rec 26) --run_name _kd_recent"
  echo "$OLD25"; } > "$D/p7_a.txt"
{ echo "beauty_kd_recent --dataset Beauty $(nt Beauty)$OURS $(kd Beauty) $(rec 97) --run_name _kd_recent"
  echo "lastfm_kd_recent --dataset LastFM $(nt LastFM)$OURS $(kd LastFM) $(rec 49) --run_name _kd_recent"
  echo "$OLD26"; } > "$D/p7_b.txt"
echo "ml1m_maskknown_recent --dataset ML1M $(nt ML1M)$OURS $(rec 26) --run_name _maskknown_recent" > "$D/p7_c.txt"
cat "$D"/p7_a.txt "$D"/p7_b.txt "$D"/p7_c.txt
