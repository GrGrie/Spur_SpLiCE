#!/usr/bin/env bash
# Submit the I-JEPA regularizer comparison on Waterbirds (IN-1k, 20 epochs). One job per arm, each
# scripts/ijepa_regularizers.sbatch, so each .out file announces its own run.json.
#
# Jobs evaluate on validation and write to the study ijepa_regularizers_v2 (paired RNG streams, fixed
# stats sample, corrected probe protocols). FINAL_TEST=1 evaluates on test: use it once, for a comparison
# whose arms, readout and checkpoint rule were fixed on validation. The first sweep (study
# ijepa_regularizers) evaluated on test; treat those numbers as pilot evidence.
#
#   bash scripts/submit_ijepa_regularizers.sh                    # the 7 main arms, seed 0
#   ARMS="control r1rev all" SEEDS="1 2" bash scripts/submit_ijepa_regularizers.sh
#   ARMS="r2ctr r3ctr spread" bash scripts/submit_ijepa_regularizers.sh     # ablations
#   ARMS="control spread r2 r3" SEEDS="1 2" bash scripts/submit_ijepa_regularizers.sh   # round 2: seeds
#   ARMS="r3full" SEEDS="0 1 2" bash scripts/submit_ijepa_regularizers.sh             # round 2: full R3
#
# Arms (all label-free; each targets one flaw of the diagnostics report):
#   control     I-JEPA loss alone, the baseline every term must beat
#   r1rev       R1 reversed (full-image tokens outside R match the tokens without R) + spread term, weight 1
#   r1rev03     the same at weight 0.3
#   r2          R2: target patches weighted by exp(border contrast), so the object counts more
#   r3          R3: background of half the images replaced by another image's
#   r1rev_r3    R1 reversed + spread + R3
#   all         R1 reversed + spread + R2 + R3
#   r2ctr r3ctr R2 / R3 with the centre prior instead of border contrast (does I-JEPA's own score matter?)
#   spread      the spread term alone (does protecting the spread help by itself?)
#   r3full      R3 at full strength: every image, every patch outside its own object region replaced
# Arguments after the script name go to every job.

set -euo pipefail
ARMS="${ARMS:-control r1rev r1rev03 r2 r3 r1rev_r3 all}"
SEEDS="${SEEDS:-0}"
MODEL="${MODEL:-ijepa_vith14_in1k}"
STUDY="${STUDY:-ijepa_regularizers_v2}"
SPLIT_FLAG=()
if [[ "${FINAL_TEST:-0}" == 1 ]]; then
  SPLIT_FLAG=(--final_test)
fi

arm_options() {
  local r1rev=(--inv_direction reverse --inv_weight 1 --spread_weight 1)
  case "$1" in
    control)  echo "--inv_weight 0 --inv_mode drop" ;;
    r1rev)    echo "${r1rev[*]}" ;;
    r1rev03)  echo "--inv_direction reverse --inv_weight 0.3 --spread_weight 1" ;;
    r2)       echo "--inv_weight 0 --r2_score border_contrast" ;;
    r3)       echo "--inv_weight 0 --r3_prob 0.5" ;;
    r1rev_r3) echo "${r1rev[*]} --r3_prob 0.5" ;;
    all)      echo "${r1rev[*]} --r2_score border_contrast --r3_prob 0.5" ;;
    r2ctr)    echo "--inv_weight 0 --r2_score centre" ;;
    r3ctr)    echo "--inv_weight 0 --r3_prob 0.5 --r3_score centre" ;;
    spread)   echo "--inv_weight 0 --spread_weight 1" ;;
    r3full)   echo "--inv_weight 0 --r3_prob 1 --r3_replace all" ;;
    *) echo "Unknown arm: $1" >&2; return 1 ;;
  esac
}

for seed in ${SEEDS}; do
  for arm in ${ARMS}; do
    options="$(arm_options "${arm}")"
    # shellcheck disable=SC2086 # the presets are space-separated options
    MODEL="${MODEL}" SEED="${seed}" STUDY="${STUDY}" sbatch --job-name="ijepa-reg-${arm}-s${seed}" \
      scripts/ijepa_regularizers.sbatch ${SPLIT_FLAG[@]+"${SPLIT_FLAG[@]}"} ${options} "$@"
  done
done
