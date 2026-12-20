#!/usr/bin/env bash
# Full (from-scratch) I-JEPA on the biased train splits and the patching sweep (meeting points 3-5):
#
#   bash scripts/submit_ijepa_scratch.sh                 # everything below, seed 0
#   SET=baseline bash scripts/submit_ijepa_scratch.sh    # only the two baselines
#   SET=patching bash scripts/submit_ijepa_scratch.sh    # only the Spur-CIFAR10 patching sweep
#   MODE=smoke bash scripts/submit_ijepa_scratch.sh      # short versions into ijepa_scratch_smoke
#
# baseline  ViT-S/4 on biased Spur-CIFAR10 and ViT-S/16 on biased Waterbirds, official masks (4 random targets).
# patching  ViT-S/4 on biased Spur-CIFAR10 with TARGET_COUNTS targets (default 6 8 10) at random positions
#           and TARGET_COUNTS_CE (default 4 6 8 10) with one target on the centre and one on a border.
# controls  (only with SET=all CONTROLS=1 or SET=controls) clean and random-pattern Spur-CIFAR10 arms at the
#           baseline recipe: same seed = same order, crops and flips as the biased arm.
# Variables: SEED (0), MODE (full|smoke), FINAL_TEST (0|1), SET (all|baseline|patching|controls), CONTROLS.
# Run from the repository root. Prints the job IDs and result folders.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p outputs/SLURM

SET="${SET:-all}"
SEED="${SEED:-0}"
MODE="${MODE:-full}"
FINAL_TEST="${FINAL_TEST:-0}"
CONTROLS="${CONTROLS:-0}"
TARGET_COUNTS="${TARGET_COUNTS:-6 8 10}"
TARGET_COUNTS_CE="${TARGET_COUNTS_CE:-4 6 8 10}"
case "${MODE}" in
  full)  STUDY="ijepa_scratch"; CIFAR_TIME="16:00:00"; WB_TIME="24:00:00" ;;
  smoke) STUDY="ijepa_scratch_smoke"; CIFAR_TIME="00:30:00"; WB_TIME="00:45:00" ;;
  *) echo "ERROR: MODE must be full or smoke, got '${MODE}'" >&2; exit 2 ;;
esac
case "${SET}" in all|baseline|patching|controls) ;; *) echo "ERROR: SET must be all, baseline, patching or controls" >&2; exit 2 ;; esac

submit() {  # submit <time> <name> VAR=value ...
  local time="$1" name="$2"; shift 2
  local job
  job=$(env "$@" SEED="${SEED}" MODE="${MODE}" FINAL_TEST="${FINAL_TEST}" \
        sbatch --parsable --time="${time}" --job-name="${name}-s${SEED}" scripts/ijepa_scratch_train.sbatch)
  echo "submitted ${name}: job ${job%%;*} ($*)"
}

if [ "${SET}" = "all" ] || [ "${SET}" = "baseline" ]; then
  submit "${CIFAR_TIME}" scratch-cifar-t4 DATASET=spur_cifar10 OVERLAY=spurious NUM_TARGETS=4 PLACEMENT=random
  submit "${WB_TIME}" scratch-wb-t4 DATASET=waterbirds NUM_TARGETS=4 PLACEMENT=random
fi
if [ "${SET}" = "all" ] || [ "${SET}" = "patching" ]; then
  for count in ${TARGET_COUNTS}; do
    submit "${CIFAR_TIME}" "scratch-cifar-t${count}" DATASET=spur_cifar10 OVERLAY=spurious NUM_TARGETS="${count}" PLACEMENT=random
  done
  for count in ${TARGET_COUNTS_CE}; do
    submit "${CIFAR_TIME}" "scratch-cifar-t${count}-ce" DATASET=spur_cifar10 OVERLAY=spurious NUM_TARGETS="${count}" PLACEMENT=center_edge
  done
fi
if [ "${SET}" = "controls" ] || { [ "${SET}" = "all" ] && [ "${CONTROLS}" = "1" ]; }; then
  for overlay in clean random; do
    submit "${CIFAR_TIME}" "scratch-cifar-${overlay}" DATASET=spur_cifar10 OVERLAY="${overlay}" NUM_TARGETS=4 PLACEMENT=random
  done
fi
echo "results: outputs/seeds/${STUDY}/seed_$(printf '%02d' "${SEED}")/<arm>/job<id>/run.json"
