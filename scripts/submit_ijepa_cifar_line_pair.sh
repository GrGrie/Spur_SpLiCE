#!/usr/bin/env bash
# Submit the matched clean/spurious I-JEPA pair on CIFAR-10 and its comparison, chained with afterok.
#
#   bash scripts/submit_ijepa_cifar_line_pair.sh                    # MODE=full, seed 0: two arms + comparison
#   MODE=smoke bash scripts/submit_ijepa_cifar_line_pair.sh         # 20-step arms + 200-image comparison
#   SPURIOUS_RUN=<verified spurious run.json> bash scripts/submit_ijepa_cifar_line_pair.sh   # clean arm only
#   CLEAN_RUN=<run.json> SPURIOUS_RUN=<run.json> bash scripts/submit_ijepa_cifar_line_pair.sh # comparison only
#
# A reused run must come from cospro.cli.ijepa_cifar_line_train with the same recipe; the comparison
# verifies that and fails otherwise. Run from the repository root. Prints the job IDs and result paths.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p outputs/SLURM

MODE="${MODE:-full}"
SEED="${SEED:-0}"
MODEL="${MODEL:-ijepa_vith14_in1k}"
case "${MODE}" in
  full)  STUDY="ijepa_cifar_line_pair"; TRAIN_TIME="04:00:00"; COMPARE_TIME="03:00:00" ;;
  smoke) STUDY="ijepa_cifar_line_pair_smoke"; TRAIN_TIME="00:45:00"; COMPARE_TIME="00:45:00" ;;
  *) echo "ERROR: MODE must be full or smoke, got '${MODE}'" >&2; exit 2 ;;
esac
SEED_DIR="seed_$(printf '%02d' "${SEED}")"
DEPENDENCIES=()

submit_arm() {
  local overlay="$1" job
  job=$(OVERLAY="${overlay}" MODE="${MODE}" SEED="${SEED}" MODEL="${MODEL}" \
        sbatch --parsable --time="${TRAIN_TIME}" --job-name="cifar-line-${overlay}-${MODE}-s${SEED}" \
        scripts/ijepa_cifar_line_train.sbatch)
  job="${job%%;*}"
  DEPENDENCIES+=("${job}")
  echo "submitted ${overlay} arm: job ${job}"
  ARM_RUN="outputs/seeds/${STUDY}/${SEED_DIR}/${MODEL}_cifar_${overlay}/job${job}/run.json"
}

for run in "${CLEAN_RUN:-}" "${SPURIOUS_RUN:-}"; do
  if [[ -n "${run}" && ! -f "${run}" ]]; then echo "ERROR: ${run} does not exist" >&2; exit 2; fi
done
if [[ -z "${CLEAN_RUN:-}" ]]; then submit_arm clean; CLEAN_RUN="${ARM_RUN}"; fi
if [[ -z "${SPURIOUS_RUN:-}" ]]; then submit_arm spurious; SPURIOUS_RUN="${ARM_RUN}"; fi

DEPEND=()
if (( ${#DEPENDENCIES[@]} )); then
  DEPEND=(--dependency="afterok:$(IFS=:; echo "${DEPENDENCIES[*]}")" --kill-on-invalid-dep=yes)
fi
compare=$(CLEAN_RUN="${CLEAN_RUN}" SPURIOUS_RUN="${SPURIOUS_RUN}" MODE="${MODE}" SEED="${SEED}" \
          sbatch --parsable ${DEPEND[@]+"${DEPEND[@]}"} --time="${COMPARE_TIME}" \
          --job-name="cifar-line-compare-${MODE}-s${SEED}" scripts/ijepa_cifar_line_compare.sbatch)
compare="${compare%%;*}"
echo "submitted comparison: job ${compare} ${DEPEND[*]:-(no dependency)}"
echo "clean run:    ${CLEAN_RUN}"
echo "spurious run: ${SPURIOUS_RUN}"
echo "report:       outputs/reports/${STUDY}/${SEED_DIR}/job${compare}/"
