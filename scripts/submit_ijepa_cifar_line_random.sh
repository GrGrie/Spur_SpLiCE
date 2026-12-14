#!/usr/bin/env bash
# Experiments 1 and 2 of docs/notes/IJEPA_ANALYSIS_PLAN_2026_12_14.md on the existing CIFAR pair.
#
#   CLEAN_RUN=<run.json> SPURIOUS_RUN=<run.json> bash scripts/submit_ijepa_cifar_line_random.sh
#
# Submits (1) the evaluation of the existing clean/spurious pair right away, (2) the random-colour arm with
# the pair's seed and recipe and (3) the evaluation of all three arms after (2) succeeds. MODE=smoke runs the
# short versions into the smoke study. Run from the repository root. Prints the job IDs and result paths.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p outputs/SLURM

MODE="${MODE:-full}"
SEED="${SEED:-0}"
MODEL="${MODEL:-ijepa_vith14_in1k}"
CLEAN_RUN="${CLEAN_RUN:?set CLEAN_RUN to the clean arm run.json}"
SPURIOUS_RUN="${SPURIOUS_RUN:?set SPURIOUS_RUN to the spurious arm run.json}"
case "${MODE}" in
  full)  STUDY="ijepa_cifar_line_pair"; TRAIN_TIME="04:00:00"; EVAL_TIME="05:00:00" ;;
  smoke) STUDY="ijepa_cifar_line_pair_smoke"; TRAIN_TIME="00:45:00"; EVAL_TIME="00:45:00" ;;
  *) echo "ERROR: MODE must be full or smoke, got '${MODE}'" >&2; exit 2 ;;
esac
SEED_DIR="seed_$(printf '%02d' "${SEED}")"
for run in "${CLEAN_RUN}" "${SPURIOUS_RUN}"; do
  test -f "${run}" || { echo "ERROR: ${run} does not exist" >&2; exit 2; }
done

pair=$(RUNS="${CLEAN_RUN} ${SPURIOUS_RUN}" MODE="${MODE}" SEED="${SEED}" \
       sbatch --parsable --time="${EVAL_TIME}" --job-name="cifar-line-eval-pair-${MODE}-s${SEED}" \
       scripts/ijepa_cifar_line_eval.sbatch)
pair="${pair%%;*}"
echo "submitted pair evaluation (experiment 1): job ${pair}"

random=$(OVERLAY=random MODE="${MODE}" SEED="${SEED}" MODEL="${MODEL}" \
         sbatch --parsable --time="${TRAIN_TIME}" --job-name="cifar-line-random-${MODE}-s${SEED}" \
         scripts/ijepa_cifar_line_train.sbatch)
random="${random%%;*}"
RANDOM_RUN="outputs/seeds/${STUDY}/${SEED_DIR}/${MODEL}_cifar_random/job${random}/run.json"
echo "submitted random-colour arm (experiment 2): job ${random}"

# The run.json exists only once the arm finishes, so the launcher's file check runs inside the job.
triple=$(RUNS="${CLEAN_RUN} ${SPURIOUS_RUN} ${RANDOM_RUN}" MODE="${MODE}" SEED="${SEED}" \
         sbatch --parsable --dependency="afterok:${random}" --kill-on-invalid-dep=yes --time="${EVAL_TIME}" \
         --job-name="cifar-line-eval-3arms-${MODE}-s${SEED}" scripts/ijepa_cifar_line_eval.sbatch)
triple="${triple%%;*}"
echo "submitted three-arm evaluation: job ${triple} (after ${random})"
echo "pair report:   outputs/reports/${STUDY}/${SEED_DIR}/eval_job${pair}/"
echo "random run:    ${RANDOM_RUN}"
echo "3-arm report:  outputs/reports/${STUDY}/${SEED_DIR}/eval_job${triple}/"
