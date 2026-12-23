#!/usr/bin/env bash
# Experiment 4 of docs/notes/IJEPA_ANALYSIS_PLAN_2026_12_14.md: repeat CIFAR line arms at another seed.
#
#   SEED=1 bash scripts/submit_ijepa_cifar_line_seed.sh
#
# Trains every arm in OVERLAYS (default: random and spurious, the pair that isolates the correlation) with
# the seed-0 recipe (batch 32, 3000 steps, lr 1e-5, the defaults of scripts/ijepa_cifar_line_train.sbatch)
# and one SEED, so the arms share their data order, crops and masks. Then evaluates them together with the
# official encoder once every arm succeeds. MODE=smoke runs the short versions into the smoke study. STUDY
# overrides the study folder (the two-line Spur-CIFAR10 reruns use ijepa_cifar_two_lines). Run from the
# repository root. Prints the job IDs and result paths.
#
#   STUDY=ijepa_cifar_two_lines SEED=0 OVERLAYS="clean random spurious" bash scripts/submit_ijepa_cifar_line_seed.sh
#
# NUM_TARGETS (official 4) and PLACEMENT (random|center_edge) set the I-JEPA target blocks of every arm. Give
# them their own STUDY:
#
#   NUM_TARGETS=6 STUDY=ijepa_cifar_two_lines_t6 SEED=0 OVERLAYS="clean random spurious" \
#     bash scripts/submit_ijepa_cifar_line_seed.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p outputs/SLURM

MODE="${MODE:-full}"
SEED="${SEED:-1}"
MODEL="${MODEL:-ijepa_vith14_in1k}"
OVERLAYS="${OVERLAYS:-random spurious}"
NUM_TARGETS="${NUM_TARGETS:-4}"
PLACEMENT="${PLACEMENT:-random}"
case "${MODE}" in
  full)  STUDY="${STUDY:-ijepa_cifar_line_pair}"; TRAIN_TIME="04:00:00"; EVAL_TIME="05:00:00" ;;
  smoke) STUDY="${STUDY:-ijepa_cifar_line_pair_smoke}"; TRAIN_TIME="00:45:00"; EVAL_TIME="00:45:00" ;;
  *) echo "ERROR: MODE must be full or smoke, got '${MODE}'" >&2; exit 2 ;;
esac
SEED_DIR="seed_$(printf '%02d' "${SEED}")"

jobs=()
runs=()
for overlay in ${OVERLAYS}; do
  case "${overlay}" in
    clean|spurious|random) ;;
    *) echo "ERROR: overlay must be clean, spurious or random, got '${overlay}'" >&2; exit 2 ;;
  esac
  job=$(OVERLAY="${overlay}" MODE="${MODE}" SEED="${SEED}" MODEL="${MODEL}" STUDY="${STUDY}" \
        NUM_TARGETS="${NUM_TARGETS}" PLACEMENT="${PLACEMENT}" \
        sbatch --parsable --time="${TRAIN_TIME}" --job-name="cifar-line-${overlay}-${MODE}-s${SEED}" \
        scripts/ijepa_cifar_line_train.sbatch)
  job="${job%%;*}"
  jobs+=("${job}")
  runs+=("outputs/seeds/${STUDY}/${SEED_DIR}/${MODEL}_cifar_${overlay}/job${job}/run.json")
  echo "submitted ${overlay} arm, seed ${SEED}: job ${job}"
done

# The run.json files exist only once the arms finish, so the launcher's file check runs inside the job.
dependency="afterok:$(IFS=:; echo "${jobs[*]}")"
eval_job=$(RUNS="${runs[*]}" MODE="${MODE}" SEED="${SEED}" STUDY="${STUDY}" \
           sbatch --parsable --dependency="${dependency}" --kill-on-invalid-dep=yes --time="${EVAL_TIME}" \
           --job-name="cifar-line-eval-${MODE}-s${SEED}" scripts/ijepa_cifar_line_eval.sbatch)
eval_job="${eval_job%%;*}"
echo "submitted evaluation: job ${eval_job} (after ${jobs[*]})"
for run in "${runs[@]}"; do
  echo "run:     ${run}"
done
echo "report:  outputs/reports/${STUDY}/${SEED_DIR}/eval_job${eval_job}/"
