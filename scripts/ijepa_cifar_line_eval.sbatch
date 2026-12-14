#!/usr/bin/env bash
# Worst-group accuracy and feature space of matched I-JEPA arms on Spur-CIFAR10
# (cospro.cli.ijepa_cifar_line_eval): biased and group-balanced heads on the frozen encoders of every arm and
# the official encoder, plus the clean/lined panel metrics. Usually submitted by
# scripts/submit_ijepa_cifar_line_random.sh.
#
#   RUNS="<clean run.json> <spurious run.json> [<random run.json>]" sbatch scripts/ijepa_cifar_line_eval.sbatch
#   RUNS="..." MODE=smoke sbatch --time=00:45:00 scripts/ijepa_cifar_line_eval.sbatch
#
# Variables: RUNS (required, space-separated run.json paths, one per overlay), MODE (full: every image;
# smoke: 100 train and 20 test images per class into the ijepa_cifar_line_pair_smoke study), SEED,
# EVAL_SPLIT (test). Further options go to the Python entry point.

#SBATCH --job-name=cospro-cifar-line-eval
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=05:00:00
#SBATCH --output=outputs/SLURM/ijepa-cifar-line-eval-%j.out
#SBATCH --error=outputs/SLURM/ijepa-cifar-line-eval-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

RUNS="${RUNS:?set RUNS to the run.json files of the arms, separated by spaces}"
MODE="${MODE:-full}"
SEED="${SEED:-0}"
EVAL_SPLIT="${EVAL_SPLIT:-test}"
ATTEMPT_ID="eval_job${SLURM_JOB_ID:-local}"
SEED_DIR="seed_$(printf '%02d' "${SEED}")"

EXTRA=()
case "${MODE}" in
  full)  STUDY="${STUDY:-ijepa_cifar_line_pair}" ;;
  smoke) STUDY="${STUDY:-ijepa_cifar_line_pair_smoke}"
         EXTRA+=(--train_per_class 100 --eval_per_class 20 --pairs 2000) ;;
  *) echo "ERROR: MODE must be full or smoke, got '${MODE}'" >&2; exit 2 ;;
esac
RUN_ARGS=()
for run in ${RUNS}; do
  test -f "${run}" || { echo "ERROR: ${run} does not exist" >&2; exit 2; }
  RUN_ARGS+=(--run "${run}")
done

announce_results "outputs/reports/${STUDY}/${SEED_DIR}/${ATTEMPT_ID}/results.json" \
  "summary: outputs/reports/${STUDY}/${SEED_DIR}/${ATTEMPT_ID}/summary.md" \
  "predictions: outputs/reports/${STUDY}/${SEED_DIR}/${ATTEMPT_ID}/predictions.csv" \
  "panel features: ${SPUR_SPLICE_SCRATCH_ROOT}/features/Spur_SpLiCE/${STUDY}/${SEED_DIR}/eval/${ATTEMPT_ID}/features.pt" \
  "RUNS=${RUNS}" "MODE=${MODE}" "EVAL_SPLIT=${EVAL_SPLIT}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${PYTHON_BIN}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'ERROR: no CUDA device visible; refusing to run on CPU')"

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_cifar_line_eval \
  "${RUN_ARGS[@]}" \
  --data_folder "${DATA_FOLDER}" \
  --eval_split "${EVAL_SPLIT}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  --device cuda \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  "$@"
