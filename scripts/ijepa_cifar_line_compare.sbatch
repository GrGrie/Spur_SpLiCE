#!/usr/bin/env bash
# Compare the clean-trained and spurious-trained I-JEPA encoders of a matched pair
# (cospro.cli.ijepa_cifar_line_compare): verify the pair, encode the same held-out CIFAR-10 test images clean and
# with a class-independent line colour through both encoders (and the official frozen reference), then write
# metrics, figures and summary.md. Usually submitted with afterok dependencies by
# scripts/submit_ijepa_cifar_line_pair.sh.
#
#   CLEAN_RUN=<clean run.json> SPURIOUS_RUN=<spurious run.json> sbatch scripts/ijepa_cifar_line_compare.sbatch
#   CLEAN_RUN=... SPURIOUS_RUN=... MODE=smoke sbatch --time=00:45:00 scripts/ijepa_cifar_line_compare.sbatch
#
# Variables: CLEAN_RUN, SPURIOUS_RUN (required), MODE (full: all 10,000 test images; smoke: 20 per class into
# the ijepa_cifar_line_pair_smoke study), SEED. Further options go to the Python entry point.

#SBATCH --job-name=cospro-cifar-line-compare
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/SLURM/ijepa-cifar-line-compare-%j.out
#SBATCH --error=outputs/SLURM/ijepa-cifar-line-compare-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

CLEAN_RUN="${CLEAN_RUN:?set CLEAN_RUN to the clean arm run.json}"
SPURIOUS_RUN="${SPURIOUS_RUN:?set SPURIOUS_RUN to the spurious arm run.json}"
MODE="${MODE:-full}"
SEED="${SEED:-0}"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
SEED_DIR="seed_$(printf '%02d' "${SEED}")"

EXTRA=()
case "${MODE}" in
  full)  STUDY="${STUDY:-ijepa_cifar_line_pair}" ;;
  smoke) STUDY="${STUDY:-ijepa_cifar_line_pair_smoke}"; EXTRA+=(--eval_per_class 20 --plot_points 200 --pairs 2000) ;;
  *) echo "ERROR: MODE must be full or smoke, got '${MODE}'" >&2; exit 2 ;;
esac

announce_results "outputs/reports/${STUDY}/${SEED_DIR}/${ATTEMPT_ID}/results.json" \
  "summary: outputs/reports/${STUDY}/${SEED_DIR}/${ATTEMPT_ID}/summary.md" \
  "figures: outputs/reports/${STUDY}/${SEED_DIR}/${ATTEMPT_ID}/*.png and *.pdf" \
  "features: ${SPUR_SPLICE_SCRATCH_ROOT}/features/Spur_SpLiCE/${STUDY}/${SEED_DIR}/compare/${ATTEMPT_ID}/features.pt" \
  "CLEAN_RUN=${CLEAN_RUN}" "SPURIOUS_RUN=${SPURIOUS_RUN}" "MODE=${MODE}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${PYTHON_BIN}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'ERROR: no CUDA device visible; refusing to run on CPU')"

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_cifar_line_compare \
  --clean_run "${CLEAN_RUN}" \
  --spurious_run "${SPURIOUS_RUN}" \
  --data_folder "${DATA_FOLDER}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  --device cuda \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  "$@"
