#!/usr/bin/env bash
# Bird versus background sensitivity of every Waterbirds I-JEPA encoder (cospro.cli.ijepa_waterbirds_sensitivity):
# the official frozen encoder and every continued-pretraining run, each reading the validation images whole,
# without the bird and without the background (attention-mask removal, CUB masks). Experiment 3 of
# docs/notes/IJEPA_ANALYSIS_PLAN_2026_12_14.md.
#
#   sbatch scripts/ijepa_waterbirds_sensitivity.sbatch                     # every seed-0 run of the studies below
#   RUNS="<run.json> <run.json>" sbatch scripts/ijepa_waterbirds_sensitivity.sbatch
#   MODE=smoke sbatch --time=00:30:00 scripts/ijepa_waterbirds_sensitivity.sbatch   # 64 images, official + 1 run
#
# Variables: RUNS (default: run.json files of seed 0 in STUDIES), STUDIES (default: ijepa_regularizers
# ijepa_regularizers_v2 ijepa_cross_context ijepa_structural_pilot), MODE (full|smoke). Runs whose
# checkpoint is gone are recorded and skipped. Further options go to the Python entry point.

#SBATCH --job-name=cospro-wb-sensitivity
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/SLURM/ijepa-wb-sensitivity-%j.out
#SBATCH --error=outputs/SLURM/ijepa-wb-sensitivity-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

MODE="${MODE:-full}"
STUDIES="${STUDIES:-ijepa_regularizers ijepa_regularizers_v2 ijepa_cross_context ijepa_structural_pilot}"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
if [[ -z "${RUNS:-}" ]]; then
  RUNS=""
  for study in ${STUDIES}; do
    while IFS= read -r run; do RUNS="${RUNS} ${run}"; done < <(find "outputs/seeds/${study}/seed_00" -name run.json | sort)
  done
fi
EXTRA=()
case "${MODE}" in
  full)  STUDY="${STUDY:-ijepa_waterbirds_sensitivity}" ;;
  smoke) STUDY="${STUDY:-ijepa_waterbirds_sensitivity_smoke}"; RUNS="$(echo ${RUNS} | cut -d' ' -f1)"
         EXTRA+=(--max_images 64 --pairs 500) ;;
  *) echo "ERROR: MODE must be full or smoke, got '${MODE}'" >&2; exit 2 ;;
esac
RUN_ARGS=()
for run in ${RUNS}; do RUN_ARGS+=(--run_json "${run}"); done

announce_results "outputs/reports/${STUDY}/seed_00/${ATTEMPT_ID}/results.json" \
  "summary: outputs/reports/${STUDY}/seed_00/${ATTEMPT_ID}/summary.md" \
  "per image: outputs/reports/${STUDY}/seed_00/${ATTEMPT_ID}/per_image.csv" \
  "runs: ${#RUN_ARGS[@]} arguments (${RUNS})" "MODE=${MODE}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${PYTHON_BIN}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'ERROR: no CUDA device visible; refusing to run on CPU')"

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_waterbirds_sensitivity \
  ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} \
  --skip_missing \
  --data_folder "${DATA_FOLDER}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  --device cuda \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  "$@"
