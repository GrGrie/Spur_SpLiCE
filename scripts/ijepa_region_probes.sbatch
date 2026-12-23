#!/usr/bin/env bash
# Bird-type probes across input regions (H2 of the I-JEPA report): each probe trains on one input kind (whole
# image, bird patches only, background patches only; the rest removed through the attention mask) of the
# unbalanced (train) or balanced (ds_train) training set and is scored on all three kinds of the test images,
# plus untrained linear layers as the zero-shot floor. 18 probe results and 3 zero-shot results per encoder.
# Needs the CUB bird masks (${DATA_FOLDER}/cub_segmentations, or --cub_root).
#
#   sbatch scripts/ijepa_region_probes.sbatch --final_test                       # frozen official IN-1k
#   CONTINUED=control sbatch scripts/ijepa_region_probes.sbatch --final_test     # continued pretraining, no labels
#   CONTINUED=<continued.pt> sbatch scripts/ijepa_region_probes.sbatch --final_test
#   RUN_JSON=<run.json> sbatch scripts/ijepa_region_probes.sbatch --final_test   # checkpoint named in a run.json
#
# CONTINUED=control is the continued-pretraining control of the R1 study (I-JEPA loss only, 20 epochs).
# Further options after the script name go to cospro.cli.ijepa_region_probes.

#SBATCH --job-name=cospro-ijepa-regions
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/SLURM/ijepa-region-probes-%j.out
#SBATCH --error=outputs/SLURM/ijepa-region-probes-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

MODEL="${MODEL:-ijepa_vith14_in1k}"
SEED="${SEED:-0}"
STUDY="ijepa_region_probes"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
CONTINUED="${CONTINUED:-}"
CONTROL="${SPUR_SPLICE_SCRATCH_ROOT}/checkpoints/Spur_SpLiCE/ijepa_r1/seed_00/ijepa_vith14_in1k_r1_w0/job25715307/continued.pt"
EXTRA=()
ARM="${MODEL}"
if [[ "${CONTINUED}" == "control" ]]; then
  CONTINUED="${CONTROL}"
elif [[ -z "${CONTINUED}" && -n "${RUN_JSON:-}" ]]; then
  [[ -f "${RUN_JSON}" ]] || { echo "Missing run ${RUN_JSON}" >&2; exit 1; }
  CONTINUED="$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("checkpoint") or "")' "${RUN_JSON}")"
  [[ -n "${CONTINUED}" ]] || { echo "${RUN_JSON} names no checkpoint" >&2; exit 1; }
fi
if [[ -n "${CONTINUED}" ]]; then
  [[ -f "${CONTINUED}" ]] || { echo "Missing continued checkpoint ${CONTINUED}" >&2; exit 1; }
  EXTRA=(--continued "${CONTINUED}")
  ARM="<continued arm>"
fi
RUN_DIR="outputs/seeds/${STUDY}/seed_$(printf '%02d' "${SEED}")/${ARM}_waterbirds/${ATTEMPT_ID}"

announce_results "${RUN_DIR}/region_probes.json" \
  "summary table at the end of this .out file" \
  "I-JEPA checkpoint: ${SPUR_SPLICE_SCRATCH_ROOT}/pretrained/ijepa/"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_region_probes \
  --model "${MODEL}" \
  --data_folder "${DATA_FOLDER}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  "$@"
