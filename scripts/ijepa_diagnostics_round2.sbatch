#!/usr/bin/env bash
# Round 2 of the I-JEPA spurious-background diagnostics on Waterbirds: probes when the encoder sees only
# the bird or only the background, error per group and bird size, and label-free foreground scores from
# I-JEPA's own tokens and prediction loss, scored against the CUB-200-2011 bird masks (downloaded once to
# ${DATA_FOLDER}/cub_segmentations by round 1, else --cub_root).
#
#   sbatch scripts/ijepa_diagnostics_round2.sbatch --final_test                    # IN-1k
#   MODEL=ijepa_vith14_in22k sbatch scripts/ijepa_diagnostics_round2.sbatch --final_test
#   sbatch scripts/ijepa_diagnostics_round2.sbatch --final_test --continued <continued.pt>   # after R1
#
# Further options after the script name go to cospro.cli.ijepa_diagnostics_round2.

#SBATCH --job-name=cospro-ijepa-diag2
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/SLURM/ijepa-diagnostics-round2-%j.out
#SBATCH --error=outputs/SLURM/ijepa-diagnostics-round2-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

MODEL="${MODEL:-ijepa_vith14_in1k}"
SEED="${SEED:-0}"
STUDY="ijepa_diagnostics"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
RUN_DIR="outputs/seeds/${STUDY}/seed_$(printf '%02d' "${SEED}")/${MODEL}_waterbirds/${ATTEMPT_ID}"

announce_results "${RUN_DIR}/round2.json" \
  "${RUN_DIR}/examples.json" \
  "with --continued: the same files under outputs/seeds/${STUDY}/seed_$(printf '%02d' "${SEED}")/<continued arm>_waterbirds/${ATTEMPT_ID}/" \
  "I-JEPA checkpoint: ${SPUR_SPLICE_SCRATCH_ROOT}/pretrained/ijepa/" \
  "CUB bird masks: ${DATA_FOLDER}/cub_segmentations/segmentations/"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_diagnostics_round2 \
  --model "${MODEL}" \
  --data_folder "${DATA_FOLDER}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  "$@"
