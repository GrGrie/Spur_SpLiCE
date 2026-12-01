#!/usr/bin/env bash
# Where a frozen I-JEPA picks up the spurious background: probes after several blocks, bird-only and
# background-only pooling, attention between bird and background, what I-JEPA's own predictor imagines
# from the background alone and the share of its training signal that lands on the bird.
# Waterbirds uses the CUB-200-2011 bird masks, downloaded once (about 40 MB) to
# ${DATA_FOLDER}/cub_segmentations unless --cub_root points elsewhere.
#
#   sbatch scripts/ijepa_spurious_diagnostics.sbatch --final_test                    # IN-1k, Waterbirds test
#   MODEL=ijepa_vith14_in22k sbatch scripts/ijepa_spurious_diagnostics.sbatch --final_test
#   sbatch scripts/ijepa_spurious_diagnostics.sbatch --final_test --dataset metashift # no masks: depth and surprise
#
# Further options after the script name go to cospro.cli.ijepa_spurious_diagnostics.

#SBATCH --job-name=cospro-ijepa-diag
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=outputs/SLURM/ijepa-diagnostics-%j.out
#SBATCH --error=outputs/SLURM/ijepa-diagnostics-%j.err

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

announce_results "outputs/seeds/${STUDY}/seed_$(printf '%02d' "${SEED}")/${MODEL}_<dataset>/${ATTEMPT_ID}/diagnostics.json" \
  "I-JEPA checkpoint: ${SPUR_SPLICE_SCRATCH_ROOT}/pretrained/ijepa/" \
  "CUB bird masks: ${DATA_FOLDER}/cub_segmentations/segmentations/"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_spurious_diagnostics \
  --model "${MODEL}" \
  --data_folder "${DATA_FOLDER}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  "$@"
