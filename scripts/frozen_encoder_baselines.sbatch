#!/usr/bin/env bash
# Frozen-encoder baselines on Waterbirds: the I-JEPA probe protocol (bird-type logistic probe on the frozen
# last layer, fitted on the unbalanced train set and on the balanced ds_train) applied to other pretrained
# encoders. Self-supervised: I-JEPA (IN-1k, IN-22k), MAE (ViT-H/14, ViT-L/16), DINO ViT-B/16, DINOv2 ViT-L/14.
# Label-supervised anchors to published numbers: ResNet-50 (ImageNet-1k), ViT-H/14 (SWAG hashtags).
# One baselines.json per encoder.
#
#   sbatch scripts/frozen_encoder_baselines.sbatch --final_test                          # every encoder
#   sbatch scripts/frozen_encoder_baselines.sbatch --final_test --encoders mae_vith14_in1k
#
# Further options after the script name go to cospro.cli.frozen_encoder_baselines.

#SBATCH --job-name=cospro-frozen-baselines
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/SLURM/frozen-encoder-baselines-%j.out
#SBATCH --error=outputs/SLURM/frozen-encoder-baselines-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

SEED="${SEED:-0}"
STUDY="frozen_encoder_baselines"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
# Pretrained weights (several GB for the ViT-H models) go to scratch, not the /home quota.
export HF_HOME="${SPUR_SPLICE_SCRATCH_ROOT}/pretrained/huggingface"
export TORCH_HOME="${SPUR_SPLICE_SCRATCH_ROOT}/pretrained/torch"
mkdir -p "${HF_HOME}" "${TORCH_HOME}"

announce_results "outputs/seeds/${STUDY}/seed_$(printf '%02d' "${SEED}")/<encoder>_waterbirds/${ATTEMPT_ID}/baselines.json" \
  "summary table at the end of this .out file" \
  "pretrained weights: ${HF_HOME}, ${TORCH_HOME}, ${SPUR_SPLICE_SCRATCH_ROOT}/pretrained/ijepa/"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u -m cospro.cli.frozen_encoder_baselines \
  --data_folder "${DATA_FOLDER}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  "$@"
