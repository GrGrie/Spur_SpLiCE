#!/usr/bin/env bash
# One arm of the I-JEPA regularizer comparison on Waterbirds: continued pretraining from the official
# checkpoint with any mix of R1 reversed (+ spread term), R2 object-weighted targets and R3 background
# recombination (cospro.methods.object_aware). The options after the script name pick the arm; the
# usual way in is scripts/submit_ijepa_regularizers.sh, which holds the arm presets.
#
#   sbatch scripts/ijepa_regularizers.sbatch --final_test --inv_weight 0 --inv_mode drop          # control
#   sbatch scripts/ijepa_regularizers.sbatch --final_test --inv_direction reverse --spread_weight 1
#   MODEL=ijepa_vith14_in22k SEED=1 sbatch scripts/ijepa_regularizers.sbatch --final_test ...
#
# The target encoder is evaluated before training, every 5 epochs and at the end; W&B logs WGA at every
# evaluation and run.json keeps every evaluation.

#SBATCH --job-name=cospro-ijepa-reg
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/SLURM/ijepa-reg-%j.out
#SBATCH --error=outputs/SLURM/ijepa-reg-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

MODEL="${MODEL:-ijepa_vith14_in1k}"
SEED="${SEED:-0}"
STUDY="${STUDY:-ijepa_regularizers}"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
SEED_DIR="seed_$(printf '%02d' "${SEED}")"

announce_results "outputs/seeds/${STUDY}/${SEED_DIR}/${MODEL}_*/${ATTEMPT_ID}/run.json" \
  "continued parameters: ${SPUR_SPLICE_SCRATCH_ROOT}/checkpoints/Spur_SpLiCE/${STUDY}/${SEED_DIR}/${MODEL}_*/${ATTEMPT_ID}/continued.pt" \
  "W&B: the run link printed by wandb below"
echo "[INFO] Arm options: $*"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_continued_pretraining \
  --model "${MODEL}" \
  --data_folder "${DATA_FOLDER}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  --use_wandb \
  "$@"
