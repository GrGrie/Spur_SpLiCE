#!/usr/bin/env bash
# Continued I-JEPA pretraining from the official checkpoint on unlabelled Waterbirds training images, with
# the context-invariance regularizer R1 of the I-JEPA diagnostics report. WEIGHT=0 is the control
# (continued pretraining with the I-JEPA loss alone). The target encoder is evaluated with the round-2
# isolation probes before training, every 5 epochs and at the end; W&B logs WGA at every evaluation.
#
#   sbatch scripts/ijepa_r1.sbatch --final_test                       # R1 by token removal, weight 1, IN-1k
#   WEIGHT=0 sbatch scripts/ijepa_r1.sbatch --final_test              # control (logs the drop-mode loss)
#   MODE=swap sbatch scripts/ijepa_r1.sbatch --final_test             # R1 by region swap (first runs)
#   WEIGHT=3 sbatch scripts/ijepa_r1.sbatch --final_test              # stronger invariance
#   sbatch scripts/ijepa_r1.sbatch --final_test --inv_teacher self    # teacher: the context encoder itself
#   MODEL=ijepa_vith14_in22k sbatch scripts/ijepa_r1.sbatch --final_test
#   WEIGHT=0 NUM_TARGETS=6 sbatch scripts/ijepa_r1.sbatch --final_test   # control with six I-JEPA target blocks
#
# NUM_TARGETS (official 4) and PLACEMENT (random|center_edge) set the target blocks.
#
# Then the full round-2 diagnostics on the trained model (path printed at the end of the log):
#   sbatch scripts/ijepa_diagnostics_round2.sbatch --final_test --continued <continued.pt>
#
# Further options after the script name go to cospro.cli.ijepa_continued_pretraining.

#SBATCH --job-name=cospro-ijepa-r1
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/SLURM/ijepa-r1-%j.out
#SBATCH --error=outputs/SLURM/ijepa-r1-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

MODEL="${MODEL:-ijepa_vith14_in1k}"
WEIGHT="${WEIGHT:-1}"
# drop: remove the region's tokens through the attention mask (no seam); swap: paste another image's region.
MODE="${MODE:-drop}"
NUM_TARGETS="${NUM_TARGETS:-4}"
PLACEMENT="${PLACEMENT:-random}"
SEED="${SEED:-0}"
STUDY="ijepa_r1"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
SEED_DIR="seed_$(printf '%02d' "${SEED}")"

announce_results "outputs/seeds/${STUDY}/${SEED_DIR}/${MODEL}_r1_w${WEIGHT}*/${ATTEMPT_ID}/run.json" \
  "continued parameters: ${SPUR_SPLICE_SCRATCH_ROOT}/checkpoints/Spur_SpLiCE/${STUDY}/${SEED_DIR}/${MODEL}_r1_w${WEIGHT}*/${ATTEMPT_ID}/continued.pt" \
  "I-JEPA checkpoint: ${SPUR_SPLICE_SCRATCH_ROOT}/pretrained/ijepa/" \
  "W&B: the run link printed by wandb below" \
  "NUM_TARGETS=${NUM_TARGETS} PLACEMENT=${PLACEMENT} WEIGHT=${WEIGHT} SEED=${SEED}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_continued_pretraining \
  --model "${MODEL}" \
  --data_folder "${DATA_FOLDER}" \
  --inv_weight "${WEIGHT}" \
  --inv_mode "${MODE}" \
  --num_targets "${NUM_TARGETS}" \
  --target_placement "${PLACEMENT}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  --use_wandb \
  "$@"
