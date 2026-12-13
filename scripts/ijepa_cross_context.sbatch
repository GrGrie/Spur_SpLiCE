#!/usr/bin/env bash
# One arm of the cross-context I-JEPA experiment (cospro.cli.ijepa_cross_context): continued pretraining
# from the official checkpoint on the unlabelled official train split, fixed 20 epochs, no labeled
# evaluation. ARM=plain (A, I-JEPA loss alone), edit (B, distant-context edit, same-view loss) or cross
# (C, the same edit plus the cross-context target, ALPHA=0.5). Same SEED = same data order, crops, masks
# and edits across arms.
#
#   ARM=plain SEED=0 sbatch scripts/ijepa_cross_context.sbatch
#   ARM=cross ALPHA=0.5 SEED=0 DATASET=metashift sbatch scripts/ijepa_cross_context.sbatch
#   ARM=cross SEED=0 STUDY=ijepa_cross_context_smoke sbatch --time=00:30:00 scripts/ijepa_cross_context.sbatch \
#       --max_steps 20 --epochs 1 --no-save_checkpoint                                         # preflight
#
# Further options after the script name go to cospro.cli.ijepa_cross_context. Evaluate the saved
# checkpoint afterwards with scripts/ijepa_mean_probe.sbatch.

#SBATCH --job-name=cospro-ijepa-xctx
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=outputs/SLURM/ijepa-xctx-%j.out
#SBATCH --error=outputs/SLURM/ijepa-xctx-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

MODEL="${MODEL:-ijepa_vith14_in1k}"
DATASET="${DATASET:-waterbirds}"
ARM="${ARM:?set ARM to plain, edit or cross}"
ALPHA="${ALPHA:-0.5}"
SEED="${SEED:-0}"
STUDY="${STUDY:-ijepa_cross_context}"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
SEED_DIR="seed_$(printf '%02d' "${SEED}")"

announce_results "outputs/seeds/${STUDY}/${SEED_DIR}/${MODEL}_${DATASET}_${ARM}*/${ATTEMPT_ID}/run.json" \
  "checkpoint: ${SPUR_SPLICE_SCRATCH_ROOT}/checkpoints/Spur_SpLiCE/${STUDY}/${SEED_DIR}/${MODEL}_${DATASET}_${ARM}*/${ATTEMPT_ID}/continued.pt" \
  "W&B: the run link printed by wandb below (training losses only)"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_cross_context \
  --arm "${ARM}" \
  --cross_alpha "${ALPHA}" \
  --dataset "${DATASET}" \
  --model "${MODEL}" \
  --data_folder "${DATA_FOLDER}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  --use_wandb \
  "$@"
