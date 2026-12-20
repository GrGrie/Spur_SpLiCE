#!/usr/bin/env bash
# Full I-JEPA pretraining from random weights (cospro.cli.ijepa_scratch_train) on the biased train split of
# Spur-CIFAR10 (ViT-S/4 at 32 px) or Waterbirds (ViT-S/16 at 224 px), with the probe protocol of AGENTS.md
# (balanced head WGA on val every PROBE_EVERY epochs, teacher spectrum at the same epochs). Usually submitted
# by scripts/submit_ijepa_scratch.sh.
#
#   DATASET=spur_cifar10 sbatch scripts/ijepa_scratch_train.sbatch
#   DATASET=waterbirds   sbatch scripts/ijepa_scratch_train.sbatch
#   DATASET=spur_cifar10 NUM_TARGETS=8 PLACEMENT=center_edge sbatch scripts/ijepa_scratch_train.sbatch
#   DATASET=spur_cifar10 MODE=smoke sbatch --time=00:30:00 scripts/ijepa_scratch_train.sbatch
#
# Variables: DATASET (spur_cifar10|waterbirds), OVERLAY (spur_cifar10: spurious = biased, default; clean or
# random = control arms), NUM_TARGETS (4), PLACEMENT (random|center_edge), ARCH (vit_small), PATCH_SIZE
# (dataset default: 4 / 16), SEED (0), FINAL_TEST (0; 1 also scores the final epoch on test), MODE
# (full: W&B, study ijepa_scratch; smoke: 2 epochs on 2,048 images, study ijepa_scratch_smoke).
# Further options go to the Python entry point. The job fails rather than run on CPU.

#SBATCH --job-name=cospro-ijepa-scratch
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/SLURM/ijepa-scratch-%j.out
#SBATCH --error=outputs/SLURM/ijepa-scratch-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

DATASET="${DATASET:?set DATASET to spur_cifar10 or waterbirds}"
OVERLAY="${OVERLAY:-spurious}"
NUM_TARGETS="${NUM_TARGETS:-4}"
PLACEMENT="${PLACEMENT:-random}"
ARCH="${ARCH:-vit_small}"
SEED="${SEED:-0}"
MODE="${MODE:-full}"
FINAL_TEST="${FINAL_TEST:-0}"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
SEED_DIR="seed_$(printf '%02d' "${SEED}")"
case "${DATASET}" in
  spur_cifar10) PATCH_SIZE="${PATCH_SIZE:-4}"; ARM="${ARCH}_p${PATCH_SIZE}_${DATASET}_${OVERLAY}_t${NUM_TARGETS}_${PLACEMENT}" ;;
  waterbirds)   PATCH_SIZE="${PATCH_SIZE:-16}"; ARM="${ARCH}_p${PATCH_SIZE}_${DATASET}_t${NUM_TARGETS}_${PLACEMENT}" ;;
  *) echo "ERROR: DATASET must be spur_cifar10 or waterbirds, got '${DATASET}'" >&2; exit 2 ;;
esac

EXTRA=()
case "${MODE}" in
  full)  STUDY="${STUDY:-ijepa_scratch}"; EXTRA+=(--use_wandb) ;;
  smoke) STUDY="${STUDY:-ijepa_scratch_smoke}"
         EXTRA+=(--epochs 2 --warmup_epochs 1 --max_train_images 2048 --probe_every 1 --log_every 10) ;;
  *) echo "ERROR: MODE must be full or smoke, got '${MODE}'" >&2; exit 2 ;;
esac
if [ "${FINAL_TEST}" = "1" ]; then EXTRA+=(--final_test); fi
if [ "${DATASET}" = "spur_cifar10" ]; then EXTRA+=(--overlay "${OVERLAY}"); fi

announce_results "outputs/seeds/${STUDY}/${SEED_DIR}/${ARM}/${ATTEMPT_ID}/run.json" \
  "checkpoint: ${SPUR_SPLICE_SCRATCH_ROOT}/checkpoints/Spur_SpLiCE/${STUDY}/${SEED_DIR}/${ARM}/${ATTEMPT_ID}/scratch_ijepa.pt" \
  "W&B keys: probe/val_wga_balanced, teacher/image_effective_rank" \
  "MODE=${MODE} DATASET=${DATASET} OVERLAY=${OVERLAY} NUM_TARGETS=${NUM_TARGETS} PLACEMENT=${PLACEMENT} SEED=${SEED} FINAL_TEST=${FINAL_TEST}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${PYTHON_BIN}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'ERROR: no CUDA device visible; refusing to train on CPU')"

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_scratch_train \
  --dataset "${DATASET}" \
  --arch "${ARCH}" \
  --patch_size "${PATCH_SIZE}" \
  --num_targets "${NUM_TARGETS}" \
  --target_placement "${PLACEMENT}" \
  --data_folder "${DATA_FOLDER}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  --device cuda \
  "${EXTRA[@]}" \
  "$@"
