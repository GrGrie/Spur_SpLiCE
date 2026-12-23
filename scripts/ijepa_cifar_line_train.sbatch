#!/usr/bin/env bash
# One arm of the matched clean/spurious I-JEPA pair on CIFAR-10 (cospro.cli.ijepa_cifar_line_train):
# continued self-supervised I-JEPA from the official ViT-H/14 IN-1k checkpoint on the 45k Spur-CIFAR10 train
# images, clean (OVERLAY=clean), with the Spur-CIFAR10 line (OVERLAY=spurious) or with the line in a colour
# independent of the class (OVERLAY=random). Same seed = same order,
# crops, flips and masks. Usually submitted by scripts/submit_ijepa_cifar_line_pair.sh.
#
#   OVERLAY=clean    sbatch scripts/ijepa_cifar_line_train.sbatch
#   OVERLAY=spurious sbatch scripts/ijepa_cifar_line_train.sbatch
#   OVERLAY=random   sbatch scripts/ijepa_cifar_line_train.sbatch
#   OVERLAY=clean MODE=smoke sbatch --time=00:45:00 scripts/ijepa_cifar_line_train.sbatch   # 20 steps
#
# Variables: OVERLAY (clean|spurious|random), MODE (full: 3000 steps with W&B; smoke: 20 steps into the
# ijepa_cifar_line_pair_smoke study, no W&B), SEED, NUM_TARGETS (I-JEPA target blocks, official 4), PLACEMENT
# (random|center_edge). Further options go to the Python entry point.
# The job fails rather than run on CPU.

#SBATCH --job-name=cospro-cifar-line-train
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/SLURM/ijepa-cifar-line-train-%j.out
#SBATCH --error=outputs/SLURM/ijepa-cifar-line-train-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

MODEL="${MODEL:-ijepa_vith14_in1k}"
OVERLAY="${OVERLAY:?set OVERLAY to clean, spurious or random}"
MODE="${MODE:-full}"
SEED="${SEED:-0}"
NUM_TARGETS="${NUM_TARGETS:-4}"
PLACEMENT="${PLACEMENT:-random}"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
SEED_DIR="seed_$(printf '%02d' "${SEED}")"
case "${OVERLAY}" in clean|spurious|random) ;; *) echo "ERROR: OVERLAY must be clean, spurious or random, got '${OVERLAY}'" >&2; exit 2 ;; esac

EXTRA=()
case "${MODE}" in
  full)  STUDY="${STUDY:-ijepa_cifar_line_pair}"; EXTRA+=(--use_wandb) ;;
  smoke) STUDY="${STUDY:-ijepa_cifar_line_pair_smoke}"
         EXTRA+=(--steps 20 --warmup_steps 2 --signal_check_steps 20 --log_every 5) ;;
  *) echo "ERROR: MODE must be full or smoke, got '${MODE}'" >&2; exit 2 ;;
esac
ARM="${MODEL}_cifar_${OVERLAY}"

announce_results "outputs/seeds/${STUDY}/${SEED_DIR}/${ARM}/${ATTEMPT_ID}/run.json" \
  "checkpoint: ${SPUR_SPLICE_SCRATCH_ROOT}/checkpoints/Spur_SpLiCE/${STUDY}/${SEED_DIR}/${ARM}/${ATTEMPT_ID}/continued.pt" \
  "official I-JEPA checkpoint: ${SPUR_SPLICE_SCRATCH_ROOT}/pretrained/ijepa/" \
  "MODE=${MODE} OVERLAY=${OVERLAY} SEED=${SEED} NUM_TARGETS=${NUM_TARGETS} PLACEMENT=${PLACEMENT}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${PYTHON_BIN}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'ERROR: no CUDA device visible; refusing to train on CPU')"

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_cifar_line_train \
  --overlay "${OVERLAY}" \
  --model "${MODEL}" \
  --data_folder "${DATA_FOLDER}" \
  --seed "${SEED}" \
  --num_targets "${NUM_TARGETS}" \
  --target_placement "${PLACEMENT}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  --device cuda \
  "${EXTRA[@]}" \
  "$@"
