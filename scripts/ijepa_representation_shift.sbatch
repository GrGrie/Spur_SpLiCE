#!/usr/bin/env bash
# Clean CIFAR-10 versus Spur-CIFAR10 in I-JEPA feature space: every test image encoded clean and with each of
# the ten line colours, for the frozen encoder and then for the encoder fine-tuned on the biased data
# (FINETUNED, default: the Spur-CIFAR10 fine-tuning run job25743568). About 120k encoder passes per encoder.
#
#   sbatch scripts/ijepa_representation_shift.sbatch
#   FINETUNED=none sbatch scripts/ijepa_representation_shift.sbatch          # frozen encoder only
#   FINETUNED=<path>/finetuned.pt sbatch scripts/ijepa_representation_shift.sbatch
#
# Further options after the script name go to cospro.cli.ijepa_representation_shift for both encoders.

#SBATCH --job-name=cospro-ijepa-shift
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/SLURM/ijepa-representation-shift-%j.out
#SBATCH --error=outputs/SLURM/ijepa-representation-shift-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

MODEL="${MODEL:-ijepa_vith14_in1k}"
SEED="${SEED:-0}"
STUDY="ijepa_representation_shift"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
SEED_DIR="seed_$(printf '%02d' "${SEED}")"
FINETUNED="${FINETUNED:-${SPUR_SPLICE_SCRATCH_ROOT}/checkpoints/Spur_SpLiCE/ijepa_finetune_spur_cifar10/${SEED_DIR}/${MODEL}/job25743568/finetuned.pt}"

announce_results "outputs/seeds/${STUDY}/${SEED_DIR}/${MODEL}/${ATTEMPT_ID}/shift.json" \
  "fine-tuned encoder: outputs/seeds/${STUDY}/${SEED_DIR}/${MODEL}_finetuned/${ATTEMPT_ID}/shift.json" \
  "I-JEPA checkpoint: ${SPUR_SPLICE_SCRATCH_ROOT}/pretrained/ijepa/"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

run_shift() {
  "${PYTHON_BIN}" -u -m cospro.cli.ijepa_representation_shift \
    --model "${MODEL}" \
    --data_folder "${DATA_FOLDER}" \
    --seed "${SEED}" \
    --num_workers 4 \
    --study "${STUDY}" \
    --attempt_id "${ATTEMPT_ID}" \
    "$@"
}

run_shift "$@"
if [[ "${FINETUNED}" != "none" ]]; then
  run_shift --finetuned "${FINETUNED}" "$@"
fi
