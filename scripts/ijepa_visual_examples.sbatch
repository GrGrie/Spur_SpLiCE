#!/usr/bin/env bash
# Picture examples for the I-JEPA spurious-background report on Waterbirds: per-patch probe maps per block
# (H1), the class map with the bird removed and attention of single patches (H2), the biased probe's votes and
# minority images by bird size (H3), I-JEPA's target blocks over the bird (H4) and the bird the predictor
# imagines from the background (H5). Needs the CUB bird masks (${DATA_FOLDER}/cub_segmentations, or --cub_root).
#
#   sbatch scripts/ijepa_visual_examples.sbatch --final_test                       # IN-1k
#   MODEL=ijepa_vith14_in22k sbatch scripts/ijepa_visual_examples.sbatch --final_test
#   sbatch scripts/ijepa_visual_examples.sbatch --final_test --continued <continued.pt>   # after R1
#
# Then on the PC: python -m tools.paper.plot_ijepa_visuals, and rebuild paper/ijepa_diagnostics/*.tex.
# Further options after the script name go to cospro.cli.ijepa_visual_examples.

#SBATCH --job-name=cospro-ijepa-visuals
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/SLURM/ijepa-visual-examples-%j.out
#SBATCH --error=outputs/SLURM/ijepa-visual-examples-%j.err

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

announce_results "${RUN_DIR}/visuals.json" \
  "with --continued: outputs/seeds/${STUDY}/seed_$(printf '%02d' "${SEED}")/<continued arm>_waterbirds/${ATTEMPT_ID}/visuals.json" \
  "figures (after python -m tools.paper.plot_ijepa_visuals on the PC): paper/ijepa_diagnostics/figures/visual_*.pdf" \
  "I-JEPA checkpoint: ${SPUR_SPLICE_SCRATCH_ROOT}/pretrained/ijepa/"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_visual_examples \
  --model "${MODEL}" \
  --data_folder "${DATA_FOLDER}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  "$@"
