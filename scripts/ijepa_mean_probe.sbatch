#!/usr/bin/env bash
# Frozen mean-pool probe of one I-JEPA checkpoint (cospro.cli.ijepa_mean_probe): one logistic head on the
# class labels of the full official train split; group IDs only score the fixed predictions. Validation
# unless --final_test is passed, which belongs to a single run after the recipe is locked.
#
#   RUN_JSON=outputs/seeds/ijepa_cross_context/seed_00/<arm>/<job>/run.json sbatch scripts/ijepa_mean_probe.sbatch
#   DATASET=waterbirds sbatch scripts/ijepa_mean_probe.sbatch                    # official checkpoint
#   bash scripts/submit_ijepa_mean_probe.sh                                      # every trained arm

#SBATCH --job-name=cospro-ijepa-meanprobe
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/SLURM/ijepa-meanprobe-%j.out
#SBATCH --error=outputs/SLURM/ijepa-meanprobe-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
STUDY="${STUDY:-ijepa_mean_probe}"
EXTRA=()
if [[ -n "${RUN_JSON:-}" ]]; then
  EXTRA+=(--run_json "${RUN_JSON}")
fi
if [[ -n "${DATASET:-}" ]]; then
  EXTRA+=(--dataset "${DATASET}")
fi

announce_results "outputs/seeds/${STUDY}/seed_*/*/${ATTEMPT_ID}/probe.json" \
  "source run: ${RUN_JSON:-official checkpoint}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_mean_probe \
  --data_folder "${DATA_FOLDER}" \
  --num_workers 4 \
  --study "${STUDY}" \
  --attempt_id "${ATTEMPT_ID}" \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  "$@"
