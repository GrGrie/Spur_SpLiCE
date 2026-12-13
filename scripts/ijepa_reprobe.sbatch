#!/usr/bin/env bash
# Re-probe one I-JEPA checkpoint on Waterbirds under the corrected probe protocol (cospro.cli.ijepa_reprobe):
# legacy first-in-file subsets, uniform draws with the same quotas, the full training split and a
# size-matched biased control, for the mean pool, border-contrast, centre, random and whitened readouts.
# Encodes once on the GPU, then fits every probe on the CPU. No training.
#
#   sbatch scripts/ijepa_reprobe.sbatch                                     # official checkpoint, validation
#   RUN_JSON=outputs/seeds/<study>/seed_00/<arm>/<job>/run.json sbatch scripts/ijepa_reprobe.sbatch
#   bash scripts/submit_ijepa_reprobe.sh                                    # official + the saved checkpoints
#
# Further options after the script name go to cospro.cli.ijepa_reprobe (e.g. --draws 10, --final_test).

#SBATCH --job-name=cospro-ijepa-reprobe
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/SLURM/ijepa-reprobe-%j.out
#SBATCH --error=outputs/SLURM/ijepa-reprobe-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

MODEL="${MODEL:-ijepa_vith14_in1k}"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
RUN_ARGS=()
if [[ -n "${RUN_JSON:-}" ]]; then
  RUN_ARGS=(--run_json "${RUN_JSON}")
fi

announce_results "outputs/seeds/ijepa_reprobe/seed_*/*/${ATTEMPT_ID}/reprobe.json" \
  "source run: ${RUN_JSON:-official ${MODEL} checkpoint}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_reprobe \
  --model "${MODEL}" \
  --data_folder "${DATA_FOLDER}" \
  --num_workers 4 \
  --attempt_id "${ATTEMPT_ID}" \
  ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} \
  "$@"
