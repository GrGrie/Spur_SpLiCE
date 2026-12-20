#!/usr/bin/env bash
# Effective rank, RankMe, alpha-ReQ and other spectrum measures of I-JEPA teachers on Spur-CIFAR10
# (cospro.cli.ijepa_teacher_rank): the official ViT-H/14, continued CIFAR arms and from-scratch runs.
#
#   RUNS="<continued run.json> ..." SCRATCH_RUNS="<scratch run.json> ..." sbatch scripts/ijepa_teacher_rank.sbatch
#   sbatch scripts/ijepa_teacher_rank.sbatch      # official encoder only
#
# Variables: RUNS and SCRATCH_RUNS (space-separated run.json paths, either may be empty), SPLIT (val).
# Further options go to the Python entry point.

#SBATCH --job-name=cospro-teacher-rank
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/SLURM/ijepa-teacher-rank-%j.out
#SBATCH --error=outputs/SLURM/ijepa-teacher-rank-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

RUNS="${RUNS:-}"
SCRATCH_RUNS="${SCRATCH_RUNS:-}"
SPLIT="${SPLIT:-val}"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
RUN_ARGS=()
for run in ${RUNS}; do
  test -f "${run}" || { echo "ERROR: ${run} does not exist" >&2; exit 2; }
  RUN_ARGS+=(--run "${run}")
done
for run in ${SCRATCH_RUNS}; do
  test -f "${run}" || { echo "ERROR: ${run} does not exist" >&2; exit 2; }
  RUN_ARGS+=(--scratch_run "${run}")
done

announce_results "outputs/reports/ijepa_teacher_rank/${ATTEMPT_ID}/results.json" \
  "summary: outputs/reports/ijepa_teacher_rank/${ATTEMPT_ID}/summary.md" \
  "RUNS=${RUNS}" "SCRATCH_RUNS=${SCRATCH_RUNS}" "SPLIT=${SPLIT}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${PYTHON_BIN}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'ERROR: no CUDA device visible; refusing to run on CPU')"

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_teacher_rank \
  ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} \
  --data_folder "${DATA_FOLDER}" \
  --split "${SPLIT}" \
  --num_workers 4 \
  --attempt_id "${ATTEMPT_ID}" \
  --device cuda \
  "$@"
