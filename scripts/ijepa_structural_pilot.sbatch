#!/usr/bin/env bash
# Structural I-JEPA pilot (cospro.cli.ijepa_structural_pilot): idea 2 (block-relative auxiliary loss) or
# idea 3 (direction-selective drift penalty) on the unlabelled official train split.
#
#   MODE=gate   frozen gate only (default); diagnostics, no training.
#   MODE=smoke  small-panel gate plus a bounded unsaved training run (GPU memory and pipeline check).
#   MODE=pilot  conditional: full gate; only if this idea's gate passes: 20-epoch training from the official
#               ViT-H/14 IN1K weights with A's settings, then the fixed mean-pool probe of the new checkpoint
#               on validation. A valid negative gate is recorded and ends the job.
#   MODE=full   unconditional: full gate (recorded whatever its outcome), a disposable 20-step GPU smoke
#               run, the 20-epoch run restarted from the official initialization and the probe of exactly
#               its saved checkpoint, then summary.md against A's probe job 25935725.
#
# Broken evidence aborts with a non-zero exit in every mode: invalid diagnostic, A checkpoint or settings
# mismatch, failed smoke, non-finite loss, missing checkpoint or a probe of anything but the new checkpoint.
#
#   IDEA=2 MODE=gate  sbatch --time=01:00:00 scripts/ijepa_structural_pilot.sbatch
#   IDEA=3 MODE=smoke sbatch --time=01:00:00 scripts/ijepa_structural_pilot.sbatch
#   IDEA=2 MODE=pilot sbatch --time=04:00:00 scripts/ijepa_structural_pilot.sbatch
#   IDEA=2 MODE=full  sbatch --time=04:00:00 scripts/ijepa_structural_pilot.sbatch
#   IDEA=3 MODE=pilot CONTROL=1 sbatch scripts/ijepa_structural_pilot.sbatch     # Haar-random basis control
#
# Variables: IDEA (2|3), MODE (gate|smoke|pilot), A_RUN (run.json of the plain reference A, read frozen
# by the gate and checked for matching settings; never an initialization), DATASET, SEED, CONTROL (1 trains
# the matched control), WEIGHT (auxiliary weight; default 0.1 for idea 2, 1.0 for idea 3). Further options
# after the script name go to cospro.cli.ijepa_structural_pilot.

#SBATCH --job-name=cospro-ijepa-struct
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/SLURM/ijepa-struct-%j.out
#SBATCH --error=outputs/SLURM/ijepa-struct-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p outputs/SLURM
source scripts/load_splice_cluster_env.sh
source scripts/announce_results.sh

MODEL="${MODEL:-ijepa_vith14_in1k}"
IDEA="${IDEA:?set IDEA to 2 or 3}"
MODE="${MODE:-gate}"
DATASET="${DATASET:-waterbirds}"
SEED="${SEED:-0}"
A_RUN="${A_RUN:-outputs/seeds/ijepa_cross_context/seed_00/${MODEL}_${DATASET}_plain/job25931387/run.json}"
CONTROL="${CONTROL:-0}"
ATTEMPT_ID="job${SLURM_JOB_ID:-local}"
SEED_DIR="seed_$(printf '%02d' "${SEED}")"

case "${IDEA}" in 2|3) ;; *) echo "ERROR: IDEA must be 2 or 3, got '${IDEA}'" >&2; exit 2 ;; esac
case "${MODE}" in gate|smoke|pilot|full) ;; *) echo "ERROR: MODE must be gate, smoke, pilot or full, got '${MODE}'" >&2; exit 2 ;; esac

SUFFIX=""
EXTRA=()
if [[ "${CONTROL}" == 1 ]]; then
  SUFFIX="_control"
  EXTRA+=(--control)
fi
if [[ -n "${WEIGHT:-}" ]]; then
  EXTRA+=(--weight "${WEIGHT}")
fi
if [[ "${MODE}" == pilot || "${MODE}" == full ]]; then
  EXTRA+=(--use_wandb)
fi
STUDY_SUFFIX=""
if [[ "${MODE}" == smoke ]]; then
  STUDY_SUFFIX="_smoke"
fi

announce_results "outputs/seeds/ijepa_structural_pilot${STUDY_SUFFIX}/${SEED_DIR}/${MODEL}_${DATASET}_idea${IDEA}_${MODE}${SUFFIX}/${ATTEMPT_ID}/pilot.json" \
  "summary: outputs/seeds/ijepa_structural_pilot${STUDY_SUFFIX}/${SEED_DIR}/${MODEL}_${DATASET}_idea${IDEA}_${MODE}${SUFFIX}/${ATTEMPT_ID}/summary.md" \
  "gate: outputs/seeds/ijepa_structural_gate${STUDY_SUFFIX}/${SEED_DIR}/${MODEL}_${DATASET}_idea${IDEA}_gate/${ATTEMPT_ID}/gate.json" \
  "idea 3 basis: ${SPUR_SPLICE_SCRATCH_ROOT}/features/Spur_SpLiCE/ijepa_structural_gate${STUDY_SUFFIX}/${SEED_DIR}/${MODEL}_${DATASET}_idea3_gate/${ATTEMPT_ID}/drift_basis.pt" \
  "smoke run (smoke, full): outputs/seeds/ijepa_structural_pilot_smoke/${SEED_DIR}/${MODEL}_${DATASET}_plain_*/${ATTEMPT_ID}/run.json" \
  "training (pilot, full): outputs/seeds/ijepa_structural_pilot/${SEED_DIR}/${MODEL}_${DATASET}_plain_*/${ATTEMPT_ID}/run.json" \
  "checkpoint (pilot, full): ${SPUR_SPLICE_SCRATCH_ROOT}/checkpoints/Spur_SpLiCE/ijepa_structural_pilot/${SEED_DIR}/${MODEL}_${DATASET}_plain_*/${ATTEMPT_ID}/continued.pt" \
  "probe (pilot, full): outputs/seeds/ijepa_mean_probe/${SEED_DIR}/${MODEL}_${DATASET}_plain_*/${ATTEMPT_ID}/probe.json" \
  "IDEA=${IDEA} MODE=${MODE} CONTROL=${CONTROL} A_RUN=${A_RUN} (frozen reference only)"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u -m cospro.cli.ijepa_structural_pilot \
  --idea "${IDEA}" \
  --mode "${MODE}" \
  --a_run "${A_RUN}" \
  --dataset "${DATASET}" \
  --model "${MODEL}" \
  --data_folder "${DATA_FOLDER}" \
  --seed "${SEED}" \
  --num_workers 4 \
  --attempt_id "${ATTEMPT_ID}" \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  "$@"
