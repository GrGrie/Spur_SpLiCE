#!/usr/bin/env bash
# Fine-tuning of the official I-JEPA ViT-H/14 with another number of target blocks on Waterbirds and two-line
# Spur-CIFAR10, each evaluated on test exactly as its four-block counterpart. Run from the repository root.
#
#   bash scripts/submit_ijepa_target_blocks.sh                                   # six blocks, both datasets, seed 0
#   DATASETS=waterbirds bash scripts/submit_ijepa_target_blocks.sh               # one dataset
#   SEED=1 TARGETS="4 6" bash scripts/submit_ijepa_target_blocks.sh              # both sides of a further seed
#
# Four-block counterparts at seed 0, already finished:
#   Waterbirds     outputs/seeds/ijepa_r1/seed_00/ijepa_vith14_in1k_r1_w0*/ (I-JEPA loss alone, 20 epochs) and
#                  outputs/seeds/ijepa_region_probes/seed_00/ijepa_vith14_in1k_r1_w0_waterbirds/
#   Spur-CIFAR10   outputs/reports/ijepa_cifar_two_lines/seed_00/ (images without lines, random and biased patterns)
#
# Variables: TARGETS (target-block counts), DATASETS (waterbirds, spur_cifar10), SEED, PLACEMENT (random|center_edge).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p outputs/SLURM

TARGETS="${TARGETS:-6}"
DATASETS="${DATASETS:-waterbirds spur_cifar10}"
SEED="${SEED:-0}"
PLACEMENT="${PLACEMENT:-random}"
MODEL="ijepa_vith14_in1k"
SEED_DIR="seed_$(printf '%02d' "${SEED}")"
case "${PLACEMENT}" in
  random) place="" ;;
  center_edge) place="_ce" ;;
  *) echo "ERROR: PLACEMENT must be random or center_edge, got '${PLACEMENT}'" >&2; exit 2 ;;
esac
for dataset in ${DATASETS}; do
  case "${dataset}" in
    waterbirds|spur_cifar10) ;;
    *) echo "ERROR: dataset must be waterbirds or spur_cifar10, got '${dataset}'" >&2; exit 2 ;;
  esac
done
for targets in ${TARGETS}; do
  [[ "${targets}" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: TARGETS must be positive integers, got '${targets}'" >&2; exit 2; }
done

for targets in ${TARGETS}; do
  tag="_t${targets}${place}"
  [[ "${targets}${place}" == "4" ]] && tag=""
  for dataset in ${DATASETS}; do
    echo "== ${dataset}, ${targets} target blocks, ${PLACEMENT} placement, seed ${SEED}"
    if [[ "${dataset}" == "waterbirds" ]]; then
      job=$(MODEL="${MODEL}" WEIGHT=0 MODE=drop SEED="${SEED}" NUM_TARGETS="${targets}" PLACEMENT="${PLACEMENT}" \
            sbatch --parsable --time=06:00:00 --job-name="waterbirds-t${targets}-s${SEED}" \
            scripts/ijepa_r1.sbatch --final_test)
      job="${job%%;*}"
      run="outputs/seeds/ijepa_r1/${SEED_DIR}/${MODEL}_r1_w0_drop${tag}/job${job}/run.json"
      probe=$(MODEL="${MODEL}" SEED="${SEED}" CONTINUED="" RUN_JSON="${run}" \
              sbatch --parsable --dependency="afterok:${job}" --kill-on-invalid-dep=yes \
              --job-name="waterbirds-probes-t${targets}-s${SEED}" scripts/ijepa_region_probes.sbatch --final_test)
      probe="${probe%%;*}"
      echo "submitted training: job ${job}"
      echo "submitted region probes: job ${probe} (after ${job})"
      echo "run:     ${run}"
      echo "report:  outputs/seeds/ijepa_region_probes/${SEED_DIR}/${MODEL}_r1_w0_drop${tag}_waterbirds/job${probe}/region_probes.json"
    else
      MODEL="${MODEL}" MODE=full SEED="${SEED}" NUM_TARGETS="${targets}" PLACEMENT="${PLACEMENT}" \
        STUDY="ijepa_cifar_two_lines${tag}" OVERLAYS="clean random spurious" \
        bash scripts/submit_ijepa_cifar_line_seed.sh
    fi
  done
done
