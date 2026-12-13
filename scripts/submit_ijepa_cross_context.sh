#!/usr/bin/env bash
# Submit the matched cross-context arms: A plain, B edit, C cross (alpha 0.5), one job per arm and seed.
# Every job is scripts/ijepa_cross_context.sbatch; no job evaluates with labels.
#
#   bash scripts/submit_ijepa_cross_context.sh                       # one-seed pilot: A, B, C on seed 0
#   SEEDS="0 1 2" bash scripts/submit_ijepa_cross_context.sh         # three-seed matched comparison
#   DATASET=metashift SEEDS="0 1 2" bash scripts/submit_ijepa_cross_context.sh
#
# C vs B isolates the cross-context loss (same images, edits and student input); B vs A isolates the edit.
# Arguments after the script name go to every job.

set -euo pipefail
ARMS="${ARMS:-plain edit cross}"
SEEDS="${SEEDS:-0}"
DATASET="${DATASET:-waterbirds}"
ALPHA="${ALPHA:-0.5}"
STUDY="${STUDY:-ijepa_cross_context}"

for seed in ${SEEDS}; do
  for arm in ${ARMS}; do
    ARM="${arm}" ALPHA="${ALPHA}" SEED="${seed}" DATASET="${DATASET}" STUDY="${STUDY}" \
      sbatch --job-name="xctx-${DATASET}-${arm}-s${seed}" scripts/ijepa_cross_context.sbatch "$@"
  done
done
