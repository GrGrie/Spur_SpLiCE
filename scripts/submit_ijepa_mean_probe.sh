#!/usr/bin/env bash
# Submit the frozen mean-pool probe for every finished cross-context run (and the official checkpoint).
# Validation by default; pass --final_test for the single locked test pass, which writes to its own study.
#
#   bash scripts/submit_ijepa_mean_probe.sh                                    # validation, all arms and seeds
#   SEEDS="0" ARMS="plain edit cross_a0.5" bash scripts/submit_ijepa_mean_probe.sh
#   DATASET=metashift bash scripts/submit_ijepa_mean_probe.sh
#   PROBE_STUDY=ijepa_mean_probe_test bash scripts/submit_ijepa_mean_probe.sh --final_test   # locked test
#
# Runs without a saved checkpoint are skipped with a message.

set -euo pipefail
TRAIN_STUDY="${TRAIN_STUDY:-ijepa_cross_context}"
PROBE_STUDY="${PROBE_STUDY:-ijepa_mean_probe}"
MODEL="${MODEL:-ijepa_vith14_in1k}"
DATASET="${DATASET:-waterbirds}"
ARMS="${ARMS:-plain edit cross_a0.5}"
SEEDS="${SEEDS:-0 1 2}"

if [[ "${OFFICIAL:-1}" == 1 ]]; then
  DATASET="${DATASET}" STUDY="${PROBE_STUDY}" sbatch --job-name="meanprobe-${DATASET}-official" \
    scripts/ijepa_mean_probe.sbatch "$@"
fi

for seed in ${SEEDS}; do
  seed_dir="seed_$(printf '%02d' "${seed}")"
  for arm in ${ARMS}; do
    for run_json in outputs/seeds/"${TRAIN_STUDY}"/"${seed_dir}"/"${MODEL}_${DATASET}_${arm}"/*/run.json; do
      if [[ ! -f "${run_json}" ]]; then
        echo "no run.json for ${arm} seed ${seed} in ${TRAIN_STUDY}"
        continue
      fi
      checkpoint="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("checkpoint") or "")' "${run_json}")"
      if [[ -z "${checkpoint}" || ! -f "${checkpoint}" ]]; then
        echo "skip ${run_json}: checkpoint '${checkpoint}' is missing"
        continue
      fi
      RUN_JSON="${run_json}" STUDY="${PROBE_STUDY}" sbatch --job-name="meanprobe-${arm}-s${seed}" \
        scripts/ijepa_mean_probe.sbatch "$@"
    done
  done
done
