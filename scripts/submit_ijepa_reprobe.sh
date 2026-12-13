#!/usr/bin/env bash
# Re-probe the official I-JEPA checkpoint and saved continued-pretraining checkpoints under the corrected
# probe protocol, one scripts/ijepa_reprobe.sbatch job each. Validation unless --final_test is passed.
#
#   bash scripts/submit_ijepa_reprobe.sh                      # official + the default arms of ijepa_regularizers
#   ARMS="r1_w0_drop spread1" bash scripts/submit_ijepa_reprobe.sh
#   STUDY=ijepa_regularizers_v2 bash scripts/submit_ijepa_reprobe.sh
#   OFFICIAL=0 bash scripts/submit_ijepa_reprobe.sh --draws 10
#
# ARMS are arm names without the model prefix; every run.json of every seed found for them is used.
# Runs whose checkpoint is missing on scratch are skipped with a message.

set -euo pipefail
STUDY="${STUDY:-ijepa_regularizers}"
MODEL="${MODEL:-ijepa_vith14_in1k}"
ARMS="${ARMS:-r1_w0_drop spread1 r2bc1 r2ctr1 r3bc0.5 r3ctr0.5 r1rev1_spread1}"

if [[ "${OFFICIAL:-1}" == 1 ]]; then
  MODEL="${MODEL}" sbatch --job-name="reprobe-official" scripts/ijepa_reprobe.sbatch "$@"
fi

for arm in ${ARMS}; do
  found=0
  for run_json in outputs/seeds/"${STUDY}"/seed_*/"${MODEL}_${arm}"/*/run.json; do
    [[ -f "${run_json}" ]] || continue
    found=1
    checkpoint="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("checkpoint") or "")' "${run_json}")"
    if [[ -z "${checkpoint}" || ! -f "${checkpoint}" ]]; then
      echo "skip ${run_json}: checkpoint '${checkpoint}' is missing"
      continue
    fi
    MODEL="${MODEL}" RUN_JSON="${run_json}" sbatch --job-name="reprobe-${arm}" scripts/ijepa_reprobe.sbatch "$@"
  done
  if [[ "${found}" == 0 ]]; then
    echo "no run.json for arm ${arm} in ${STUDY}"
  fi
done
