# Structural pilot, idea 2 (block-relative auxiliary loss): full

- Decision: **trained_and_probed**
- Slurm job 25937111, commit 0c52e6a6b1573714628721bd417bc922ea0ea5a9, weight 0.1

## Diagnostic result (frozen gate)

- Gate status: **failed** (flag `pass_idea2`)
- Reasons: far_coherence_not_reliably_above_local
- gate.json: `/home/xar68reb/Spur_SpLiCE/outputs/seeds/ijepa_structural_gate/seed_00/ijepa_vith14_in1k_waterbirds_idea2_gate/job25937111/gate.json`
- Valid pairs 509/509; excluded {'near_zero_far': 0, 'near_zero_near': 0, 'small_block': 0}
- Coherence far 0.2058 vs local 0.1709; gap 0.03487 (95% CI 0.02683 to 0.04309)
- Coherent far shift 0.01336, raw drift far 0.07092 / local 0.1304, no-op 0 (per coordinate)

## Runs

- Smoke: 20 steps, GPU peak 21.538 GB, `/home/xar68reb/Spur_SpLiCE/outputs/seeds/ijepa_structural_pilot_smoke/seed_00/ijepa_vith14_in1k_waterbirds_plain_brc0.1/job25937111/run.json`
- Training: `/home/xar68reb/Spur_SpLiCE/outputs/seeds/ijepa_structural_pilot/seed_00/ijepa_vith14_in1k_waterbirds_plain_brc0.1/job25937111/run.json`, gate override `full`
- Checkpoint: `/scratch/xar68reb/CoSpRo/checkpoints/Spur_SpLiCE/ijepa_structural_pilot/seed_00/ijepa_vith14_in1k_waterbirds_plain_brc0.1/job25937111/continued.pt` (sha256 7a08216e333e3f7d)

## WGA outcome (validation, fixed mean-pool probe) vs A (job25935725)

- probe.json: `/home/xar68reb/Spur_SpLiCE/outputs/seeds/ijepa_mean_probe/seed_00/ijepa_vith14_in1k_waterbirds_plain_brc0.1/job25937111/probe.json`; A: `outputs/seeds/ijepa_mean_probe/seed_00/ijepa_vith14_in1k_waterbirds_plain/job25935725/probe.json`

| group | n (A) | n (new) | A | new | Δ |
|---|---:|---:|---:|---:|---:|
| background=land, y=landbird | 467 | 467 | 99.57 | 99.79 | +0.22 |
| background=land, y=waterbird | 133 | 133 | 65.41 | 66.17 | +0.76 |
| background=water, y=landbird | 466 | 466 | 69.1 | 69.1 | +0.00 |
| background=water, y=waterbird | 133 | 133 | 96.99 | 96.99 | +0.00 |
| overall accuracy | | | 83.65 | 83.82 | +0.17 |
| **WGA** | | | 65.41 | 66.17 | +0.76 |
| group mean | | | 82.77 | 83.01 | +0.24 |

- Paired over 1199 images (order verified: both probes' recorded group counts and accuracies recompute exactly from the validation labels in index order): wrong→right 4, right→wrong 2
  - background=land, y=landbird: wrong→right 1, right→wrong 0
  - background=water, y=landbird: wrong→right 2, right→wrong 2
  - background=land, y=waterbird: wrong→right 1, right→wrong 0
  - background=water, y=waterbird: wrong→right 0, right→wrong 0
