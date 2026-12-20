# Supervisor meeting 2026-12-20: changes and runs

1. **Two lines in Spur-CIFAR10.** The dataset now draws the pattern of Nagarajan et al. (ICLR 2021,
   App. C.3.1), which Hamidieh et al. cite: a vertical line through the centre in all three channels and a
   horizontal line through the centre in the red channel, 1 pixel wide, each line channel at
   `0.5 -/+ 0.5 B` with B = 0.5 (uint8 64 or 191), original pixels replaced. Ten of the 16 four-bit codes map
   to the classes (`PATTERN_BITS` in `cospro/data/spur_cifar10.py`). The one-line results under
   `ijepa_cifar_line_pair` used the earlier single 2-pixel horizontal line; the reruns go to
   `ijepa_cifar_two_lines`.
2. **Teacher rank.** `cospro/evaluation/rank_metrics.py`: effective rank, RankMe, participation ratio,
   stable rank, numerical rank, alpha-ReQ, top-1/top-10 variance share, mean feature std, on mean-pooled
   image vectors and on patch tokens of the EMA target encoder. The scratch trainer logs them at every
   probe epoch (`teacher/image_effective_rank`, ...); `cospro.cli.ijepa_teacher_rank` measures the official
   ViT-H, continued arms and scratch runs on one Spur-CIFAR10 panel.
3. **I-JEPA trains on the biased split.** Check of the recorded runs: every continued CIFAR arm trained on
   the 45,000-image `train` split; the spurious arm's pattern equals the class pattern on 95.05 % of it
   (the random arm, 9.78 %, and the clean arm are controls by design). The Waterbirds I-JEPA runs
   (`ijepa_r1`, `ijepa_regularizers`, `ijepa_cross_context`) record `train`; the supervised `ijepa_finetune`
   runs record `cb_train`, which equalizes the classes and keeps the 95 % background correlation. The `"train_split": "ds_train"` in old
   `run.json` dataset configs is the probe field of `DatasetConfig` and played no part in training; it is
   now left out of the record. `cospro/methods/biased_training.py` makes both trainers refuse anything but
   the full biased `train` split and records the aligned share and group counts in `run.json`.
4. **Full training.** `cospro.cli.ijepa_scratch_train`: ViT-S from random weights (I-JEPA init), every weight
   trains, 300 epochs; ViT-S/4 at 32 px on Spur-CIFAR10, ViT-S/16 at 224 px on Waterbirds.
5. **Patching.** `cospro/methods/jepa_masking.py`: number of target blocks (official 4; sweep 6, 8, 10) and
   placement `center_edge` (one target on the image centre, which covers the line crossing on Spur-CIFAR10,
   one flush with a border, the rest random). `run.json` records the mean context and target shares.

Launchers: `scripts/submit_ijepa_scratch.sh`, `scripts/ijepa_teacher_rank.sbatch`,
`STUDY=ijepa_cifar_two_lines ... scripts/submit_ijepa_cifar_line_seed.sh`.
