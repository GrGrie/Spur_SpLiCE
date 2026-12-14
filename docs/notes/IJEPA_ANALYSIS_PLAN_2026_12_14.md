# I-JEPA on spurious data: where we stand and what to run next

Written 2026-12-14 from the results in `outputs/` (all seed 0, Waterbirds numbers on validation).

## What the results say so far

Waterbirds, I-JEPA ViT-H/14 IN-1k, linear head on the mean of the patch tokens. "Biased head" is fitted on the
full biased train split, "balanced head" on group-balanced draws (`ijepa_reprobe`, `ijepa_mean_probe`).

| encoder | biased head WGA | balanced head WGA |
|---|---:|---:|
| official, frozen | 54.9 | 77.3 |
| plain continued pretraining (20 epochs on Waterbirds) | 65.4 | 84.0 |
| + R2 object-weighted targets (border contrast) | 66.9 | 84.7 |
| + R2 control (image centre) | 66.2 | 84.7 |
| + R3 background recombination | 67.7 | 84.8 |
| + R3 control (centre) | 69.5 | 84.7 |
| + spread term alone | 66.2 | 84.2 |
| + block-relative loss (idea 2, gate failed) | 66.2 | n/a |
| + distant-context edit / cross-context target | 52.6 / 52.6 | n/a |
| + R1 reversed with spread | 36.8 | 66.6 |

Same encoders, different readout (which tokens the head averages):

| readout | official, biased | plain continued, biased | plain continued, balanced |
|---|---:|---:|---:|
| mean of all tokens | 54.9 | 65.4 | 84.0 |
| centre 10 % of tokens | 56.4 | 65.4 | 85.7 |
| border-contrast top 10 % (label-free foreground) | 62.4 | 72.2 | 87.7 |

Spur-CIFAR10 matched pair (this week): training I-JEPA on lined images leaves the feature space organized by
class. Line colour stays linearly readable (probe 0.95 vs 0.96) but barely groups images (same-colour neighbours
0.14 vs 0.15). Class neighbourhoods get worse (same-class neighbours 0.84 vs 0.78 on lined images), and the
spurious-trained encoder moves much less when the line is added (cosine 0.97 vs 0.92).

## What this means

1. **Every encoder regularizer lands within about 2 points of plain continued pretraining, or below it.** The +10
   points over the official model come from adapting to the dataset. One seed per arm, so a 2-point difference
   is within what a second seed could change.
2. **The readout is the biggest label-free lever found so far.** Averaging the border-contrast foreground tokens
   adds 7 points on top of either encoder, more than any training change.
3. **The features hold the bird in every arm.** The balanced head beats the biased head by 18 to 22 points
   everywhere. The failure sits mostly in what a head fitted on biased data chooses to read.
4. **We have not yet tested whether the correlation in the pretraining data matters.** Flaw C in
   `ijepa_summary.tex` ("the objective rewards the co-occurrence") motivates R1 to R3, but no run compares
   pretraining on correlated data with pretraining on the same images without the correlation. The CIFAR pair
   hints that I-JEPA does not organize its space around the spurious cue. If that holds on Waterbirds,
   objective-level fixes target the wrong part and the work should move to the readout.

## Experiments, in the order I would run them

| # | experiment | question it answers | cost | needs |
|---|---|---|---|---|
| 1 | **WGA of the CIFAR pair.** Biased and balanced heads on Spur-CIFAR10 (train correlation 0.95) for the clean-trained, spurious-trained and official encoders | Does the feature-space change we saw this week change WGA? | 1 GPU job, existing checkpoints | nothing new |
| 2 | **Third CIFAR arm: lines in random colours during training** (Spur-CIFAR10 with train correlation 0.1), compared with the pair | Is the effect from the colour-class correlation or from seeing lines at all? | 1 training + 1 compare job, same code | nothing new |
| 3 | **Bird vs background sensitivity on Waterbirds encoders.** Per image, remove the bird tokens or the background tokens through the attention mask (as in round 2) and measure how far the image vector moves. Same histogram as `line_shift.png`, one per encoder | How much of each encoder's image vector comes from the bird and how much from the background, and does any regularizer change that? | 1 GPU job, existing checkpoints and CUB masks | nothing new |
| 4 | **Seeds 1 and 2 for plain continued pretraining, R2 and R3**, each scored with mean and border-contrast readouts | Is any difference in the tables above larger than the seed spread? | 6 training jobs | nothing new |
| 5 | **Waterbirds matched pair: correlated (95 %) vs decorrelated (50 %) pretraining** on the same birds and backgrounds, same recipe as the CIFAR pair. Report WGA, t-SNE coloured by class and by background, same-class and same-background neighbours, and the shift when the background is swapped under the same bird | The central question: does I-JEPA's objective absorb the correlation on a realistic dataset? | 2 training + 1 compare job | Places365 backgrounds of the four Waterbirds categories to rebuild the images with CUB masks (a download; I need your OK) |
| 6 | **Oracle versions of R2 and R3** with ground-truth CUB masks in place of border contrast | Upper bound of each encoder fix: if the oracle does not beat plain continued pretraining by a few points, the label-free version will not either | 2 training jobs | CUB masks (have them) |
| 7 | **Readout track.** Oracle bird-token averaging, border-contrast readout at several fractions and a learned attention pool fitted on biased data | How much the readout alone can recover, and whether a learned pool picks the background like the linear head does | 1 GPU job per encoder | nothing new |
| 8 | **Cue-size dose response on Spur-CIFAR10**: line width 2, 4, 8 and 16 px (6 % to 50 % of the image), frozen and continued | Does WGA fall with the area of the cue, as flaw B predicts? | 4 to 8 jobs | nothing new |
| 9 | **Other SSL encoders** (MAE, DINO, DINOv2, supervised) with the same probe. `frozen_encoder_baselines` exists, its results are not in `outputs/` yet | Is the gap specific to I-JEPA or shared by every encoder? | 1 job per encoder | nothing new |

Every experiment writes the two figure types that worked this week: a t-SNE map coloured by class and by the
spurious attribute, and a histogram of how far features move when the spurious attribute changes.

## What I would do

Run 1, 2 and 3 first: they reuse existing checkpoints or code and finish within a day. Then 4 to know the noise
level. Experiment 5 decides the direction:

- **Correlated and decorrelated pretraining give the same WGA:** the objective is fine and the readout is the
  problem. Drop R1 to R3, build the method around foreground token selection (experiment 7) and present the
  matched pairs as the evidence.
- **Correlated pretraining is clearly worse:** the objective absorbs the correlation. Run the oracles
  (experiment 6), keep only fixes whose oracle beats plain continued pretraining, and judge them with the
  border-contrast readout as well as the mean.

## Running experiments 1 to 3

From the repository root on the cluster, after `git pull`:

```bash
# 1 and 2: evaluates the existing pair now, trains the random-colour arm, then evaluates all three arms
CLEAN_RUN=outputs/seeds/ijepa_cifar_line_pair/seed_00/ijepa_vith14_in1k_cifar_clean/job25951783/run.json \
SPURIOUS_RUN=outputs/seeds/ijepa_cifar_line_pair/seed_00/ijepa_vith14_in1k_cifar_spurious/job25951784/run.json \
bash scripts/submit_ijepa_cifar_line_random.sh

# 3: every seed-0 Waterbirds continued-pretraining run plus the official encoder
sbatch scripts/ijepa_waterbirds_sensitivity.sbatch
```

Entry points: `cospro.cli.ijepa_cifar_line_eval` (heads and panel metrics), `cospro.cli.ijepa_cifar_line_train
--overlay random` and `cospro.cli.ijepa_waterbirds_sensitivity`. Figures on the PC:
`cospro.cli.ijepa_cifar_line_figures --compare_dir <eval report> --features <local features.pt>` (t-SNE,
line shift and WGA bars) and `cospro.cli.ijepa_waterbirds_sensitivity_figures --report_dir <report>`.
