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

## Results of experiments 1 and 2 (seed 0, `eval_job25957348`)

Report: `outputs/reports/ijepa_cifar_line_pair/seed_00/eval_job25957348/`. Random arm run: `job25957347`. Heads
are linear on frozen features; test lines have a colour independent of the class.

| I-JEPA continued on | biased WGA | aligned | misaligned | gap | balanced WGA | balanced acc. | same-class nbrs | colour probe | clean-to-lined cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 64.6 | 99.6 | 91.8 | 7.8 | 81.0 | 94.2 | 0.835 | 0.947 | 0.920 |
| CIFAR-10 + random-colour lines | 63.4 | 99.7 | 92.2 | 7.5 | 82.3 | 93.7 | 0.816 | 0.899 | 0.979 |
| Spur-CIFAR10 | 61.4 | 99.9 | 89.8 | 10.1 | 79.8 | 92.5 | 0.775 | 0.962 | 0.973 |
| none (official) | 52.2 | 99.3 | 85.4 | 13.9 | 70.9 | 89.0 | 0.765 | 0.902 | 0.949 |

- The correlation itself costs little. Spur-CIFAR10 against random-colour lines: biased WGA 2 points lower, the
  aligned-misaligned gap 2.6 points wider and misaligned accuracy lower on every class (largest on dog, 5.1).
  Seeing lines at all changes the gap by 0.3 points.
- Most of the shortcut comes from the head. Even the encoder that never saw a line gives a 7.8-point gap with
  the biased head, and a group-balanced head closes the gap for every encoder.
- Spur-CIFAR10 training encodes the line colour more strongly (colour probe 0.962 against 0.899 for random
  lines) and groups images by class less (same-class neighbours 0.775 against 0.816).
- The larger clean-to-lined cosine of the spurious arm comes from seeing lines during training: the random arm
  has the same value (0.979 against 0.973).
- Cat is the worst group for every encoder and head, so WGA here also tracks how hard cat is.
- One seed. The 2-point differences need seeds 1 and 2 (experiment 4) before they count.

## Next: colour pull and seed 1

**Colour pull (local, CPU).** `cospro.cli.ijepa_cifar_colour_shift` reads the cached clean and lined panel of an
eval run and asks whether adding a line in class k's colour moves a frozen head toward class k. Two heads are
fitted on the lined features of the same half of the panel: `biased` (95 % of the weight on aligned groups) and
`neutral` (equal weight per group). Same rows, so the heads differ only in the correlation; same halves for
every encoder, so encoder differences are paired. A neutral-head pull above 0 means the encoder itself places
the colour along the class direction, which a pretraining regularizer can target. A neutral pull near 0 with a
biased pull above 0 puts the shortcut in the head, where a balanced readout fixes it. The heads are fitted on
test images and serve only this diagnostic.

```bash
python -m cospro.cli.ijepa_cifar_colour_shift \
    --compare_dir outputs/reports/ijepa_cifar_line_pair/seed_00/eval_job25957348 --features <local features.pt>
```

**Seed 1 (cluster).** Random-colour and Spur-CIFAR10 arms at seed 1 with the seed-0 recipe (batch 32, 3000
steps, lr 1e-5), then their evaluation:

```bash
SEED=1 bash scripts/submit_ijepa_cifar_line_seed.sh
```

### Colour pull, seed 0 (`eval_job25957348/colour_shift/`)

Pull is in logits against a line of another colour; flip is the extra share of correct images moved to the
colour's class. Mean ± SD over 5 halves of the 10,000-image test panel.

| I-JEPA continued on | biased: pull | biased: flip (%) | neutral: pull (other class) | neutral: pull (own class) | neutral: flip (%) |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 0.77 ± 0.04 | 0.28 ± 0.09 | -0.03 ± 0.08 | -0.01 ± 0.09 | 0.07 ± 0.06 |
| CIFAR-10 + random-colour lines | 0.62 ± 0.03 | 0.23 ± 0.08 | -0.01 ± 0.05 | -0.03 ± 0.04 | -0.01 ± 0.05 |
| Spur-CIFAR10 | 0.81 ± 0.05 | 0.85 ± 0.11 | -0.24 ± 0.08 | 0.27 ± 0.05 | 0.15 ± 0.13 |
| none (official) | 0.77 ± 0.02 | 0.51 ± 0.09 | -0.02 ± 0.04 | -0.02 ± 0.04 | -0.11 ± 0.05 |

- The shortcut sits in the head. Every encoder lets a head fitted on correlated weights follow the colour
  (pull 0.6 to 0.8 logits), and with neutral weights the CIFAR-10, random-line and official encoders show no
  colour pull at all.
- Spur-CIFAR10 training leaves a small coupling in the encoder: under the neutral head, a line in class k's
  colour raises class k on class-k images (+0.27 logits) and lowers it on other images (-0.24). The other
  encoders show 0 for both. The coupling moves almost no predictions (0.15 ± 0.13 % extra flips).
- With the biased head, Spur-CIFAR10 flips 0.62 ± 0.11 % more correct images to the colour's class than the
  random-line encoder.
- Consequence for method work: on CIFAR the encoder-level harm is small and a balanced readout removes most of
  the WGA loss. Seed 1 decides whether the 2-point WGA gap is real before any further regularizer run.

### Colour erasure and correlation sweep, seed 0 (`eval_job25957348/colour_followups/`)

Heads and erasers fitted on the diagnostic split (lined test images of one half), scored on the other half, 5
halves. Entry point `cospro.cli.ijepa_cifar_colour_followups`.

- LEACE erasure of the line colour, estimated with equal weight per group, takes the colour probe to chance
  (10 %) for every encoder and keeps lined accuracy. Extra flips of the 95 %-aligned head fall to about 0 for
  CIFAR-10 (0.12), random lines (0.04) and official (0.06). Spur-CIFAR10 keeps 0.32 ± 0.11, the same as its
  balanced head (0.34): its colour effect depends on the image's class and survives linear erasure.
- The same eraser estimated on 95 %-aligned weights removes class information (aligned accuracy 25 to 31 %,
  lined accuracy 70 to 79 %) and leaves the colour probe at 80 to 85 %. Erasure needs decorrelated colour
  labels, the same requirement as a balanced head.
- Sweep of the head's aligned share (0.1 to 0.99): extra flips rise with the share for every encoder.
  Spur-CIFAR10 sits highest at every share (0.15 at no correlation, 0.85 at 0.95, 1.70 at 0.99) and loses
  the most misaligned accuracy among the trained encoders (94.0 to 91.0). Random-colour lines stay lowest.
