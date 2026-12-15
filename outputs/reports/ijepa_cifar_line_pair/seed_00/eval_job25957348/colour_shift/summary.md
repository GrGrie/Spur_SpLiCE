# Colour pull of frozen I-JEPA encoders on Spur-CIFAR10 lines

Source `eval_job25957348`, 5 random halves of 10000 test images. Heads are fitted on the lined features of one half (same rows, two weightings) and scored on the other half without and with the line. Diagnostic heads fitted on test images; no WGA here.

Pull: logit change of class k when a line in k's colour is added to an image of another class, minus its change when a line in another colour is added (what any line does). Aligned pull: the same on images of class k. Probability shift: the same contrast in probability. Flip: share of images, correct without the line, that move to the colour's class with the line, minus the share that move to an average other wrong class.

| I-JEPA continued on | head | pull (misaligned) | pull (aligned) | probability shift (pp) | flip (%) | accuracy without / with line |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-10 | biased | 0.77 ± 0.04 | 0.87 ± 0.04 | 0.59 ± 0.07 | 0.28 ± 0.09 | 96.2 / 94.8 |
| CIFAR-10 | neutral | -0.03 ± 0.08 | -0.01 ± 0.09 | 0.03 ± 0.06 | 0.07 ± 0.06 | 96.7 / 95.1 |
| CIFAR-10 + random-colour lines | biased | 0.62 ± 0.03 | 0.66 ± 0.02 | 0.46 ± 0.07 | 0.23 ± 0.08 | 95.9 / 94.4 |
| CIFAR-10 + random-colour lines | neutral | -0.01 ± 0.05 | -0.03 ± 0.04 | 0.00 ± 0.06 | -0.01 ± 0.05 | 96.1 / 94.8 |
| Spur-CIFAR10 | biased | 0.81 ± 0.05 | 1.29 ± 0.03 | 1.24 ± 0.10 | 0.85 ± 0.11 | 95.4 / 93.4 |
| Spur-CIFAR10 | neutral | -0.24 ± 0.08 | 0.27 ± 0.05 | 0.24 ± 0.09 | 0.15 ± 0.13 | 95.7 / 94.1 |
| none (official I-JEPA) | biased | 0.77 ± 0.02 | 0.86 ± 0.04 | 0.90 ± 0.08 | 0.51 ± 0.09 | 93.5 / 90.4 |
| none (official I-JEPA) | neutral | -0.02 ± 0.04 | -0.02 ± 0.04 | -0.05 ± 0.08 | -0.11 ± 0.05 | 94.0 / 91.4 |

## Paired differences between encoders (same halves)

| difference | head | pull | probability shift (pp) | flip (%) |
|---|---|---:|---:|---:|
| Spur-CIFAR10 minus CIFAR-10 + random-colour lines | biased | 0.19 ± 0.02 | 0.78 ± 0.04 | 0.62 ± 0.11 |
| Spur-CIFAR10 minus CIFAR-10 + random-colour lines | neutral | -0.23 ± 0.04 | 0.23 ± 0.06 | 0.16 ± 0.10 |
| Spur-CIFAR10 minus CIFAR-10 | biased | 0.04 ± 0.01 | 0.65 ± 0.04 | 0.57 ± 0.12 |
| Spur-CIFAR10 minus CIFAR-10 | neutral | -0.21 ± 0.02 | 0.21 ± 0.06 | 0.08 ± 0.13 |
| CIFAR-10 + random-colour lines minus CIFAR-10 | biased | -0.15 ± 0.01 | -0.13 ± 0.03 | -0.05 ± 0.09 |
| CIFAR-10 + random-colour lines minus CIFAR-10 | neutral | 0.02 ± 0.03 | -0.03 ± 0.04 | -0.08 ± 0.07 |

## How to read it

- Biased head: how far a head trained on correlated data follows the colour; compare encoders.
- Neutral head: the colour carries no class information in its weights, so a pull above 0 means the encoder places the colour along the class direction itself.
- One training seed: the spread is over random halves of the test panel only.
