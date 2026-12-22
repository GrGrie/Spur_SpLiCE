# I-JEPA arms on Spur-CIFAR10: worst-group accuracy and feature space

Seed 0, attempt `eval_job26086778`, written 2026-12-21T14:17:07Z. Scored on 10000 test images (line colour independent of the class); heads fitted on 45000 training images.

## Heads

Biased head: fitted on the training split as it is (line colour = class colour on 95 %). Balanced head: 14 training images from each of 100 (class, colour) groups.

| encoder | biased WGA | biased: aligned | biased: misaligned | biased accuracy | worst group (biased) | balanced WGA | balanced accuracy |
|---|---:|---:|---:|---:|---|---:|---:|
| Trained on CIFAR-10 (no line) | 51.49 | 99.43 | 91.62 | 92.45 | cat with the dog pattern | 78.48 | 93.51 |
| Trained on CIFAR-10 with lines in random colours | 53.47 | 99.72 | 91.93 | 92.75 | cat with the dog pattern | 75.95 | 93.45 |
| Trained on Spur-CIFAR10 (line colour = class colour on 95 %) | 55.45 | 99.62 | 90.68 | 91.63 | cat with the dog pattern | 75.95 | 92.71 |
| Official I-JEPA (frozen) | 47.52 | 99.15 | 86.05 | 87.44 | cat with the dog pattern | 73.42 | 88.98 |

Aligned minus misaligned accuracy of the biased head is how much it relies on the line colour.

## Feature space (lined test panel, colours independent of the class)

| encoder | same-class neighbours | same-colour neighbours | line-colour probe | class probe | clean-to-lined cosine |
|---|---:|---:|---:|---:|---:|
| Trained on CIFAR-10 (no line) | 0.818 | 0.145 | 0.953 | 0.952 | 0.917 |
| Trained on CIFAR-10 with lines in random colours | 0.807 | 0.133 | 0.948 | 0.951 | 0.965 |
| Trained on Spur-CIFAR10 (line colour = class colour on 95 %) | 0.776 | 0.155 | 0.966 | 0.945 | 0.960 |
| Official I-JEPA (frozen) | 0.767 | 0.138 | 0.924 | 0.919 | 0.937 |

Same-class (same-colour) neighbours: share of an image's 10 nearest neighbours with the same class (line colour). Probes: logistic, fitted on one half of the panel and scored on the other.

## How to read it

- Clean versus spurious arm: the effect of training on images whose line colour follows the class.
- Random versus spurious arm (when present): both saw a line on every image; only the spurious arm saw the colour follow the class. A difference here comes from the correlation, a difference clean versus random from seeing lines at all.
- One seed: differences between arms carry no seed-to-seed spread yet.

## Verification

- same recipe (clean vs random)
- same data order (clean vs random)
- same crops and flips (clean vs random)
- same I-JEPA masks (clean vs random)
- same final step (clean vs random)
- same recipe (clean vs spurious)
- same data order (clean vs spurious)
- same crops and flips (clean vs spurious)
- same I-JEPA masks (clean vs spurious)
- same final step (clean vs spurious)
- clean arm saw no line in its inputs
- random arm inputs contained the line
- spurious arm inputs contained the line
- different checkpoints
- training split IDs rebuilt identically
- official initialization fingerprint matches every run
