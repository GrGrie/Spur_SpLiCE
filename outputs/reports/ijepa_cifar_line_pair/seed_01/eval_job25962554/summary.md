# I-JEPA arms on Spur-CIFAR10: worst-group accuracy and feature space

Seed 1, attempt `eval_job25962554`, written 2026-12-15T18:16:14Z. Scored on 10000 test images (line colour independent of the class); heads fitted on 45000 training images.

## Heads

Biased head: fitted on the training split as it is (line colour = class colour on 95 %). Balanced head: 14 training images from each of 100 (class, colour) groups.

| encoder | biased WGA | biased: aligned | biased: misaligned | biased accuracy | worst group (biased) | balanced WGA | balanced accuracy |
|---|---:|---:|---:|---:|---|---:|---:|
| Trained on CIFAR-10 with lines in random colours | 63.37 | 99.72 | 92.27 | 93.06 | cat with the dog colour | 83.54 | 93.72 |
| Trained on Spur-CIFAR10 (line colour = class colour on 95 %) | 61.39 | 99.81 | 90.38 | 91.38 | cat with the dog colour | 79.75 | 92.68 |
| Official I-JEPA (frozen) | 52.21 | 99.34 | 85.44 | 86.91 | cat with the horse colour | 70.89 | 89.02 |

Aligned minus misaligned accuracy of the biased head is how much it relies on the line colour.

## Feature space (lined test panel, colours independent of the class)

| encoder | same-class neighbours | same-colour neighbours | line-colour probe | class probe | clean-to-lined cosine |
|---|---:|---:|---:|---:|---:|
| Trained on CIFAR-10 with lines in random colours | 0.811 | 0.122 | 0.898 | 0.953 | 0.979 |
| Trained on Spur-CIFAR10 (line colour = class colour on 95 %) | 0.776 | 0.148 | 0.954 | 0.946 | 0.974 |
| Official I-JEPA (frozen) | 0.765 | 0.130 | 0.902 | 0.914 | 0.949 |

Same-class (same-colour) neighbours: share of an image's 10 nearest neighbours with the same class (line colour). Probes: logistic, fitted on one half of the panel and scored on the other.

## How to read it

- Clean versus spurious arm: the effect of training on images whose line colour follows the class.
- Random versus spurious arm (when present): both saw a line on every image; only the spurious arm saw the colour follow the class. A difference here comes from the correlation, a difference clean versus random from seeing lines at all.
- One seed: differences between arms carry no seed-to-seed spread yet.

## Verification

- same recipe (random vs spurious)
- same data order (random vs spurious)
- same crops and flips (random vs spurious)
- same I-JEPA masks (random vs spurious)
- same final step (random vs spurious)
- random arm inputs contained the line
- spurious arm inputs contained the line
- different checkpoints
- training split IDs rebuilt identically
- official initialization fingerprint matches every run
