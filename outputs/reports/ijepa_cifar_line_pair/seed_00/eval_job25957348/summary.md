# I-JEPA arms on Spur-CIFAR10: worst-group accuracy and feature space

Seed 0, attempt `eval_job25957348`, written 2026-12-15T01:48:11Z. Scored on 10000 test images (line colour independent of the class); heads fitted on 45000 training images.

## Heads

Biased head: fitted on the training split as it is (line colour = class colour on 95 %). Balanced head: 14 training images from each of 100 (class, colour) groups.

| encoder | biased WGA | biased: aligned | biased: misaligned | biased accuracy | worst group (biased) | balanced WGA | balanced accuracy |
|---|---:|---:|---:|---:|---|---:|---:|
| Trained on CIFAR-10 (no line) | 64.6 | 99.62 | 91.81 | 92.64 | cat with the horse colour | 81.01 | 94.19 |
| Trained on Spur-CIFAR10 (line colour = class colour on 95 %) | 61.39 | 99.91 | 89.82 | 90.89 | cat with the dog colour | 79.75 | 92.54 |
| Trained on CIFAR-10 with lines in random colours | 63.37 | 99.72 | 92.18 | 92.98 | cat with the dog colour | 82.28 | 93.72 |
| Official I-JEPA (frozen) | 52.21 | 99.34 | 85.44 | 86.91 | cat with the horse colour | 70.89 | 89.02 |

Aligned minus misaligned accuracy of the biased head is how much it relies on the line colour.

## Feature space (lined test panel, colours independent of the class)

| encoder | same-class neighbours | same-colour neighbours | line-colour probe | class probe | clean-to-lined cosine |
|---|---:|---:|---:|---:|---:|
| Trained on CIFAR-10 (no line) | 0.835 | 0.139 | 0.947 | 0.954 | 0.920 |
| Trained on Spur-CIFAR10 (line colour = class colour on 95 %) | 0.775 | 0.150 | 0.962 | 0.944 | 0.973 |
| Trained on CIFAR-10 with lines in random colours | 0.816 | 0.121 | 0.899 | 0.952 | 0.979 |
| Official I-JEPA (frozen) | 0.765 | 0.130 | 0.902 | 0.914 | 0.949 |

Same-class (same-colour) neighbours: share of an image's 10 nearest neighbours with the same class (line colour). Probes: logistic, fitted on one half of the panel and scored on the other.

## How to read it

- Clean versus spurious arm: the effect of training on images whose line colour follows the class.
- Random versus spurious arm (when present): both saw a line on every image; only the spurious arm saw the colour follow the class. A difference here comes from the correlation, a difference clean versus random from seeing lines at all.
- One seed: differences between arms carry no seed-to-seed spread yet.

## Verification

- same recipe (clean vs spurious)
- same data order (clean vs spurious)
- same crops and flips (clean vs spurious)
- same I-JEPA masks (clean vs spurious)
- same final step (clean vs spurious)
- same recipe (clean vs random)
- same data order (clean vs random)
- same crops and flips (clean vs random)
- same I-JEPA masks (clean vs random)
- same final step (clean vs random)
- clean arm saw no line in its inputs
- spurious arm inputs contained the line
- random arm inputs contained the line
- different checkpoints
- training split IDs rebuilt identically
- official initialization fingerprint matches every run
