# Colour erasure and correlation sweep on frozen I-JEPA CIFAR features

Source `eval_job25957348`, 5 halves of 10000 test images. Heads and erasers were fitted on the diagnostic split (lined test images of one half), not on the Spur-CIFAR10 training set, and scored on the other half. No WGA here.

Extra flips: share of images, correct without the line, that move to the colour's class with the line, minus the share that move to an average other wrong class.

## Erasure (biased head, 95 % aligned weight)

| I-JEPA continued on | features | extra flips (%) | aligned acc. | misaligned acc. | lined acc. | colour probe (%) |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-10 | no erasure | 0.28 ± 0.09 | 96.7 ± 0.3 | 94.5 ± 0.2 | 94.8 ± 0.2 | 94.5 ± 0.4 |
| CIFAR-10 | colour erased (estimated without correlation) | 0.12 ± 0.06 | 95.2 ± 0.5 | 94.8 ± 0.2 | 94.9 ± 0.2 | 10.0 ± 0.0 |
| CIFAR-10 | colour erased (estimated on 95 % aligned weights) | -0.86 ± 0.07 | 28.8 ± 2.2 | 84.8 ± 0.3 | 79.2 ± 0.3 | 83.4 ± 0.2 |
| CIFAR-10 + random-colour lines | no erasure | 0.23 ± 0.08 | 96.4 ± 0.4 | 94.2 ± 0.2 | 94.4 ± 0.2 | 89.8 ± 0.4 |
| CIFAR-10 + random-colour lines | colour erased (estimated without correlation) | 0.04 ± 0.05 | 94.9 ± 0.5 | 94.3 ± 0.3 | 94.4 ± 0.2 | 10.0 ± 0.0 |
| CIFAR-10 + random-colour lines | colour erased (estimated on 95 % aligned weights) | -0.83 ± 0.07 | 30.7 ± 2.0 | 81.8 ± 0.8 | 76.7 ± 0.8 | 79.5 ± 0.5 |
| Spur-CIFAR10 | no erasure | 0.85 ± 0.11 | 97.7 ± 0.8 | 92.9 ± 0.3 | 93.4 ± 0.2 | 95.7 ± 0.2 |
| Spur-CIFAR10 | colour erased (estimated without correlation) | 0.32 ± 0.11 | 96.5 ± 0.4 | 93.4 ± 0.2 | 93.7 ± 0.2 | 10.0 ± 0.0 |
| Spur-CIFAR10 | colour erased (estimated on 95 % aligned weights) | -0.80 ± 0.05 | 26.5 ± 3.0 | 82.8 ± 0.6 | 77.1 ± 0.8 | 85.2 ± 0.4 |
| none (official I-JEPA) | no erasure | 0.51 ± 0.09 | 93.9 ± 0.9 | 90.0 ± 0.2 | 90.4 ± 0.3 | 90.4 ± 0.3 |
| none (official I-JEPA) | colour erased (estimated without correlation) | 0.06 ± 0.06 | 91.0 ± 1.1 | 90.5 ± 0.1 | 90.5 ± 0.1 | 10.0 ± 0.0 |
| none (official I-JEPA) | colour erased (estimated on 95 % aligned weights) | -1.50 ± 0.06 | 25.4 ± 3.2 | 75.3 ± 1.0 | 70.3 ± 1.0 | 79.7 ± 0.4 |

## Correlation sweep: extra flips (%) / misaligned accuracy (%)

| I-JEPA continued on | 0.1 | 0.5 | 0.8 | 0.9 | 0.95 | 0.99 |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 0.07 / 95.2 | 0.13 / 95.1 | 0.19 / 95.0 | 0.23 / 94.8 | 0.28 / 94.5 | 0.65 / 93.4 |
| CIFAR-10 + random-colour lines | -0.01 / 94.8 | 0.05 / 94.7 | 0.10 / 94.6 | 0.16 / 94.4 | 0.23 / 94.2 | 0.46 / 93.1 |
| Spur-CIFAR10 | 0.15 / 94.0 | 0.28 / 93.8 | 0.44 / 93.6 | 0.63 / 93.3 | 0.85 / 92.9 | 1.70 / 91.0 |
| none (official I-JEPA) | -0.11 / 91.4 | 0.01 / 91.1 | 0.20 / 90.8 | 0.38 / 90.5 | 0.51 / 90.0 | 1.09 / 87.8 |
