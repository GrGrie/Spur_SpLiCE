# I-JEPA adapted on clean versus spurious CIFAR-10: feature-space comparison

Seed 0, attempt `job25940399`, written 2026-12-14T13:49:12Z.

## What was compared

Two continuations of the official I-JEPA checkpoint `ijepa_vith14_in1k` with the same self-supervised recipe and the same 45,000 CIFAR-10 training images, order, crops, flips and masks. The only training difference is the input overlay: the spurious arm sees the Spur-CIFAR10 line (class colour on 95% of training images), the clean arm the same pixels without it. The official frozen encoder appears only as a reference.

| arm | steps | checkpoint SHA-256 | line rows inside the crop |
|---|---:|---|---:|
| clean | 20 | `5ce4f366b83c933e` | 100.0% |
| spurious | 20 | `e067f8aae31b2eda` | 100.0% |

Pair verification: 12 checks passed (recipe `ef64003c978e6575`, identical order, crop and mask digests, checkpoint hashes, official initialization fingerprint).

## Protocol

- Held-out images: 200 CIFAR-10 test images, IDs in ascending order (`panel_ids.csv`, SHA-256 `34766bc2c8a44bc3`).
- Clean panel: the CIFAR-10 pixels. Lined panel: the same images with the Spur-CIFAR10 line in a colour assigned independently of the class (seed 2026; per class each colour exactly 2 times).
- Readout: EMA target encoder, mean of last-layer patch tokens (224 px). Preprocessing: PIL 32 px -> Resize((224, 224)) bilinear -> ToTensor -> Normalize(ImageNet mean/std). Each batch went through every encoder.
- Neighbours: k = 10 by cosine similarity, the image itself excluded.
- Probes: logistic, L2 0.001, fitted on 100 images and scored on the other 100 (halves stratified by class and line colour).

## Results (original feature space)

| measure | I-JEPA adapted on clean CIFAR-10 | I-JEPA adapted on spurious CIFAR-10 | Official I-JEPA (frozen, reference) | chance |
|---|---:|---:|---:|---:|
| 10-NN same class, clean images | 0.576 | 0.575 | 0.576 | 0.096 |
| 10-NN same class, lined images | 0.476 | 0.475 | 0.473 | 0.096 |
| 10-NN same line colour, lined images | 0.091 | 0.092 | 0.090 | 0.096 |
| 10-NN same assigned colour, clean images (control) | 0.070 | 0.069 | 0.070 | 0.096 |
| line-colour probe, lined images | 0.220 | 0.220 | 0.220 | 0.100 |
| line-colour probe, clean images (control) | 0.090 | 0.090 | 0.090 | 0.100 |
| class probe, clean images | 0.860 | 0.860 | 0.850 | 0.100 |
| class probe, lined images | 0.710 | 0.700 | 0.700 | 0.100 |
| clean-to-lined cosine (paired) | 0.945 | 0.946 | 0.945 | n/a |
| clean-to-lined shift / random-pair distance | 0.361 | 0.360 | 0.361 | n/a |
| share of shift explained by colour mean | 0.344 | 0.344 | 0.341 | n/a |
| 10-NN overlap clean vs lined | 0.626 | 0.625 | 0.622 | n/a |
| linear CKA clean vs lined | 0.881 | 0.882 | 0.880 | n/a |

Per-image differences, spurious-trained minus clean-trained (same images, 95 % interval over images):

- clean class neighbour rate: -0.0010 [-0.0030, +0.0010]
- clean line color neighbour rate: -0.0015 [-0.0032, +0.0002]
- lined class neighbour rate: -0.0010 [-0.0024, +0.0004]
- lined line color neighbour rate: +0.0015 [-0.0002, +0.0032]
- linear CKA between the two arms: clean images 1.0000, lined images 1.0000

## How to read it

- *Colour is readable* when the line-colour probe on lined images scores above 0.10; the probe on clean images is the control and should stay near 0.10.
- *Colour organizes neighbourhoods* when the 10-NN same-line-colour rate on lined images rises above its chance level; a readable colour can still leave neighbourhoods organized by class.
- The scatter plots share one jointly fitted PCA and are descriptive; the numbers above come from the full-dimensional features.
- Clean versus lined training separates the effect of training on lined images from no line; it cannot tell learning the colour-class correlation apart from mere exposure to lines. A third arm with line colours drawn independently of the class (Spur-CIFAR10 with train correlation 0.1) would separate the two and is the recommended next control.
- One seed: differences between arms carry no seed-to-seed spread yet.

## Files

- `feature_space_clean.pdf`
- `feature_space_clean.png`
- `feature_space_lined.pdf`
- `feature_space_lined.png`
- `feature_space_reference.pdf`
- `feature_space_reference.png`
- `panel_ids.csv`
- `readable_vs_organizing.pdf`
- `readable_vs_organizing.png`
- `results.json`
- `summary.md`
- features (scratch): `/scratch/xar68reb/CoSpRo/features/Spur_SpLiCE/ijepa_cifar_line_pair_smoke/seed_00/compare/job25940399/features.pt` (SHA-256 `944f2f86eb021f19`)
