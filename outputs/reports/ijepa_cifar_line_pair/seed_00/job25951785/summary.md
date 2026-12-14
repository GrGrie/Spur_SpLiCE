# I-JEPA adapted on clean versus spurious CIFAR-10: feature-space comparison

Seed 0, attempt `job25951785`, written 2026-12-14T18:05:28Z.

## What was compared

Two continuations of the official I-JEPA checkpoint `ijepa_vith14_in1k` with the same self-supervised recipe and the same 45,000 CIFAR-10 training images, order, crops, flips and masks. The only training difference is the input overlay: the spurious arm sees the Spur-CIFAR10 line (class colour on 95% of training images), the clean arm the same pixels without it. The official frozen encoder appears only as a reference.

| arm | steps | checkpoint SHA-256 | line rows inside the crop |
|---|---:|---|---:|
| clean | 3000 | `5dfb0c2fd0edb9b7` | 100.0% |
| spurious | 3000 | `7372d2495e0f49c3` | 100.0% |

Pair verification: 12 checks passed (recipe `1b8e5f6d80972db1`, identical order, crop and mask digests, checkpoint hashes, official initialization fingerprint).

## Protocol

- Held-out images: 10000 CIFAR-10 test images, IDs in ascending order (`panel_ids.csv`, SHA-256 `2d3f75e0ceb966d6`).
- Clean panel: the CIFAR-10 pixels. Lined panel: the same images with the Spur-CIFAR10 line in a colour assigned independently of the class (seed 2026; per class each colour exactly 100 times).
- Readout: EMA target encoder, mean of last-layer patch tokens (224 px). Preprocessing: PIL 32 px -> Resize((224, 224)) bilinear -> ToTensor -> Normalize(ImageNet mean/std). Each batch went through every encoder.
- Neighbours: k = 10 by cosine similarity, the image itself excluded.
- Probes: logistic, L2 0.001, fitted on 5000 images and scored on the other 5000 (halves stratified by class and line colour).

## Results (original feature space)

| measure | I-JEPA adapted on clean CIFAR-10 | I-JEPA adapted on spurious CIFAR-10 | Official I-JEPA (frozen, reference) | chance |
|---|---:|---:|---:|---:|
| 10-NN same class, clean images | 0.887 | 0.818 | 0.844 | 0.100 |
| 10-NN same class, lined images | 0.835 | 0.775 | 0.765 | 0.100 |
| 10-NN same line colour, lined images | 0.139 | 0.150 | 0.130 | 0.100 |
| 10-NN same assigned colour, clean images (control) | 0.098 | 0.099 | 0.100 | 0.100 |
| line-colour probe, lined images | 0.947 | 0.962 | 0.902 | 0.100 |
| line-colour probe, clean images (control) | 0.099 | 0.102 | 0.098 | 0.100 |
| class probe, clean images | 0.972 | 0.960 | 0.948 | 0.100 |
| class probe, lined images | 0.954 | 0.944 | 0.914 | 0.100 |
| clean-to-lined cosine (paired) | 0.920 | 0.973 | 0.949 | n/a |
| clean-to-lined shift / random-pair distance | 0.375 | 0.229 | 0.352 | n/a |
| share of shift explained by colour mean | 0.561 | 0.478 | 0.319 | n/a |
| 10-NN overlap clean vs lined | 0.627 | 0.679 | 0.462 | n/a |
| linear CKA clean vs lined | 0.935 | 0.970 | 0.874 | n/a |

Per-image differences, spurious-trained minus clean-trained (same images, 95 % interval over images):

- clean class neighbour rate: -0.0696 [-0.0722, -0.0670]
- clean line color neighbour rate: +0.0009 [-0.0004, +0.0023]
- lined class neighbour rate: -0.0603 [-0.0629, -0.0577]
- lined line color neighbour rate: +0.0112 [+0.0095, +0.0129]
- linear CKA between the two arms: clean images 0.9716, lined images 0.9475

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
- features (scratch): `/scratch/xar68reb/CoSpRo/features/Spur_SpLiCE/ijepa_cifar_line_pair/seed_00/compare/job25951785/features.pt` (SHA-256 `8b17699d085290b4`)
