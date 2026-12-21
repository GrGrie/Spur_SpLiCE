# How much of each I-JEPA encoder's Waterbirds features comes from the bird and the background

Attempt `job25960952`, written 2026-12-15T14:45:54Z, 1199 val images. Shift = distance between the two feature vectors divided by the median distance between two different images (1 = as different as two unrelated images). Median per encoder.

| encoder | image vector, bird removed | image vector, background removed | bird tokens, background removed | background tokens, bird removed | bird/background ratio (vector) |
|---|---:|---:|---:|---:|---:|
| official | 0.707 | 0.616 | 0.643 | 0.711 | 1.148 |
| ijepa_regularizers/ijepa_vith14_in1k_r1rev0.3_spread1 | 0.363 | 0.600 | 0.560 | 0.350 | 0.605 |
| ijepa_regularizers/ijepa_vith14_in1k_r1rev1_spread1 | 0.317 | 0.616 | 0.544 | 0.303 | 0.514 |
| ijepa_regularizers/ijepa_vith14_in1k_r1rev1_spread1_r2bc1_r3bc0.5 | 0.344 | 0.625 | 0.553 | 0.333 | 0.551 |
| ijepa_regularizers/ijepa_vith14_in1k_r1rev1_spread1_r3bc0.5 | 0.329 | 0.621 | 0.545 | 0.314 | 0.530 |
| ijepa_regularizers/ijepa_vith14_in1k_r1_w0_drop | 0.481 | 0.560 | 0.609 | 0.476 | 0.859 |
| ijepa_regularizers/ijepa_vith14_in1k_r2bc1 | 0.549 | 0.550 | 0.612 | 0.554 | 0.998 |
| ijepa_regularizers/ijepa_vith14_in1k_r2ctr1 | 0.513 | 0.560 | 0.602 | 0.510 | 0.915 |
| ijepa_regularizers/ijepa_vith14_in1k_r3bc0.5 | 0.524 | 0.546 | 0.598 | 0.519 | 0.960 |
| ijepa_regularizers/ijepa_vith14_in1k_r3ctr0.5 | 0.512 | 0.555 | 0.599 | 0.507 | 0.922 |
| ijepa_regularizers/ijepa_vith14_in1k_spread1 | 0.523 | 0.575 | 0.673 | 0.512 | 0.910 |
| ijepa_regularizers_v2/ijepa_vith14_in1k_r1_w0_drop | 0.483 | 0.560 | 0.608 | 0.477 | 0.863 |
| ijepa_regularizers_v2/ijepa_vith14_in1k_spread1 | 0.527 | 0.566 | 0.665 | 0.513 | 0.930 |
| ijepa_cross_context/ijepa_vith14_in1k_waterbirds_cross_a0.5 | 0.420 | 0.570 | 0.589 | 0.408 | 0.737 |
| ijepa_cross_context/ijepa_vith14_in1k_waterbirds_edit | 0.416 | 0.574 | 0.589 | 0.405 | 0.726 |
| ijepa_cross_context/ijepa_vith14_in1k_waterbirds_plain | 0.495 | 0.554 | 0.605 | 0.486 | 0.894 |
| ijepa_structural_pilot/ijepa_vith14_in1k_waterbirds_plain_brc0.1 | 0.498 | 0.554 | 0.607 | 0.489 | 0.899 |

## How to read it

- Image vector rows: what a mean-pool head sees. Removing the background moves the vector far, removing the bird moves it little, because the background covers most patches and the bird tokens already carry background. The ratio (bird removed / background removed) is the bird's share of the image vector.
- Token rows compare the same patches with and without the other region, so area cancels. A large 'bird tokens, background removed' shift means bird tokens carry background information through attention (flaw A); 'background tokens, bird removed' is the reverse.
- A fix that makes tokens local lowers both token rows; one that weights the bird raises the bird's share.

Skipped runs: 0.
