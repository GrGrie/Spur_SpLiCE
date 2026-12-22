# I-JEPA teacher spectrum on Spur-CIFAR10

2000 val images (equal per class); token spectrum from 256 images. Clean = CIFAR-10 pixels, pattern = the two-line Spur-CIFAR10 pattern of the split (independent of the class).

| teacher | panel | dim | eff. rank (image) | RankMe (image) | alpha-ReQ | top-1 share | eff. rank (token) |
|---|---|---:|---:|---:|---:|---:|---:|
| official_frozen | clean | 1280 | 96.079 | 330.902 | 3.2473 | 0.1096 | 150.632 |
| official_frozen | pattern | 1280 | 75.721 | 310.874 | 3.2405 | 0.1685 | 128.206 |
| continued_clean_ijepa_vith14_in1k_cifar_clean_job25951783 | clean | 1280 | 90.374 | 337.89 | 3.2694 | 0.1053 | 144.07 |
| continued_clean_ijepa_vith14_in1k_cifar_clean_job25951783 | pattern | 1280 | 74.997 | 315.182 | 3.2686 | 0.1386 | 117.945 |
| continued_spurious_ijepa_vith14_in1k_cifar_spurious_job25951784 | clean | 1280 | 82.529 | 323.229 | 3.2624 | 0.1128 | 130.971 |
| continued_spurious_ijepa_vith14_in1k_cifar_spurious_job25951784 | pattern | 1280 | 75.318 | 308.215 | 3.2804 | 0.1256 | 115.771 |
| continued_random_ijepa_vith14_in1k_cifar_random_job25957347 | clean | 1280 | 81.968 | 324.574 | 3.2678 | 0.1164 | 133.987 |
| continued_random_ijepa_vith14_in1k_cifar_random_job25957347 | pattern | 1280 | 74.475 | 310.749 | 3.283 | 0.1331 | 119.852 |

Effective rank: exp entropy of the normalized covariance eigenvalues (Roy and Vetterli). RankMe: exp entropy of the L1-normalized singular values (Garrido et al.). alpha-ReQ: power-law decay of the eigenvalues (higher = faster decay, fewer directions used).
