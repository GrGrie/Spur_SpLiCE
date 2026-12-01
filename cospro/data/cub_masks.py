"""Bird masks of Waterbirds images from the CUB-200-2011 segmentations.

Waterbirds pastes each CUB bird with its CUB segmentation onto a Places background resized to the CUB
image, so ``segmentations/<img_filename>.png`` of CUB marks the bird pixels of the Waterbirds image of
the same name. The masks serve diagnostics only; no method reads them.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SEGMENTATIONS_URL = "https://data.caltech.edu/records/w9d68-gec53/files/segmentations.tgz?download=1"


def ensure_segmentations(root: Path) -> Path:
    """The ``segmentations`` folder under ``root``, downloaded and unpacked once when missing."""

    folder = root / "segmentations"
    if folder.is_dir():
        return folder
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "segmentations.tgz"
    if not archive.exists():
        print(f"[INFO] Downloading CUB segmentations from {SEGMENTATIONS_URL} to {archive}", flush=True)
        partial = archive.with_suffix(".tgz.partial")
        torch.hub.download_url_to_file(SEGMENTATIONS_URL, str(partial), progress=False)
        partial.replace(archive)
    with tarfile.open(archive) as bundle:
        try:
            bundle.extractall(root, filter="data")
        except TypeError:  # Python without extraction filters: keep only plain members inside root
            members = [member for member in bundle.getmembers()
                       if (member.isfile() or member.isdir()) and not Path(member.name).is_absolute()
                       and ".." not in Path(member.name).parts]
            bundle.extractall(root, members=members)
    if not folder.is_dir():
        raise FileNotFoundError(f"{archive} unpacked without a 'segmentations' folder under {root}.")
    return folder


def patch_foreground(mask: np.ndarray, image_size: int, grid: int) -> torch.Tensor:
    """Bird share of every patch [grid * grid] after the evaluation resize to ``image_size`` squared."""

    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    resized = F.interpolate(tensor, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return F.adaptive_avg_pool2d(resized, grid).flatten()


def load_masks(folder: Path, filenames: list[str], image_size: int, grid: int,
               threshold: float = 0.5) -> tuple[torch.Tensor, int]:
    """Bird share per patch [images, grid * grid] in ``filenames`` order and the number of missing masks.

    CUB stores soft masks from several annotators in [0, 255]; a pixel counts as bird above ``threshold``.
    A missing mask gives an all-zero row, which the caller excludes.
    """

    rows, missing = [], 0
    for name in filenames:
        path = folder / Path(name).with_suffix(".png")
        if not path.exists():
            rows.append(torch.zeros(grid * grid))
            missing += 1
            continue
        mask = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        rows.append(patch_foreground(mask > threshold, image_size, grid))
    return torch.stack(rows), missing
