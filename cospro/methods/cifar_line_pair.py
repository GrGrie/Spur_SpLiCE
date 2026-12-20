"""Matched clean and spurious I-JEPA training on CIFAR-10: shared pieces of the two arms and of their comparison.

The two arms read the same CIFAR-10 images of the Spur-CIFAR10 ``train`` split in the same order, with the
same crops, flips and I-JEPA masks. The spurious arm draws the Spur-CIFAR10 two-line pattern (a vertical line
in three channels and a horizontal line in the red channel, Nagarajan et al.) on each image; its "colour" is
the pattern index from the dataset's metadata, the class pattern on 95 % of training images. The clean arm
reads the same pixels without it. The random arm draws the pattern with an index drawn uniformly per image from
``numpy.random.RandomState(RANDOM_OVERLAY_SEED)``, without reading the class, so it sees lines as often as
the spurious arm while the colour carries no class information. Every overlay is fixed before training
(the spurious one by ``numpy.random.RandomState(spurious_seed)`` when the dataset is built), so it draws
nothing from the training generators.

Randomness of one run, one generator per purpose:

``loader``  ``torch.Generator(seed)``: the shuffled order of every epoch.
``crops``   ``torch.Generator(seed + CROP_SEED_OFFSET)``: RandomResizedCrop boxes and flips, drawn in the
            main process for every batch, so neither worker count nor overlay can change them.
``masks``   ``torch.Generator(seed)``: the official I-JEPA context and target blocks.

The training loader yields only the 32-pixel image and its position in the split; the class label, line
colour and group never reach the training step.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Callable

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode

from cospro.data.spur_cifar10 import line_span

STUDY = "ijepa_cifar_line_pair"
OVERLAYS = ("clean", "spurious", "random")
CROP_SEED_OFFSET = 1
#: Seed of the class-independent line colours of the random arm.
RANDOM_OVERLAY_SEED = 2027
#: Seed of the line colours of the evaluation panel and of the probe halves; fixed for every comparison.
PANEL_COLOR_SEED = 2026
PROBE_SPLIT_SEED = 0
#: RandomResizedCrop aspect range, as torchvision and the Waterbirds plain arm.
CROP_RATIO = (3 / 4, 4 / 3)


def arm_name(model: str, overlay: str) -> str:
    if overlay not in OVERLAYS:
        raise ValueError(f"overlay must be one of {OVERLAYS}; got {overlay!r}")
    return f"{model}_cifar_{overlay}"


def line_rows(line_width: int, height: int = 32) -> tuple[int, int]:
    """First and last image row of the horizontal Spur-CIFAR10 line; the vertical line covers the same
    span of columns (``SpurCIFAR10Dataset.render``)."""

    return line_span(line_width, height)


def digest_array(*arrays: Any) -> str:
    """SHA-256 of the int64 bytes of the given arrays, in order."""

    hasher = hashlib.sha256()
    for array in arrays:
        if isinstance(array, torch.Tensor):
            array = array.detach().cpu().numpy()
        hasher.update(np.ascontiguousarray(np.asarray(array, dtype=np.int64)).tobytes())
    return hasher.hexdigest()


def digest_json(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def training_overlay(dataset, ids: np.ndarray, overlay: str) -> np.ndarray | None:
    """Line colour per training image: the dataset's metadata (spurious), uniform draws independent of the
    class (random) or None (clean)."""

    if overlay == "clean":
        return None
    if overlay == "spurious":
        return dataset.metadata_array[torch.as_tensor(ids), 0].numpy().astype(np.int64)
    if overlay == "random":
        num_colors = len(dataset.line_colors)
        return np.random.RandomState(RANDOM_OVERLAY_SEED).randint(0, num_colors, size=len(ids)).astype(np.int64)
    raise ValueError(f"overlay must be one of {OVERLAYS}; got {overlay!r}")


class OverlayImages(Dataset):
    """Training images of one arm as uint8 tensors [3, 32, 32] with their position in the split.

    ``render(index, colour)`` is ``SpurCIFAR10Dataset.render``: the CIFAR-10 pixels with a line of colour
    index ``colour`` or, for ``None``, without a line. Labels and metadata are never read here.
    """

    def __init__(self, render: Callable[[int, int | None], Any], ids: np.ndarray, colors: np.ndarray | None) -> None:
        if colors is not None and len(colors) != len(ids):
            raise ValueError("one line colour per training image")
        self.render, self.ids, self.colors = render, np.asarray(ids, dtype=np.int64), colors

    def __len__(self) -> int:
        return len(self.ids)

    def image(self, position: int, with_line: bool = True) -> torch.Tensor:
        color = None if self.colors is None or not with_line else int(self.colors[position])
        pixels = np.asarray(self.render(int(self.ids[position]), color).convert("RGB"), dtype=np.uint8)
        return torch.from_numpy(pixels.copy()).permute(2, 0, 1).contiguous()

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int]:
        return self.image(position), position


def sample_crop(height: int, width: int, scale: tuple[float, float], generator: torch.Generator,
                ratio: tuple[float, float] = CROP_RATIO) -> tuple[int, int, int, int]:
    """``transforms.RandomResizedCrop.get_params`` with an explicit generator: top, left, height, width."""

    area = height * width
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target_area = area * (scale[0] + float(torch.rand(1, generator=generator)) * (scale[1] - scale[0]))
        aspect = math.exp(log_ratio[0] + float(torch.rand(1, generator=generator)) * (log_ratio[1] - log_ratio[0]))
        w = int(round(math.sqrt(target_area * aspect)))
        h = int(round(math.sqrt(target_area / aspect)))
        if 0 < w <= width and 0 < h <= height:
            top = int(torch.randint(0, height - h + 1, (1,), generator=generator))
            left = int(torch.randint(0, width - w + 1, (1,), generator=generator))
            return top, left, h, w
    in_ratio = width / height
    if in_ratio < min(ratio):
        w, h = width, int(round(width / min(ratio)))
    elif in_ratio > max(ratio):
        h, w = height, int(round(height * max(ratio)))
    else:
        w, h = width, height
    return (height - h) // 2, (width - w) // 2, h, w


def sample_views(batch: int, height: int, width: int, scale: tuple[float, float],
                 generator: torch.Generator) -> torch.Tensor:
    """Crop box and horizontal flip of every image of a batch: int64 [batch, 5] (top, left, h, w, flip)."""

    rows = []
    for _ in range(batch):
        top, left, h, w = sample_crop(height, width, scale, generator)
        flip = int(float(torch.rand(1, generator=generator)) < 0.5)
        rows.append((top, left, h, w, flip))
    return torch.tensor(rows, dtype=torch.int64)


def apply_views(images: torch.Tensor, views: torch.Tensor, size: int, mean, std) -> torch.Tensor:
    """Crop, resize (PIL bilinear, as ``RandomResizedCrop``), flip and normalize uint8 images [B, 3, H, W]."""

    out = []
    for image, (top, left, h, w, flip) in zip(images, views.tolist()):
        picture = TF.to_pil_image(image)
        picture = TF.resized_crop(picture, top, left, h, w, [size, size], interpolation=InterpolationMode.BILINEAR)
        if flip:
            picture = TF.hflip(picture)
        out.append(TF.normalize(TF.to_tensor(picture), mean, std))
    return torch.stack(out)


def line_in_view(views: torch.Tensor, rows: tuple[int, int], cols: tuple[int, int] | None = None) -> torch.Tensor:
    """Whether each crop box covers at least one row of the horizontal line or, with ``cols``, one column of
    the vertical line: bool [batch]."""

    top, left, height, width = views[:, 0], views[:, 1], views[:, 2], views[:, 3]
    covers = (top <= rows[1]) & (top + height - 1 >= rows[0])
    if cols is not None:
        covers = covers | ((left <= cols[1]) & (left + width - 1 >= cols[0]))
    return covers


# --------------------------------------------------------------------------- evaluation panel


def select_eval_ids(ids: np.ndarray, labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """Held-out image IDs in ascending order: all of them, or ``per_class`` drawn per class with ``seed``."""

    ids, labels = np.asarray(ids, dtype=np.int64), np.asarray(labels, dtype=np.int64)
    if per_class <= 0:
        return np.sort(ids)
    rng = np.random.RandomState(seed)
    chosen = []
    for label in np.unique(labels):
        members = np.sort(ids[labels == label])
        if len(members) < per_class:
            raise ValueError(f"class {label} has {len(members)} held-out images, fewer than {per_class}")
        chosen.append(rng.choice(members, size=per_class, replace=False))
    return np.sort(np.concatenate(chosen))


def balanced_line_colors(labels: np.ndarray, num_colors: int, seed: int = PANEL_COLOR_SEED) -> np.ndarray:
    """A line colour per image, independent of its class: within every class each colour occurs
    ``n_class // num_colors`` or one more times, in a random order drawn from ``seed``."""

    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.RandomState(seed)
    colors = np.empty(len(labels), dtype=np.int64)
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        cycle = np.arange(len(rows)) % num_colors
        rng.shuffle(cycle)
        colors[rows] = cycle
    return colors


def probe_halves(labels: np.ndarray, colors: np.ndarray, seed: int = PROBE_SPLIT_SEED) -> np.ndarray:
    """Disjoint fit/evaluation halves of the panel: True rows fit, False rows are scored.

    Stratified by (class, line colour) so both halves keep the balanced design.
    """

    labels, colors = np.asarray(labels, dtype=np.int64), np.asarray(colors, dtype=np.int64)
    rng = np.random.RandomState(seed)
    fit = np.zeros(len(labels), dtype=bool)
    cells = labels * (int(colors.max()) + 1) + colors
    for cell in np.unique(cells):
        rows = rng.permutation(np.flatnonzero(cells == cell))
        fit[rows[: (len(rows) + 1) // 2]] = True
    return fit


def contingency(labels: np.ndarray, colors: np.ndarray, num_classes: int, num_colors: int) -> list[list[int]]:
    table = np.zeros((num_classes, num_colors), dtype=np.int64)
    np.add.at(table, (np.asarray(labels), np.asarray(colors)), 1)
    return table.tolist()
