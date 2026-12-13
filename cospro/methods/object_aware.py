"""Label-free object-aware terms for continued I-JEPA pretraining (R1 reversed, R2 and R3 of the report).

Every term reads where the object is from I-JEPA's own target tokens: ``border_contrast`` scores a patch
by its cosine distance to the mean token of the image border (patch AUROC 0.86--0.95 against the CUB bird
masks in round 2). ``centre`` scores by distance to the image centre and is the ablation that tells
whether I-JEPA's own score matters. No class or spurious-attribute label enters.

``R2`` (object-aware target weighting, flaw B): each target patch of the I-JEPA loss is weighted by
``exp(temperature * score)``, normalized to mean 1 per image, so the object's share of the training
signal no longer follows its area.

``R3`` (background recombination, flaw C): the estimated background of an image is replaced by the
background of another image of the batch. On the composites the background no longer predicts the
object, so the I-JEPA loss stops rewarding the co-occurrence. ``replace="shared"`` swaps only patches that
are background in both images, so no second object is pasted in; it replaced about a third of each
composite in the first runs and left the background next to the object untouched. ``replace="all"``
swaps every patch outside the image's own object region, the full-strength form.

``spread`` (protection against the partial collapse R1 caused): the per-dimension spread of the layer-
normed context tokens may not fall below its value for the official checkpoint, and their mean squared
off-diagonal correlation may not rise above it. Both parts are zero at the start of training.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cospro.evaluation.jepa_diagnostics import border_contrast, centre_prior, top_fraction
from cospro.methods.context_invariance import dilate, swap_regions

SCORES = ("border_contrast", "centre")
REPLACE_MODES = ("shared", "all")
#: Short names of the scores in arm names.
SCORE_TAGS = {"border_contrast": "bc", "centre": "ctr"}


def object_scores(target_tokens: torch.Tensor, grid: int, kind: str) -> torch.Tensor:
    """Standardized foreground score per patch [batch, patches]; higher means more likely the object."""

    if kind == "border_contrast":
        return border_contrast(target_tokens, grid)
    if kind == "centre":
        return centre_prior(grid, len(target_tokens)).to(target_tokens.device)
    raise ValueError(f"score must be one of {SCORES}; got {kind!r}")


def object_weights(scores: torch.Tensor, temperature: float) -> torch.Tensor:
    """Patch weights ``exp(temperature * score)`` with mean 1 per image; temperature 0 gives uniform weights."""

    weights = torch.exp(temperature * scores.float().clamp(-5, 5))
    return weights / weights.mean(dim=1, keepdim=True)


def foreground_mask(scores: torch.Tensor, fraction: float, grid: int, margin: int) -> torch.Tensor:
    """The top ``fraction`` of patches by score, grown by ``margin`` patches, [batch, patches] boolean."""

    return dilate(top_fraction(scores, fraction), grid, margin)


def derangement(count: int, generator: torch.Generator) -> torch.Tensor:
    """A random permutation without fixed points: ``partner[i] != i`` for every ``i`` (``count`` >= 2)."""

    order = torch.randperm(count, generator=generator)
    partner = torch.empty_like(order)
    partner[order] = torch.roll(order, -1)
    return partner


def recombine(images: torch.Tensor, foreground: torch.Tensor, use: torch.Tensor, partner: torch.Tensor,
              patch_size: int, replace: str = "shared") -> tuple[torch.Tensor, torch.Tensor]:
    """``images`` whose background patches show ``images[partner]`` where ``use`` [batch] is set.

    ``shared``: a patch is replaced when it lies outside the foreground of both its own image and the
    partner's. ``all``: every patch outside the image's own foreground is replaced.
    Returns the composites and the replaced patches [batch, patches].
    """

    if replace not in REPLACE_MODES:
        raise ValueError(f"replace must be one of {REPLACE_MODES}; got {replace!r}")
    foreground, use, partner = foreground.to(images.device), use.to(images.device), partner.to(images.device)
    replaced = ~foreground & use[:, None]
    if replace == "shared":
        replaced = replaced & ~foreground[partner]
    return swap_regions(images, replaced, partner, patch_size), replaced


def _normed_sample(tokens: torch.Tensor, max_tokens: int) -> torch.Tensor:
    flat = F.layer_norm(tokens.float(), tokens.shape[-1:]).reshape(-1, tokens.shape[-1])
    if len(flat) > max_tokens:
        flat = flat[torch.randperm(len(flat), device=flat.device)[:max_tokens]]
    return flat


def _spread(flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dimension standard deviation and mean squared off-diagonal correlation of ``flat`` [n, dim]."""

    std = flat.std(dim=0)
    standardized = (flat - flat.mean(dim=0)) / std.clamp_min(1e-4)
    correlation = standardized.T @ standardized / (len(flat) - 1)
    dim = flat.shape[1]
    off_diagonal = (correlation.square().sum() - correlation.diagonal().square().sum()) / (dim * (dim - 1))
    return std, off_diagonal


@torch.no_grad()
def spread_reference(token_batches: list[torch.Tensor], max_tokens: int = 2048) -> dict[str, torch.Tensor]:
    """The spread of the official checkpoint's tokens, averaged over a few batches [batch, patches, dim]."""

    stds, off_diagonals = [], []
    for tokens in token_batches:
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            std, off_diagonal = _spread(_normed_sample(tokens, max_tokens))
        stds.append(std)
        off_diagonals.append(off_diagonal)
    return {"std": torch.stack(stds).mean(dim=0), "off_diagonal": torch.stack(off_diagonals).mean()}


def spread_loss(tokens: torch.Tensor, reference: dict[str, torch.Tensor],
                max_tokens: int = 2048) -> tuple[torch.Tensor, dict[str, float]]:
    """Hinge on lost spread: dimensions narrower than the reference and correlation above it.

    Returns the loss and its two parts for logging.
    """

    with torch.autocast(device_type=tokens.device.type, enabled=False):
        std, off_diagonal = _spread(_normed_sample(tokens, max_tokens))
        reference_std = reference["std"].to(std.device)
        variance = F.relu(1 - std / reference_std.clamp_min(1e-4)).mean()
        covariance = F.relu(off_diagonal / reference["off_diagonal"].to(std.device).clamp_min(1e-8) - 1)
    return variance + covariance, {"spread_variance": float(variance), "spread_covariance": float(covariance)}
