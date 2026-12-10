"""Measurements that locate where a frozen I-JEPA picks up a spurious background.

Each function serves one hypothesis of ``cospro.cli.ijepa_spurious_diagnostics``:

* dilution: mean pooling weighs every patch alike, so a small bird is outvoted by a large background
  (``weighted_pool``, ``region_evidence``, ``binned_error``);
* mixing: the last-layer tokens of the bird carry the background and the other way round
  (``attention_mixing``, ``layer_tokens``);
* predictor prior: I-JEPA learns to predict a region from its surroundings, so its world model stores
  which bird goes with which background (``block_masks``, ``smooth_l1``, ``auroc``);
* signal share: the targets I-JEPA samples fall on the background in proportion to its area;
* round 2 (``cospro.cli.ijepa_diagnostics_round2``): label-free foreground scores (``border_contrast``,
  ``pca_foreground``, ``surprise_map``, with ``centre_prior`` as control) and attention maps of single
  query patches (``attention_rows``).

Masks enter as the bird share of every patch, [images, patches] in [0, 1]. Functions read no label;
the CLI groups their outputs by the hidden groups afterwards.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from cospro.models.ijepa import IJEPAEncoder

#: A patch counts as bird when at least this share of it is bird, and as background when none of it is.
BIRD_SHARE = 0.5


def bird_patches(share: torch.Tensor) -> torch.Tensor:
    return share >= BIRD_SHARE


def background_patches(share: torch.Tensor) -> torch.Tensor:
    return share <= 0.0


@torch.no_grad()
def layer_tokens(encoder: IJEPAEncoder, images: torch.Tensor, layers: list[int],
                 keep: torch.Tensor | None = None) -> dict[int, torch.Tensor]:
    """Patch tokens after each block in ``layers`` (1-based), float32.

    The last block's tokens pass the encoder's final norm, as the probe of the project reads them;
    earlier blocks pass a parameter-free layer norm so that their scales compare.
    """

    depth = len(encoder.blocks)
    x = encoder.patch_embed(images) + encoder.pos_embed
    mask = None if keep is None else keep[:, None, None, :].to(x.device)
    result = {}
    for index, block in enumerate(encoder.blocks, start=1):
        x = block(x, mask)
        if index in layers:
            result[index] = (encoder.norm(x) if index == depth else F.layer_norm(x, x.shape[-1:])).float()
    return result


def weighted_pool(tokens: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted mean of ``tokens`` [batch, patches, dim] with ``weights`` [batch, patches]; plain mean when all are 0."""

    weights = weights.to(tokens.device, tokens.dtype)
    total = weights.sum(dim=1, keepdim=True)
    uniform = torch.full_like(weights, 1.0 / weights.shape[1])
    weights = torch.where(total > 0, weights / total.clamp_min(1e-12), uniform)
    return torch.einsum("bp,bpd->bd", weights, tokens)


def region_evidence(direction: torch.Tensor, bird_pool: torch.Tensor, background_pool: torch.Tensor,
                    area: torch.Tensor, sign: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The probe margin's share from bird patches and from the rest, signed towards the true class.

    A mean-pool probe's margin is ``direction . (mean(tokens) - centre) + bias``. The mean splits into
    ``area * bird_pool + (1 - area) * background_pool`` when the pools weigh patches by bird share and by
    its complement. With both pools centred by the caller, the two terms below add up to the margin
    without the bias.
    """

    area = area.to(bird_pool.dtype)
    bird = area * (bird_pool @ direction)
    rest = (1 - area) * (background_pool @ direction)
    return bird * sign, rest * sign


def area_edges(values: torch.Tensor, bins: int = 4) -> torch.Tensor:
    """Quantile edges that split ``values`` into ``bins`` equal-count bins."""

    return torch.quantile(values.double(), torch.linspace(0, 1, bins + 1, dtype=torch.float64))


def binned_error(errors: torch.Tensor, values: torch.Tensor, bins: int = 4,
                 edges: torch.Tensor | None = None) -> list[dict]:
    """Error rate in bins of ``values``, lowest bin first: quantile bins, or the given ``edges``."""

    if len(values) == 0:
        return []
    edges = area_edges(values, bins) if edges is None else edges
    bins = len(edges) - 1
    result = []
    for index in range(bins):
        low, high = float(edges[index]), float(edges[index + 1])
        inside = (values >= low) & ((values <= high) if index == bins - 1 else (values < high))
        result.append({"low": round(low, 4), "high": round(high, 4), "images": int(inside.sum()),
                       "error": round(100 * float(errors[inside].float().mean()) if inside.any() else math.nan, 2)})
    return result


@torch.no_grad()
def attention_weights(encoder: IJEPAEncoder, images: torch.Tensor):
    """Yield (block, head-mean attention [batch, queries, keys]) while running the encoder forward."""

    x = encoder.patch_embed(images) + encoder.pos_embed
    for index, block in enumerate(encoder.blocks, start=1):
        hidden = block.norm1(x)
        batch, tokens, dim = hidden.shape
        heads = block.attn.num_heads
        qkv = block.attn.qkv(hidden).reshape(batch, tokens, 3, heads, dim // heads).permute(2, 0, 3, 1, 4)
        weights = ((qkv[0] @ qkv[1].transpose(-2, -1)).float() * (dim // heads) ** -0.5).softmax(dim=-1)
        output = (weights.to(qkv[2].dtype) @ qkv[2]).transpose(1, 2).reshape(batch, tokens, dim)
        x = x + block.attn.proj(output)
        x = x + block.mlp(block.norm2(x))
        yield index, weights.mean(dim=1)


@torch.no_grad()
def attention_mixing(encoder: IJEPAEncoder, images: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
    """Per block and image: how much bird queries attend to the background and the other way round.

    Returns [blocks, images, 4]: attention mass from bird queries to background keys, from background
    queries to bird keys, and the background and bird area shares that uniform attention would give.
    Attention is averaged over heads. Images without bird or background patches give NaN.
    """

    bird, background = bird_patches(share).to(images.device), background_patches(share).to(images.device)

    def mass(mean: torch.Tensor, queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        to_keys = (mean * keys[:, None, :].float()).sum(dim=-1)
        count = queries.sum(dim=1).clamp_min(1)
        value = (to_keys * queries.float()).sum(dim=1) / count
        return torch.where(queries.any(dim=1) & keys.any(dim=1), value, torch.full_like(value, math.nan))

    stats = [torch.stack([mass(mean, bird, background), mass(mean, background, bird),
                          background.float().mean(dim=1), bird.float().mean(dim=1)], dim=1).cpu()
             for _, mean in attention_weights(encoder, images)]
    return torch.stack(stats)


@torch.no_grad()
def attention_rows(encoder: IJEPAEncoder, images: torch.Tensor, queries: torch.Tensor,
                   blocks: list[int]) -> torch.Tensor:
    """Head-mean attention of chosen query patches [batch, queries], as [batch, len(blocks), queries, keys]."""

    rows = []
    for index, mean in attention_weights(encoder, images):
        if index in blocks:
            gathered = torch.gather(mean, 1, queries[:, :, None].to(mean.device).expand(-1, -1, mean.shape[-1]))
            rows.append(gathered.float().cpu())
        if index >= max(blocks):
            break
    return torch.stack(rows, dim=1)


def block_masks(grid: int, generator: torch.Generator, targets: int = 4, target_scale=(0.15, 0.2),
                target_aspect=(0.75, 1.5), context_scale=(0.85, 1.0)) -> tuple[torch.Tensor, torch.Tensor]:
    """One draw of the official I-JEPA masks: ``targets`` blocks [targets, patches] and the context [patches].

    Block sizes follow ``MaskCollator`` of ``facebookresearch/ijepa`` with its ImageNet defaults; the
    context is a square block of 85 to 100 percent of the image without the target blocks.
    """

    def block(scale, aspect) -> torch.Tensor:
        s = scale[0] + float(torch.rand(1, generator=generator)) * (scale[1] - scale[0])
        keep = int(grid * grid * s)
        log_low, log_high = math.log(aspect[0]), math.log(aspect[1])
        ratio = math.exp(log_low + float(torch.rand(1, generator=generator)) * (log_high - log_low))
        height = min(grid - 1, max(1, int(round(math.sqrt(keep * ratio)))))
        width = min(grid - 1, max(1, int(round(math.sqrt(keep / ratio)))))
        top = int(torch.randint(0, grid - height + 1, (1,), generator=generator))
        left = int(torch.randint(0, grid - width + 1, (1,), generator=generator))
        mask = torch.zeros(grid, grid, dtype=torch.bool)
        mask[top:top + height, left:left + width] = True
        return mask.flatten()

    target_masks = torch.stack([block(target_scale, target_aspect) for _ in range(targets)])
    context = block(context_scale, (1.0, 1.0)) & ~target_masks.any(dim=0)
    return target_masks, context


def smooth_l1(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The I-JEPA loss per patch: smooth L1 between prediction and layer-normed target, mean over features."""

    target = F.layer_norm(target.float(), target.shape[-1:])
    return F.smooth_l1_loss(predicted.float(), target, reduction="none").mean(dim=-1)


def auroc(scores: torch.Tensor, positive: torch.Tensor) -> float:
    """Probability that a positive scores above a negative (ties count half); NaN without both kinds."""

    scores, positive = scores.double(), positive.bool()
    if positive.all() or not positive.any():
        return math.nan
    order = scores.argsort()
    ranks = torch.empty_like(scores)
    sorted_scores = scores[order]
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and sorted_scores[end + 1] == sorted_scores[position]:
            end += 1
        ranks[order[position:end + 1]] = (position + end) / 2.0 + 1
        position = end + 1
    count_positive = float(positive.sum())
    count_negative = float((~positive).sum())
    return float((ranks[positive].sum() - count_positive * (count_positive + 1) / 2) / (count_positive * count_negative))


# Round 2: where the object is without labels, and what the encoder does when the rest is removed.


def border_patches(grid: int) -> torch.Tensor:
    """The outermost ring of a ``grid`` x ``grid`` patch layout, flattened."""

    ring = torch.zeros(grid, grid, dtype=torch.bool)
    ring[0, :], ring[-1, :], ring[:, 0], ring[:, -1] = True, True, True, True
    return ring.flatten()


def standardize(scores: torch.Tensor) -> torch.Tensor:
    """Zero mean and unit variance per image (row)."""

    scores = scores.float()
    return (scores - scores.mean(dim=1, keepdim=True)) / scores.std(dim=1, keepdim=True).clamp_min(1e-6)


def border_contrast(tokens: torch.Tensor, grid: int) -> torch.Tensor:
    """Foreground score per patch: cosine distance of a token to the mean token of the image border.

    Label-free: it assumes only that the object rarely fills the image border.
    """

    border = border_patches(grid).to(tokens.device)
    reference = F.normalize(tokens[:, border].float().mean(dim=1), dim=-1)
    similarity = F.normalize(tokens.float(), dim=-1) @ reference[:, :, None]
    return standardize(1 - similarity[..., 0])


def pca_foreground(tokens: torch.Tensor, grid: int) -> torch.Tensor:
    """Foreground score per patch: the first principal component of the image's own tokens.

    The sign is chosen so that border patches score low, the same label-free border prior.
    """

    centred = tokens.float() - tokens.float().mean(dim=1, keepdim=True)
    gram = centred @ centred.transpose(1, 2)  # [batch, patches, patches]
    _, vectors = torch.linalg.eigh(gram.double())
    score = vectors[:, :, -1].float()
    border = border_patches(grid).to(tokens.device)
    flip = score[:, border].mean(dim=1) > score[:, ~border].mean(dim=1)
    return standardize(torch.where(flip[:, None], -score, score))


def centre_prior(grid: int, batch: int) -> torch.Tensor:
    """A control score that knows only that objects sit near the image centre."""

    coordinates = torch.arange(grid, dtype=torch.float32) - (grid - 1) / 2
    distance = (coordinates[:, None] ** 2 + coordinates[None, :] ** 2).sqrt().flatten()
    return standardize(-distance[None].expand(batch, -1))


def top_fraction(scores: torch.Tensor, fraction: float) -> torch.Tensor:
    """The ``fraction`` of patches with the highest score in every image, as a boolean mask."""

    count = max(1, int(round(fraction * scores.shape[1])))
    top = scores.topk(count, dim=1).indices
    return torch.zeros(scores.shape, dtype=torch.bool, device=scores.device).scatter_(1, top, True)


def mask_iou(predicted: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Intersection over union per image; NaN without any truth patch."""

    inter = (predicted & truth).sum(dim=1).float()
    union = (predicted | truth).sum(dim=1).float()
    return torch.where(truth.any(dim=1), inter / union.clamp_min(1), torch.full_like(inter, math.nan))


def patch_auroc(scores: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor,
                chunk: int = 64) -> torch.Tensor:
    """Per image: probability that a positive patch outscores a negative one (ties half).

    NaN where an image lacks positive or negative patches.
    """

    results = []
    for start in range(0, len(scores), chunk):
        s = scores[start:start + chunk].float()
        pos, neg = positive[start:start + chunk], negative[start:start + chunk]
        greater = (s[:, :, None] > s[:, None, :]).float() + 0.5 * (s[:, :, None] == s[:, None, :]).float()
        pairs = (pos[:, :, None] & neg[:, None, :]).float()
        count = pairs.sum(dim=(1, 2))
        value = (greater * pairs).sum(dim=(1, 2)) / count.clamp_min(1)
        results.append(torch.where(count > 0, value, torch.full_like(value, math.nan)))
    return torch.cat(results)


@torch.no_grad()
def surprise_map(context_encoder: IJEPAEncoder, predictor, images: torch.Tensor, target_tokens: torch.Tensor,
                 generator: torch.Generator, draws: int) -> torch.Tensor:
    """Per patch the mean I-JEPA loss over the official mask draws that made it a target, [batch, patches].

    Patches that no draw targets get NaN.
    """

    grid = int(round(target_tokens.shape[1] ** 0.5))
    total = torch.zeros(target_tokens.shape[:2], device=target_tokens.device)
    count = torch.zeros_like(total)
    for _ in range(draws):
        masks = [block_masks(grid, generator) for _ in range(len(images))]
        blocks = torch.stack([mask[0] for mask in masks], dim=1).to(images.device)
        context = torch.stack([mask[1] for mask in masks]).to(images.device)
        context_tokens = context_encoder.patch_tokens(images, context)
        for targets in blocks:
            loss = smooth_l1(predictor(context_tokens, context, targets), target_tokens)
            total += loss * targets
            count += targets.float()
    return torch.where(count > 0, total / count.clamp_min(1), torch.full_like(total, math.nan))


def pca_whiten(train: torch.Tensor, *others: torch.Tensor, shrinkage: float = 0.1) -> list[torch.Tensor]:
    """``train`` and ``others`` [samples, dim] whitened with the principal axes of ``train``.

    Every direction of ``train`` gets unit variance, so a large spurious feature spread over many
    correlated dimensions loses its advantage of scale in an L2-regularized probe. Eigenvalues are floored
    at ``shrinkage`` times their mean, which keeps noise directions from being blown up. Label-free.
    """

    x = train.double()
    mean = x.mean(dim=0)
    centred = x - mean
    covariance = centred.T @ centred / max(1, len(x) - 1)
    values, vectors = torch.linalg.eigh(covariance)
    values = values.clamp_min(0)
    transform = vectors / torch.sqrt(values + shrinkage * values.mean()).clamp_min(1e-12)
    return [((tensor.double() - mean) @ transform).float() for tensor in (train, *others)]
