"""Measurements that locate where a frozen I-JEPA picks up a spurious background.

Each function serves one hypothesis of ``cospro.cli.ijepa_spurious_diagnostics``:

* dilution: mean pooling weighs every patch alike, so a small bird is outvoted by a large background
  (``weighted_pool``, ``region_evidence``, ``binned_error``);
* mixing: the last-layer tokens of the bird carry the background and the other way round
  (``attention_mixing``, ``layer_tokens``);
* predictor prior: I-JEPA learns to predict a region from its surroundings, so its world model stores
  which bird goes with which background (``block_masks``, ``smooth_l1``, ``auroc``);
* signal share: the targets I-JEPA samples fall on the background in proportion to its area.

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


def binned_error(errors: torch.Tensor, values: torch.Tensor, bins: int = 4) -> list[dict]:
    """Error rate in quantile bins of ``values``, lowest bin first."""

    if len(values) == 0:
        return []
    edges = torch.quantile(values.double(), torch.linspace(0, 1, bins + 1, dtype=torch.float64))
    result = []
    for index in range(bins):
        low, high = float(edges[index]), float(edges[index + 1])
        inside = (values >= low) & ((values <= high) if index == bins - 1 else (values < high))
        result.append({"low": round(low, 4), "high": round(high, 4), "images": int(inside.sum()),
                       "error": round(100 * float(errors[inside].float().mean()) if inside.any() else math.nan, 2)})
    return result


@torch.no_grad()
def attention_mixing(encoder: IJEPAEncoder, images: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
    """Per block and image: how much bird queries attend to the background and the other way round.

    Returns [blocks, images, 4]: attention mass from bird queries to background keys, from background
    queries to bird keys, and the background and bird area shares that uniform attention would give.
    Attention is averaged over heads. Images without bird or background patches give NaN.
    """

    bird, background = bird_patches(share).to(images.device), background_patches(share).to(images.device)
    x = encoder.patch_embed(images) + encoder.pos_embed
    stats = []
    for block in encoder.blocks:
        hidden = block.norm1(x)
        batch, tokens, dim = hidden.shape
        heads = block.attn.num_heads
        qkv = block.attn.qkv(hidden).reshape(batch, tokens, 3, heads, dim // heads).permute(2, 0, 3, 1, 4)
        weights = ((qkv[0] @ qkv[1].transpose(-2, -1)).float() * (dim // heads) ** -0.5).softmax(dim=-1)
        output = (weights.to(qkv[2].dtype) @ qkv[2]).transpose(1, 2).reshape(batch, tokens, dim)
        x = x + block.attn.proj(output)
        x = x + block.mlp(block.norm2(x))
        mean = weights.mean(dim=1)  # [batch, queries, keys]

        def mass(queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
            to_keys = (mean * keys[:, None, :].float()).sum(dim=-1)
            count = queries.sum(dim=1).clamp_min(1)
            value = (to_keys * queries.float()).sum(dim=1) / count
            return torch.where(queries.any(dim=1) & keys.any(dim=1), value, torch.full_like(value, math.nan))

        stats.append(torch.stack([mass(bird, background), mass(background, bird),
                                  background.float().mean(dim=1), bird.float().mean(dim=1)], dim=1).cpu())
    return torch.stack(stats)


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
