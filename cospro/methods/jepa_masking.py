"""I-JEPA context and target blocks with a configurable number of targets and a configurable placement.

The official I-JEPA collator draws four target blocks (15-20 % of the patches each, aspect 0.75-1.5) at random
positions and one context block (85-100 % of the patches, square) from which the targets are removed. This
module draws the same blocks with two knobs for the patching experiments:

``num_targets``  how many target blocks the predictor must fill in (official: 4).
``placement``    ``random``: every block at a uniformly random position (official).
                 ``center_edge``: block 0 is centred on the grid centre, block 1 touches a randomly chosen
                 image border at a random position along it, every further block is random. On
                 Spur-CIFAR10 the centre block always covers the crossing of the two spurious lines.

With ``placement="random"`` and four targets a draw consumes the generator exactly as
``cospro.evaluation.jepa_diagnostics.block_masks`` does, as long as the context keeps ``min_context``
patches on the first try. Otherwise the context block is redrawn (as the official collator does), and after
``CONTEXT_TRIES`` failures the targets are redrawn as well.
"""

from __future__ import annotations

import math

import torch

PLACEMENTS = ("random", "center_edge")
TARGET_SCALE = (0.15, 0.2)
TARGET_ASPECT = (0.75, 1.5)
CONTEXT_SCALE = (0.85, 1.0)
CONTEXT_TRIES = 20
DRAW_TRIES = 50
EDGES = ("top", "bottom", "left", "right")


def block_shape(grid: int, scale: tuple[float, float], aspect: tuple[float, float],
                generator: torch.Generator) -> tuple[int, int]:
    """Height and width in patches of one block, as the official collator samples them."""

    s = scale[0] + float(torch.rand(1, generator=generator)) * (scale[1] - scale[0])
    keep = int(grid * grid * s)
    log_low, log_high = math.log(aspect[0]), math.log(aspect[1])
    ratio = math.exp(log_low + float(torch.rand(1, generator=generator)) * (log_high - log_low))
    height = min(grid - 1, max(1, int(round(math.sqrt(keep * ratio)))))
    width = min(grid - 1, max(1, int(round(math.sqrt(keep / ratio)))))
    return height, width


def rectangle(grid: int, top: int, left: int, height: int, width: int) -> torch.Tensor:
    mask = torch.zeros(grid, grid, dtype=torch.bool)
    mask[top:top + height, left:left + width] = True
    return mask.flatten()


def random_block(grid: int, height: int, width: int, generator: torch.Generator) -> torch.Tensor:
    top = int(torch.randint(0, grid - height + 1, (1,), generator=generator))
    left = int(torch.randint(0, grid - width + 1, (1,), generator=generator))
    return rectangle(grid, top, left, height, width)


def center_block(grid: int, height: int, width: int) -> torch.Tensor:
    """A block centred on the grid centre; on an even grid it always covers at least one of the four
    central patches."""

    return rectangle(grid, (grid - height) // 2, (grid - width) // 2, height, width)


def edge_block(grid: int, height: int, width: int, generator: torch.Generator) -> tuple[torch.Tensor, str]:
    """A block flush with one image border, the border and the position along it drawn at random."""

    edge = EDGES[int(torch.randint(0, len(EDGES), (1,), generator=generator))]
    top = int(torch.randint(0, grid - height + 1, (1,), generator=generator))
    left = int(torch.randint(0, grid - width + 1, (1,), generator=generator))
    if edge == "top":
        top = 0
    elif edge == "bottom":
        top = grid - height
    elif edge == "left":
        left = 0
    else:
        left = grid - width
    return rectangle(grid, top, left, height, width), edge


def draw_targets(grid: int, generator: torch.Generator, num_targets: int, placement: str,
                 scale=TARGET_SCALE, aspect=TARGET_ASPECT) -> torch.Tensor:
    blocks = []
    for index in range(num_targets):
        height, width = block_shape(grid, scale, aspect, generator)
        if placement == "center_edge" and index == 0:
            blocks.append(center_block(grid, height, width))
        elif placement == "center_edge" and index == 1:
            blocks.append(edge_block(grid, height, width, generator)[0])
        else:
            blocks.append(random_block(grid, height, width, generator))
    return torch.stack(blocks)


def sample_block_masks(grid: int, generator: torch.Generator, num_targets: int = 4, placement: str = "random",
                       target_scale=TARGET_SCALE, target_aspect=TARGET_ASPECT, context_scale=CONTEXT_SCALE,
                       min_context: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """``num_targets`` target blocks [num_targets, patches] and the context [patches] of one image."""

    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}; got {placement!r}")
    if num_targets < 1 or (placement == "center_edge" and num_targets < 2):
        raise ValueError("num_targets must be at least 1 (2 with placement center_edge).")
    for _ in range(DRAW_TRIES):
        targets = draw_targets(grid, generator, num_targets, placement, target_scale, target_aspect)
        hidden = targets.any(dim=0)
        for _ in range(CONTEXT_TRIES):
            height, width = block_shape(grid, context_scale, (1.0, 1.0), generator)
            context = random_block(grid, height, width, generator) & ~hidden
            if int(context.sum()) >= min_context:
                return targets, context
    raise RuntimeError(f"no context with {min_context} patches left by {num_targets} targets on a {grid}x{grid} grid; "
                       "lower num_targets or target_scale.")


def batch_masks(batch: int, grid: int, generator: torch.Generator, **options) -> dict[str, torch.Tensor]:
    """Masks of a batch: ``targets`` [num_targets, batch, patches] and ``context`` [batch, patches]."""

    draws = [sample_block_masks(grid, generator, **options) for _ in range(batch)]
    return {"targets": torch.stack([draw[0] for draw in draws], dim=1),
            "context": torch.stack([draw[1] for draw in draws])}


def mask_summary(masks: dict[str, torch.Tensor]) -> dict[str, float]:
    """Mean share of the patches in the context, in the union of the targets, and per target block."""

    targets, context = masks["targets"].float(), masks["context"].float()
    return {"context_share": float(context.mean()), "target_union_share": float(masks["targets"].any(0).float().mean()),
            "target_block_share": float(targets.mean())}
