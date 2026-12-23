"""Continued I-JEPA pretraining with a context-invariance regularizer (R1 of the I-JEPA diagnostics report).

The official checkpoint holds a context encoder, an EMA target encoder and a predictor. Continued
pretraining trains the last ``trainable_blocks`` blocks and the final norm of the context encoder together
with the predictor on the I-JEPA loss; the target encoder follows the trained blocks by EMA. The earlier
blocks of both encoders stay at their official values.

R1 adds a term that asks a token to describe its own patch. A random block region R of each image is
replaced by the same region of another image of the batch, and every token outside R (and outside a margin
of ``margin`` patches around R) should stay what the teacher computes on the original image:

    L_inv = mean over j outside R of smooth_l1(LN(f_theta(x_swapped)_j), sg LN(teacher(x)_j))

The teacher is the EMA target encoder (``teacher="target"``), as in the report, or the context encoder
itself without gradient (``teacher="self"``), which measures only the change the swap causes. LN is a
parameter-free layer norm, the space of I-JEPA's own prediction targets. No label of any kind enters.

Two ways to take R away (``mode``):

``swap``  R shows the same region of another image of the batch. The pasted region has hard edges, so an
          encoder can satisfy the loss by recognising pasted patches and ignoring them.
``drop``  R is removed: an attention key mask hides its patches from every block, as the I-JEPA context
          encoder sees a masked image and as round 2 isolates the bird. No pixel of R reaches any token, so
          there is no seam to detect and the boundary patches hold only their own pixels; the default
          margin is therefore 0.

Both modes ran and partly collapse the tokens (effective rank 155 to 62): shown the image without R, the
encoder must reproduce its full-image tokens, so it learns to guess R and drops directions that depend on
distant content. ``reverse_invariance_loss`` turns the direction around. The context encoder sees the full
image and its tokens outside R must match the teacher's tokens of the image without R:

    L_inv<- = mean over j outside R of smooth_l1(LN(f_theta(x)_j), sg LN(teacher(x without R)_j))

The student gets closer only by ignoring R, and guessing R earns nothing. ``cospro.methods.object_aware``
holds the term against collapse that goes with it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from cospro.evaluation.jepa_diagnostics import block_masks, smooth_l1
from cospro.methods.jepa_masking import sample_block_masks
from cospro.models.ijepa import IJEPAEncoder, IJEPAPredictor

TEACHERS = ("target", "self")
MODES = ("swap", "drop")
#: Patches around R the invariance loss leaves free, per mode: a swap's seam touches its neighbours.
DEFAULT_MARGIN = {"swap": 1, "drop": 0}


def swap_regions(images: torch.Tensor, region: torch.Tensor, partner: torch.Tensor, patch_size: int) -> torch.Tensor:
    """``images`` with the patches in ``region`` [batch, patches] taken from ``images[partner]``."""

    batch, _, height, width = images.shape
    grid_h, grid_w = height // patch_size, width // patch_size
    pixels = region.view(batch, 1, grid_h, grid_w).float()
    pixels = F.interpolate(pixels, scale_factor=patch_size, mode="nearest").to(images.dtype)
    return images * (1 - pixels) + images[partner] * pixels


def dilate(region: torch.Tensor, grid: int, margin: int) -> torch.Tensor:
    """``region`` [batch, patches] grown by ``margin`` patches in every direction (square neighbourhood)."""

    if margin <= 0:
        return region
    square = region.view(-1, 1, grid, grid).float()
    grown = F.max_pool2d(square, kernel_size=2 * margin + 1, stride=1, padding=margin)
    return grown.flatten(1) > 0


def invariance_loss(student: torch.Tensor, teacher: torch.Tensor, outside: torch.Tensor) -> torch.Tensor:
    """Mean smooth-L1 distance of layer-normed tokens over the patches in ``outside`` [batch, patches]."""

    student = F.layer_norm(student.float(), student.shape[-1:])
    per_patch = smooth_l1(student, teacher)  # smooth_l1 layer-norms the teacher
    weights = outside.float()
    return (per_patch * weights).sum() / weights.sum().clamp_min(1)


def sample_masks(batch: int, grid: int, generator: torch.Generator, region_scale: tuple[float, float],
                 region_aspect: tuple[float, float] = (0.75, 1.5), num_targets: int = 4,
                 placement: str = "random") -> dict[str, torch.Tensor]:
    """I-JEPA masks per image (``targets`` [num_targets, batch, patches], ``context`` [batch, patches]) and
    one block ``region`` [batch, patches] for the invariance swap. The defaults draw the official masks."""

    if num_targets == 4 and placement == "random":
        draws = [block_masks(grid, generator) for _ in range(batch)]
    else:
        draws = [sample_block_masks(grid, generator, num_targets, placement) for _ in range(batch)]
    regions = [block_masks(grid, generator, targets=1, target_scale=region_scale, target_aspect=region_aspect)[0][0]
               for _ in range(batch)]
    return {"targets": torch.stack([draw[0] for draw in draws], dim=1),
            "context": torch.stack([draw[1] for draw in draws]),
            "region": torch.stack(regions)}


class ContinuedIJEPA(nn.Module):
    """The official world model with a trainable tail of the context encoder and a trainable predictor."""

    def __init__(self, target: IJEPAEncoder, context: IJEPAEncoder, predictor: IJEPAPredictor,
                 trainable_blocks: int, gradient_checkpointing: bool = True) -> None:
        super().__init__()
        depth = len(context.blocks)
        if not 1 <= trainable_blocks <= depth:
            raise ValueError(f"trainable_blocks must lie in [1, {depth}]; got {trainable_blocks}.")
        self.target, self.context, self.predictor = target, context, predictor
        self.first_trainable = depth - trainable_blocks
        self.gradient_checkpointing = gradient_checkpointing
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for module in self.trainable_modules(context) + [predictor]:
            for name, parameter in module.named_parameters():
                # Positional tables are fixed sin-cos tables in the official model.
                parameter.requires_grad_("pos_embed" not in name)
        self.target.eval()

    def trainable_modules(self, encoder: IJEPAEncoder) -> list[nn.Module]:
        return [*encoder.blocks[self.first_trainable:], encoder.norm]

    def train(self, mode: bool = True) -> "ContinuedIJEPA":
        super().train(mode)
        self.target.eval()
        return self

    @property
    def patch_size(self) -> int:
        return self.context.spec.patch_size

    @property
    def grid(self) -> int:
        return self.context.spec.image_size // self.context.spec.patch_size

    def context_tokens(self, images: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        """Last-layer context-encoder tokens; gradients flow only through the trainable tail."""

        encoder = self.context
        mask = None if keep is None else keep[:, None, None, :].to(images.device)
        with torch.no_grad():
            x = encoder.patch_embed(images) + encoder.pos_embed
            for block in encoder.blocks[:self.first_trainable]:
                x = block(x, mask)
        for block in encoder.blocks[self.first_trainable:]:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, mask, use_reentrant=False)
            else:
                x = block(x, mask)
        return encoder.norm(x)

    @torch.no_grad()
    def target_tokens(self, images: torch.Tensor) -> torch.Tensor:
        return self.target.patch_tokens(images)

    def ijepa_loss(self, images: torch.Tensor, masks: dict[str, torch.Tensor], target_tokens: torch.Tensor,
                   weights: torch.Tensor | None = None) -> torch.Tensor:
        """The I-JEPA loss: smooth L1 of predicted against layer-normed target tokens, averaged over the
        patches of all target blocks. ``weights`` [batch, patches] turns the average into a weighted one
        (R2: the object's patches count more)."""

        context = masks["context"].to(images.device)
        tokens = self.context_tokens(images, context)
        total = images.new_zeros((), dtype=torch.float32)
        count = images.new_zeros((), dtype=torch.float32)
        for targets in masks["targets"].to(images.device):
            per_patch = smooth_l1(self.predictor(tokens, context, targets), target_tokens)
            share = targets.float() if weights is None else targets.float() * weights.to(images.device)
            total = total + (per_patch * share).sum()
            count = count + share.sum()
        return total / count.clamp_min(1e-6)

    def r1_loss(self, images: torch.Tensor, region: torch.Tensor, partner: torch.Tensor, margin: int,
                teacher: str, target_tokens: torch.Tensor, mode: str = "swap") -> tuple[torch.Tensor, float]:
        """The context-invariance loss and the share of patches it constrains."""

        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}; got {mode!r}")
        region = region.to(images.device)
        outside = ~dilate(region, self.grid, margin)
        if teacher == "target":
            reference = target_tokens
        elif teacher == "self":
            with torch.no_grad():
                reference = self.context_tokens(images)
        else:
            raise ValueError(f"teacher must be one of {TEACHERS}; got {teacher!r}")
        if mode == "drop":
            student = self.context_tokens(images, keep=~region)
        else:
            student = self.context_tokens(swap_regions(images, region, partner.to(images.device), self.patch_size))
        loss = invariance_loss(student, reference, outside)
        return loss, float(outside.float().mean())

    def reverse_invariance_loss(self, images: torch.Tensor, region: torch.Tensor, margin: int, teacher: str
                                ) -> tuple[torch.Tensor, float, torch.Tensor]:
        """R1 reversed: full-image context tokens outside ``region`` match the teacher's tokens of the image
        with ``region`` removed through the attention mask.

        Returns the loss, the share of patches it constrains and the student's full-image tokens, which the
        term against collapse reuses.
        """

        region = region.to(images.device)
        outside = ~dilate(region, self.grid, margin)
        with torch.no_grad():
            if teacher == "target":
                reference = self.target.patch_tokens(images, keep=~region)
            elif teacher == "self":
                reference = self.context_tokens(images, keep=~region)
            else:
                raise ValueError(f"teacher must be one of {TEACHERS}; got {teacher!r}")
        student = self.context_tokens(images)
        return invariance_loss(student, reference, outside), float(outside.float().mean()), student

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        """EMA of the trained context-encoder tail into the target encoder."""

        for target_module, context_module in zip(self.trainable_modules(self.target),
                                                 self.trainable_modules(self.context)):
            for target_parameter, context_parameter in zip(target_module.parameters(), context_module.parameters()):
                target_parameter.mul_(momentum).add_(context_parameter.detach(), alpha=1 - momentum)

    def trained_state(self) -> dict[str, dict[str, torch.Tensor]]:
        """The parameters continued pretraining changes, in float16, keyed as in the official modules."""

        state: dict[str, dict[str, torch.Tensor]] = {}
        for part, encoder in (("target_encoder", self.target), ("encoder", self.context)):
            names = {id(parameter) for module in self.trainable_modules(encoder) for parameter in module.parameters()}
            state[part] = {name: parameter.detach().half().cpu() for name, parameter in encoder.named_parameters()
                           if id(parameter) in names}
        state["predictor"] = {name: value.detach().half().cpu() for name, value in self.predictor.state_dict().items()}
        return state


def effective_rank(features: torch.Tensor) -> float:
    """exp(entropy) of the normalized squared singular values of centred ``features`` [samples, dim]."""

    centred = features.double() - features.double().mean(dim=0, keepdim=True)
    energy = torch.linalg.svdvals(centred) ** 2
    probabilities = energy / energy.sum().clamp_min(1e-12)
    probabilities = probabilities[probabilities > 0]
    return float(torch.exp(-(probabilities * probabilities.log()).sum()))


@torch.no_grad()
def representation_stats(tokens: torch.Tensor, max_tokens: int = 4096, seed: int = 0) -> dict[str, float]:
    """How spread out the target encoder's tokens [images, patches, dim] are, to detect a partial collapse.

    ``token_std`` and ``image_std``: mean over feature dimensions of the standard deviation across tokens
    (all patches of all images) and across mean-pooled image vectors. ``token_rank`` and ``image_rank``: the
    effective rank of the same two sets (tokens subsampled to ``max_tokens``). A regularizer that makes
    tokens easier to predict by making them alike lowers all four.
    """

    tokens = tokens.float()
    flat = tokens.reshape(-1, tokens.shape[-1])
    pooled = tokens.mean(dim=1)
    if len(flat) > max_tokens:
        flat = flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(seed))[:max_tokens]]
    return {
        "token_std": round(float(flat.std(dim=0).mean()), 5),
        "image_std": round(float(pooled.std(dim=0).mean()), 5),
        "token_rank": round(effective_rank(flat), 2),
        "image_rank": round(effective_rank(pooled), 2),
    }


def momentum_at(step: int, total_steps: int, start: float, end: float) -> float:
    """EMA momentum rising linearly from ``start`` to ``end`` over training, as in I-JEPA."""

    return start + (end - start) * min(1.0, step / max(1, total_steps))


def apply_continued_state(models: tuple[IJEPAEncoder, IJEPAEncoder, IJEPAPredictor], path) -> dict:
    """Overwrite the official (target, context, predictor) with a continued-pretraining checkpoint.

    Returns the checkpoint's metadata (everything except the parameters).
    """

    saved = torch.load(path, map_location="cpu", weights_only=True)
    target, context, predictor = models
    for module, part in ((target, "target_encoder"), (context, "encoder"), (predictor, "predictor")):
        current = module.state_dict()
        update = saved["state"][part]
        unknown = sorted(set(update) - set(current))
        if unknown:
            raise KeyError(f"{path}: unknown {part} parameters {unknown[:3]}")
        current.update({name: value.to(current[name].dtype) for name, value in update.items()})
        module.load_state_dict(current, strict=True)
    return {key: value for key, value in saved.items() if key != "state"}
