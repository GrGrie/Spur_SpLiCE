"""Cross-context I-JEPA: predict the same hidden region from different distant context.

Three matched arms share the data order, crops and I-JEPA masks of a seed:

``plain``  the I-JEPA loss on the image (continued pretraining alone).
``edit``   a distant-context edit. One of the four target blocks of each image is selected; the block and a
           one-patch ring around it are protected; a randomly placed patch-aligned rectangle outside the
           protected area shows the same pixels of another image of the batch. Student context and EMA
           teacher both see the edited image, so this arm measures the augmentation alone.
``cross``  the same edit and student input, plus a cross-context target for the selected block only:

               L_j = (1 - alpha) * SmoothL1(pred_j, LN(EMA(x_edit))_j) + alpha * SmoothL1(pred_j, LN(EMA(x))_j)

           Every other target keeps the ordinary same-view loss and the reduction stays the mean over all
           target patches. One student and predictor forward serves both terms; only the original-view
           EMA pass is added. ``alpha = 0`` is the ``edit`` arm exactly.

The edit is a spatial assumption about distant context. It uses only patch coordinates and randomness:
no label, mask, box, saliency score or centre or border prior. The cross-context term applies to an
image only when the edit replaced at least ``min_edit_share`` of the image patches and at least
``min_ring`` patches of the protected ring stay visible in the student context, so the target can be
predicted from unchanged local context. The other images fall back to the ``edit`` arm's loss and the
reason is counted. All edit draws come from their own generator, so ``edit`` and ``cross`` with the same
seed draw identical selections, rectangles, donors and fallbacks, and the I-JEPA masks match ``plain``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from cospro.evaluation.jepa_diagnostics import block_masks, smooth_l1
from cospro.methods.block_relative import MODES as BLOCK_AUX_MODES
from cospro.methods.block_relative import block_relative_terms
from cospro.methods.context_invariance import dilate, swap_regions
from cospro.methods.object_aware import derangement

#: Area range (share of the image) and aspect range of the sampled edit rectangle.
EDIT_SCALE = (0.15, 0.4)
EDIT_ASPECT = (0.5, 2.0)
#: Rectangles tried per image before the edit falls back to the largest clipped one.
EDIT_TRIES = 20
#: Gate of the cross-context term.
MIN_EDIT_SHARE = 0.1
MIN_RING = 4
REASONS = ("eligible", "small_edit", "hidden_ring")


def jepa_masks(batch: int, grid: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    """Official I-JEPA masks per image: ``targets`` [4, batch, patches] and ``context`` [batch, patches]."""

    draws = [block_masks(grid, generator) for _ in range(batch)]
    return {"targets": torch.stack([draw[0] for draw in draws], dim=1),
            "context": torch.stack([draw[1] for draw in draws])}


def sample_rectangle(grid: int, generator: torch.Generator, scale=EDIT_SCALE, aspect=EDIT_ASPECT) -> torch.Tensor:
    """A patch-aligned rectangle [patches] of random area, aspect and position."""

    area = scale[0] + float(torch.rand(1, generator=generator)) * (scale[1] - scale[0])
    keep = area * grid * grid
    ratio = math.exp(math.log(aspect[0]) + float(torch.rand(1, generator=generator))
                     * (math.log(aspect[1]) - math.log(aspect[0])))
    height = min(grid, max(1, int(round(math.sqrt(keep * ratio)))))
    width = min(grid, max(1, int(round(math.sqrt(keep / ratio)))))
    top = int(torch.randint(0, grid - height + 1, (1,), generator=generator))
    left = int(torch.randint(0, grid - width + 1, (1,), generator=generator))
    mask = torch.zeros(grid, grid, dtype=torch.bool)
    mask[top:top + height, left:left + width] = True
    return mask.flatten()


@dataclass
class EditPlan:
    """Where and from whom each image of a batch is edited, and whether the cross-context term applies."""

    selected: torch.Tensor      # [batch] index of the selected target block
    protected: torch.Tensor     # [batch, patches] selected block and its one-patch ring
    edited: torch.Tensor        # [batch, patches] patches that show the donor
    donors: torch.Tensor        # [batch] batch position of the donor image (never the image itself)
    ring_visible: torch.Tensor  # [batch] ring patches the student context sees
    clipped: torch.Tensor       # [batch] True when the rectangle had to be clipped by the protected area
    eligible: torch.Tensor      # [batch] the cross-context term applies
    reasons: list[str]          # per image, one of REASONS

    def summary(self) -> dict[str, float]:
        patches = self.edited.shape[1]
        counts = {reason: sum(r == reason for r in self.reasons) for reason in REASONS}
        return {"eligible_images": float(self.eligible.float().mean()),
                "edit_share": float(self.edited.float().sum(dim=1).mean() / patches),
                "edit_clipped": float(self.clipped.float().mean()),
                "ring_visible": float(self.ring_visible.float().mean()),
                **{f"fallback_{reason}": counts[reason] / len(self.reasons) for reason in REASONS[1:]}}


def plan_edits(masks: dict[str, torch.Tensor], grid: int, generator: torch.Generator, *, scale=EDIT_SCALE,
               aspect=EDIT_ASPECT, tries: int = EDIT_TRIES, min_edit_share: float = MIN_EDIT_SHARE,
               min_ring: int = MIN_RING) -> EditPlan:
    """Draw the selected block, the edit rectangle and the donor of every image from ``generator``.

    A rectangle is accepted as soon as it misses the protected area and replaces at least
    ``min_edit_share`` of the patches. If no draw of ``tries`` does, the draw replacing the most patches is
    used, clipped by the protected area, so no edited patch ever touches the selected block or its ring.
    """

    targets, context = masks["targets"].cpu(), masks["context"].cpu()
    count, batch, patches = targets.shape
    minimum = math.ceil(min_edit_share * patches)
    selected = torch.randint(0, count, (batch,), generator=generator)
    block = targets[selected, torch.arange(batch)]
    protected = dilate(block, grid, 1)
    ring = protected & ~block
    edited = torch.zeros(batch, patches, dtype=torch.bool)
    clipped = torch.zeros(batch, dtype=torch.bool)
    for row in range(batch):
        best, best_overlap = None, True
        for _ in range(tries):
            rectangle = sample_rectangle(grid, generator, scale, aspect)
            overlap = bool((rectangle & protected[row]).any())
            candidate = rectangle & ~protected[row]
            if best is None or int(candidate.sum()) > int(best.sum()):
                best, best_overlap = candidate, overlap
            if not overlap and int(candidate.sum()) >= minimum:
                best, best_overlap = candidate, False
                break
        edited[row], clipped[row] = best, best_overlap
    donors = derangement(batch, generator)
    ring_visible = (ring & context).sum(dim=1)
    big_enough = edited.sum(dim=1) >= minimum
    ring_seen = ring_visible >= min_ring
    reasons = ["eligible" if big and seen else ("small_edit" if not big else "hidden_ring")
               for big, seen in zip(big_enough.tolist(), ring_seen.tolist())]
    return EditPlan(selected, protected, edited, donors, ring_visible, clipped, big_enough & ring_seen, reasons)


def apply_edit(images: torch.Tensor, plan: EditPlan, patch_size: int) -> torch.Tensor:
    """``images`` whose edited patches show the same patches of the donor image."""

    return swap_regions(images, plan.edited.to(images.device), plan.donors.to(images.device), patch_size)


def cross_context_loss(model, images: torch.Tensor, masks: dict[str, torch.Tensor], target_tokens: torch.Tensor,
                       original_tokens: torch.Tensor | None = None, plan: EditPlan | None = None,
                       alpha: float = 0.0, block_aux: str = "none", block_aux_weight: float = 0.0
                       ) -> tuple[torch.Tensor, dict[str, float]]:
    """The I-JEPA loss with the cross-context blend on the selected block of eligible images.

    ``images`` is the student input and ``target_tokens`` the EMA tokens of the same view. With
    ``alpha > 0``, ``original_tokens`` (EMA tokens of the unedited image) and ``plan`` select where the
    blend applies. The reduction is the mean over all target patches, as in ``ContinuedIJEPA.ijepa_loss``.
    Returns the loss and, for logging, the same-view loss over all targets and the cross-context loss
    and patch count over the positions the blend reached.

    ``block_aux`` (``centered`` or ``uncentered``, ``cospro.methods.block_relative``) adds the
    block-relative term computed from the same per-block predictions and targets, with the fixed weight
    ``block_aux_weight``. The main loss is computed exactly as without it; at weight 0 the returned loss
    is the main loss and the term is only logged.
    """

    if block_aux not in BLOCK_AUX_MODES:
        raise ValueError(f"block_aux must be one of {BLOCK_AUX_MODES}; got {block_aux!r}")

    device = images.device
    context = masks["context"].to(device)
    tokens = model.context_tokens(images, context)
    blend = alpha > 0 and original_tokens is not None and plan is not None
    total = images.new_zeros((), dtype=torch.float32)
    same_view = images.new_zeros((), dtype=torch.float32)
    cross_total = images.new_zeros((), dtype=torch.float32)
    count = images.new_zeros((), dtype=torch.float32)
    cross_count = images.new_zeros((), dtype=torch.float32)
    aux_total = images.new_zeros((), dtype=torch.float32)
    aux_count = images.new_zeros((), dtype=torch.float32)
    aux_blocks = aux_skipped = 0
    for index, targets in enumerate(masks["targets"].to(device)):
        weights = targets.float()
        predicted = model.predictor(tokens, context, targets)
        per_patch = smooth_l1(predicted, target_tokens)
        if block_aux != "none":
            block_sum, block_count, used, skipped = block_relative_terms(predicted, target_tokens, targets, block_aux)
            aux_total = aux_total + block_sum
            aux_count = aux_count + block_count
            aux_blocks, aux_skipped = aux_blocks + used, aux_skipped + skipped
        same_view = same_view + (per_patch * weights).sum().detach()
        if blend:
            rows = ((plan.selected == index) & plan.eligible).to(device)
            if bool(rows.any()):
                original = smooth_l1(predicted, original_tokens)
                where = rows[:, None].float() * weights
                per_patch = per_patch + alpha * (original - per_patch) * where
                cross_total = cross_total + (original * where).sum().detach()
                cross_count = cross_count + where.sum()
        total = total + (per_patch * weights).sum()
        count = count + weights.sum()
    loss = total / count.clamp_min(1)
    logs = {"same_view_loss": float(same_view / count.clamp_min(1)),
            "cross_loss": float(cross_total / cross_count.clamp_min(1)) if float(cross_count) else 0.0,
            "cross_patches": float(cross_count)}
    if block_aux != "none":
        auxiliary = aux_total / aux_count.clamp_min(1)
        logs.update({"main_loss": float(loss), "block_aux_raw": float(auxiliary),
                     "block_aux_weighted": float(block_aux_weight * auxiliary), "block_aux_weight": block_aux_weight,
                     "block_aux_patches": float(aux_count), "target_patches": float(count),
                     "block_aux_blocks": float(aux_blocks), "block_aux_skipped_blocks": float(aux_skipped)})
        if block_aux_weight > 0:
            loss = loss + block_aux_weight * auxiliary
    return loss, logs


def gate_report(grid: int = 16, batches: int = 200, batch: int = 32, seed: int = 0, **options) -> dict[str, float]:
    """Image-free check of the gate: how often the geometry makes the cross-context term apply."""

    mask_generator = torch.Generator().manual_seed(seed)
    edit_generator = torch.Generator().manual_seed(seed + 1)
    summaries = [plan_edits(jepa_masks(batch, grid, mask_generator), grid, edit_generator, **options).summary()
                 for _ in range(batches)]
    return {key: round(sum(s[key] for s in summaries) / len(summaries), 4) for key in summaries[0]}


if __name__ == "__main__":
    print(gate_report())
