"""Block-relative auxiliary loss for continued I-JEPA pretraining (structural pilot, idea 2).

The ordinary I-JEPA loss asks the predictor for every hidden token's absolute value. A change of distant
context that shifts all tokens of a hidden block together (a block-wide offset) is part of that target.
The block-relative term asks for the structure inside the block alone. For every example and every
hidden target block with valid positions V (n = |V|):

    t_i = LN(EMA(x))_i                                  teacher LayerNorm per token, as in the I-JEPA loss
    r_i = p_i - mean_{j in V} p_j,   s_i = t_i - mean_{j in V} t_j          centred over the block
    L_rel = mean over counted patches of SmoothL1(r_i, sg s_i)               in FP32

Blocks with fewer than ``MIN_VALID`` valid positions are left out of this term (the ordinary loss still
counts them). The term reuses the predictions and EMA targets of the existing loss: it adds no encoder or
predictor pass. The centred teacher is used as it is and is not layer-normed a second time.

``uncentered`` is the matched control: the same blocks and the same SmoothL1 without centring, which is
ordinary block supervision. Its weight is calibrated on unlabeled training batches so that its gradient
on the predictions matches the centred term's (``calibrate_control_weight``). A treatment run against
plain I-JEPA alone does not separate centring from extra supervision; this control does.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

MODES = ("none", "centered", "uncentered")
#: Least valid positions of a block for the auxiliary term.
MIN_VALID = 2


def masked_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Mean of ``values`` [batch, patches, dim] over the positions weighted by ``weights`` [batch, patches]."""

    return (values * weights[..., None]).sum(dim=1, keepdim=True) / weights.sum(dim=1).clamp_min(1)[:, None, None]


def centered_residuals(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """``values`` minus their mean over the valid positions of each example; zero elsewhere."""

    weights = valid.to(values.dtype)
    clean = values.masked_fill(~valid[..., None], 0.0)
    return (clean - masked_mean(clean, weights)) * weights[..., None]


def block_relative_terms(predicted: torch.Tensor, target_tokens: torch.Tensor, valid: torch.Tensor,
                         mode: str = "centered", min_valid: int = MIN_VALID
                         ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Summed per-patch SmoothL1 of one target block, in FP32.

    ``predicted`` [batch, patches, dim] are predictor outputs (meaningful at ``valid``), ``target_tokens``
    the raw EMA tokens of the same images and ``valid`` [batch, patches] the block's positions. Returns the
    sum over counted patches, the number of counted patches, the blocks counted and the non-empty blocks
    skipped for having fewer than ``min_valid`` positions.
    """

    if mode not in MODES[1:]:
        raise ValueError(f"mode must be one of {MODES[1:]}; got {mode!r}")
    valid = valid.to(predicted.device).bool()
    with torch.autocast(device_type=predicted.device.type, enabled=False):
        sizes = valid.sum(dim=1)
        used = sizes >= min_valid
        counted = valid & used[:, None]
        teacher = F.layer_norm(target_tokens.detach().float(), target_tokens.shape[-1:])
        prediction = predicted.float()
        if mode == "centered":
            prediction = centered_residuals(prediction, counted)
            teacher = centered_residuals(teacher, counted)
        else:
            prediction = prediction.masked_fill(~counted[..., None], 0.0)
            teacher = teacher.masked_fill(~counted[..., None], 0.0)
        per_patch = F.smooth_l1_loss(prediction, teacher, reduction="none").mean(dim=-1)
        per_patch = torch.where(counted, per_patch, torch.zeros_like(per_patch))
        total = per_patch.sum()
    return total, counted.sum().float(), int(used.sum()), int((~used & (sizes > 0)).sum())


@torch.no_grad()
def prediction_gradient_norms(model, images: torch.Tensor, masks: dict[str, torch.Tensor],
                              target_tokens: torch.Tensor) -> dict[str, float]:
    """Loss values and gradient norms on the predictions of the centred and uncentred terms for one batch.

    The encoder and predictor run without gradient; only the auxiliary terms are differentiated with
    respect to the detached predictions, so the calibration changes no parameter.
    """

    context = masks["context"].to(images.device)
    tokens = model.context_tokens(images, context)
    result = {}
    for mode in MODES[1:]:
        loss_sum, count, squared = 0.0, 0.0, 0.0
        for targets in masks["targets"].to(images.device):
            predicted = model.predictor(tokens, context, targets).float().detach()
            with torch.enable_grad():
                predicted.requires_grad_(True)
                total, patches, _, _ = block_relative_terms(predicted, target_tokens, targets, mode)
                gradient, = torch.autograd.grad(total, predicted)
            loss_sum += float(total)
            count += float(patches)
            squared += float(gradient.double().pow(2).sum())
        # The term is the mean over counted patches; scale the summed gradient the same way.
        result[f"{mode}_loss"] = loss_sum / max(count, 1.0)
        result[f"{mode}_grad_norm"] = squared ** 0.5 / max(count, 1.0)
    return result


def calibrate_control_weight(model, batches, mask_fn, weight: float, device: str) -> dict:
    """Weight of the uncentred control whose gradient on the predictions matches ``weight`` x centred term.

    ``batches`` yields unlabeled training images; ``mask_fn(batch_size)`` draws I-JEPA masks from a
    generator kept apart from training. The ratio of mean gradient norms sets the weight; loss values are
    recorded beside it.
    """

    rows = []
    for images in batches:
        images = images.to(device)
        masks = mask_fn(len(images))
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            rows.append(prediction_gradient_norms(model, images, masks, model.target_tokens(images)))
    if not rows:
        raise ValueError("calibration needs at least one batch")
    mean = {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
    grad_ratio = mean["centered_grad_norm"] / max(mean["uncentered_grad_norm"], 1e-12)
    loss_ratio = mean["centered_loss"] / max(mean["uncentered_loss"], 1e-12)
    return {"centered_weight": weight, "control_weight": weight * grad_ratio, "grad_ratio": grad_ratio,
            "loss_ratio": loss_ratio, "batches": len(rows), "means": mean, "matched_on": "prediction_gradient_norm"}


def coherence_fraction(delta: torch.Tensor) -> tuple[float, float]:
    """Share of a block's drift that is common to all its tokens and the drift energy.

    ``delta`` [n, dim]: n * ||mean(delta)||^2 / sum ||delta_i||^2, which is 1 for a common offset and
    about 1/n for independent drifts. Returns (fraction, denominator); the caller excludes near-zero
    denominators.
    """

    delta = delta.double()
    denominator = float(delta.pow(2).sum())
    numerator = len(delta) * float(delta.mean(dim=0).pow(2).sum())
    return (numerator / denominator if denominator > 0 else float("nan")), denominator
