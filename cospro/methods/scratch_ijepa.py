"""I-JEPA trained in full: every context-encoder and predictor weight trains, the target encoder follows by EMA."""

from __future__ import annotations

import torch
import torch.nn as nn

from cospro.models.ijepa import IJEPAEncoder, IJEPAPredictor


class ScratchIJEPA(nn.Module):
    """Context encoder, EMA target encoder (the teacher) and predictor, with the interface of
    ``cospro.methods.context_invariance.ContinuedIJEPA`` that ``cross_context_loss`` uses."""

    def __init__(self, target: IJEPAEncoder, context: IJEPAEncoder, predictor: IJEPAPredictor) -> None:
        super().__init__()
        self.target, self.context, self.predictor = target, context, predictor
        for name, parameter in self.named_parameters():
            # Position tables are fixed sin-cos tables; the target encoder only moves by EMA.
            parameter.requires_grad_(not name.startswith("target.") and "pos_embed" not in name)
        self.target.eval()

    def train(self, mode: bool = True) -> "ScratchIJEPA":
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
        return self.context.patch_tokens(images, keep)

    @torch.no_grad()
    def target_tokens(self, images: torch.Tensor) -> torch.Tensor:
        return self.target.patch_tokens(images)

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        for target, context in zip(self.target.parameters(), self.context.parameters()):
            target.mul_(momentum).add_(context.detach(), alpha=1 - momentum)

    def trained_state(self) -> dict[str, dict[str, torch.Tensor]]:
        """Every weight in float32, keyed as the official checkpoint parts."""

        return {"target_encoder": {k: v.detach().cpu() for k, v in self.target.state_dict().items()},
                "encoder": {k: v.detach().cpu() for k, v in self.context.state_dict().items()},
                "predictor": {k: v.detach().cpu() for k, v in self.predictor.state_dict().items()}}


def parameter_groups(model: ScratchIJEPA, weight_decay: float) -> list[dict]:
    """AdamW groups as in I-JEPA: no weight decay on biases and one-dimensional (norm) parameters."""

    decay, plain = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (plain if parameter.ndim == 1 or name.endswith(".bias") else decay).append(parameter)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": plain, "weight_decay": 0.0}]
