"""I-JEPA world models with random weights, for full pretraining from scratch.

The modules are the project's I-JEPA ViT and predictor (``cospro.models.ijepa``) at small sizes, initialized
as ``facebookresearch/ijepa`` does: truncated normal (std 0.02) for linear and convolution weights and for
the mask token, zero biases, unit LayerNorms, the attention output and second MLP layer of block ``l``
divided by ``sqrt(2 l)``, and fixed 2-D sin-cos position tables. The target encoder starts as an exact copy of
the context encoder and then follows it by EMA.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from cospro.models.ijepa import IJEPAEncoder, IJEPAPredictor, IJEPASpec

#: Encoder width, depth and heads; predictor width and depth (heads = encoder heads).
ARCHS = {
    "vit_tiny": {"embed_dim": 192, "depth": 12, "num_heads": 3, "predictor_dim": 96, "predictor_depth": 6},
    "vit_small": {"embed_dim": 384, "depth": 12, "num_heads": 6, "predictor_dim": 192, "predictor_depth": 6},
}


def scratch_spec(arch: str, image_size: int, patch_size: int) -> IJEPASpec:
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {sorted(ARCHS)}; got {arch!r}")
    if image_size % patch_size:
        raise ValueError(f"image_size {image_size} is not a multiple of patch_size {patch_size}.")
    shape = ARCHS[arch]
    return IJEPASpec(f"scratch-{arch}-p{patch_size}-{image_size}px", image_size=image_size, patch_size=patch_size,
                     embed_dim=shape["embed_dim"], depth=shape["depth"], num_heads=shape["num_heads"])


def sincos_1d(dim: int, positions: torch.Tensor) -> torch.Tensor:
    omega = 1.0 / 10000 ** (torch.arange(dim // 2, dtype=torch.float64) / (dim / 2))
    angles = positions.double().reshape(-1)[:, None] * omega[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


def sincos_2d(dim: int, grid: int) -> torch.Tensor:
    """The fixed 2-D sin-cos table of I-JEPA and MAE: [grid * grid, dim], row-major patches."""

    if dim % 4:
        raise ValueError("sin-cos position tables need a width divisible by 4.")
    ys, xs = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    return torch.cat([sincos_1d(dim // 2, ys), sincos_1d(dim // 2, xs)], dim=1).float()


def init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def rescale_blocks(blocks: nn.ModuleList) -> None:
    for layer, block in enumerate(blocks, start=1):
        block.attn.proj.weight.data.div_(math.sqrt(2.0 * layer))
        block.mlp.fc2.weight.data.div_(math.sqrt(2.0 * layer))


def build_scratch_world(arch: str, image_size: int, patch_size: int, seed: int
                        ) -> tuple[IJEPAEncoder, IJEPAEncoder, IJEPAPredictor]:
    """Target encoder, context encoder and predictor with fresh weights drawn from ``seed``."""

    spec = scratch_spec(arch, image_size, patch_size)
    shape = ARCHS[arch]
    grid = image_size // patch_size
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    try:
        context = IJEPAEncoder(spec)
        context.apply(init_weights)
        rescale_blocks(context.blocks)
        predictor = IJEPAPredictor(grid * grid, spec.embed_dim, shape["predictor_dim"], shape["predictor_depth"],
                                   spec.num_heads)
        predictor.apply(init_weights)
        rescale_blocks(predictor.predictor_blocks)
        nn.init.trunc_normal_(predictor.mask_token, std=0.02)
    finally:
        torch.set_rng_state(state)
    with torch.no_grad():
        context.pos_embed.copy_(sincos_2d(spec.embed_dim, grid)[None])
        predictor.predictor_pos_embed.copy_(sincos_2d(shape["predictor_dim"], grid)[None])
    target = copy.deepcopy(context)
    return target, context, predictor
