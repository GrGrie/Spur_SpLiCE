"""Frozen I-JEPA encoders (Assran et al., ICCV 2023, arXiv:2301.08243) for the linear probe.

The official checkpoints hold the context encoder, the predictor, the EMA target encoder and the
optimizer state. The probe uses the target encoder, as the paper does for its evaluations, and
average-pools its last-layer patch tokens into one image vector.

The ViT below reproduces the parameter names of ``facebookresearch/ijepa`` (``src/models/
vision_transformer.py``), so the official state dict loads with strict key matching and the
project carries no copy of that repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CHECKPOINT_BASE_URL = "https://dl.fbaipublicfiles.com/ijepa"


@dataclass(frozen=True)
class IJEPASpec:
    """One official I-JEPA release: its ViT shape and where its checkpoint lives."""

    filename: str
    image_size: int = 224
    patch_size: int = 14
    embed_dim: int = 1280
    depth: int = 32
    num_heads: int = 16
    mlp_ratio: float = 4.0

    @property
    def url(self) -> str:
        return f"{CHECKPOINT_BASE_URL}/{self.filename}"


IJEPA_SPECS: dict[str, IJEPASpec] = {
    # ViT-H/14 pretrained 300 epochs on ImageNet-1k: 79.3 ImageNet linear-probe top-1 in the paper.
    "ijepa_vith14_in1k": IJEPASpec("IN1K-vit.h.14-300e.pth.tar"),
    # ViT-H/14 pretrained on ImageNet-22k.
    "ijepa_vith14_in22k": IJEPASpec("IN22K-vit.h.14-900e.pth.tar"),
}
IJEPA_MODEL_NAMES = tuple(IJEPA_SPECS)


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, dim // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=mask)
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, dim))


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask)
        return x + self.mlp(self.norm2(x))


class IJEPAEncoder(nn.Module):
    """The I-JEPA ViT; ``forward`` returns average-pooled patch tokens of shape [batch, embed_dim]."""

    def __init__(self, spec: IJEPASpec) -> None:
        super().__init__()
        self.spec = spec
        self.patch_embed = PatchEmbed(spec.patch_size, spec.embed_dim)
        num_patches = (spec.image_size // spec.patch_size) ** 2
        # Fixed sin-cos table in the original; the checkpoint supplies its values.
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, spec.embed_dim), requires_grad=False)
        self.blocks = nn.ModuleList([Block(spec.embed_dim, spec.num_heads, spec.mlp_ratio) for _ in range(spec.depth)])
        self.norm = nn.LayerNorm(spec.embed_dim, eps=1e-6)

    def patch_tokens(self, images: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        """Last-layer patch tokens [batch, patches, dim].

        ``keep`` [batch, patches] (boolean) removes the other patches from the image: no token attends to
        them, so the kept tokens equal those of an encoder that never received the removed patches, as the
        I-JEPA context encoder sees a masked image. The removed positions hold values without meaning.
        """

        expected = (self.spec.image_size, self.spec.image_size)
        if tuple(images.shape[-2:]) != expected:
            raise ValueError(f"I-JEPA {self.spec.filename} expects {expected} inputs; got {tuple(images.shape[-2:])}.")
        x = self.patch_embed(images) + self.pos_embed
        mask = None if keep is None else keep[:, None, None, :].to(x.device)
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # float16 autocast on CUDA, which the V100 supports; features return as float32.
        with torch.autocast("cuda", dtype=torch.float16, enabled=images.is_cuda):
            tokens = self.patch_tokens(images)
        return tokens.float().mean(dim=1)


def target_encoder_state(checkpoint: dict) -> dict[str, torch.Tensor]:
    """The EMA target encoder of an official checkpoint, without the DistributedDataParallel prefix."""

    return checkpoint_part(checkpoint, "target_encoder")


def checkpoint_part(checkpoint: dict, part: str) -> dict[str, torch.Tensor]:
    """One module of an official checkpoint (``encoder``, ``predictor`` or ``target_encoder``), unprefixed."""

    if part not in checkpoint:
        raise KeyError(f"Checkpoint has no {part!r}; keys: {sorted(checkpoint)}")
    return {key.removeprefix("module."): value for key, value in checkpoint[part].items()}


class IJEPAPredictor(nn.Module):
    """The narrow ViT that predicts target-encoder tokens of masked patches from context tokens.

    Parameter names follow ``VisionTransformerPredictor`` of ``facebookresearch/ijepa``. Width and depth
    come from the checkpoint; the official predictors use the encoder's head count. ``forward`` takes
    per-image boolean masks over the patch grid instead of index lists, so every image of a batch can have
    its own context and its own targets: context tokens attend to the other context tokens, target
    queries to the context and to the other targets of the same image, as in one official target block.
    """

    def __init__(self, num_patches: int, embed_dim: int, predictor_dim: int, depth: int, num_heads: int,
                 mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.predictor_embed = nn.Linear(embed_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        self.predictor_pos_embed = nn.Parameter(torch.zeros(1, num_patches, predictor_dim), requires_grad=False)
        self.predictor_blocks = nn.ModuleList([Block(predictor_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.predictor_norm = nn.LayerNorm(predictor_dim, eps=1e-6)
        self.predictor_proj = nn.Linear(predictor_dim, embed_dim)

    @classmethod
    def from_state(cls, state: dict[str, torch.Tensor], num_heads: int) -> "IJEPAPredictor":
        predictor_dim, embed_dim = state["predictor_embed.weight"].shape
        depth = 1 + max(int(key.split(".")[1]) for key in state if key.startswith("predictor_blocks."))
        hidden = state["predictor_blocks.0.mlp.fc1.weight"].shape[0]
        model = cls(state["predictor_pos_embed"].shape[1], embed_dim, predictor_dim, depth, num_heads,
                    hidden / predictor_dim)
        model.load_state_dict(state, strict=True)
        return model

    def forward(self, context_tokens: torch.Tensor, context: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Predicted target tokens [batch, patches, embed_dim]; only positions in ``targets`` carry meaning.

        ``context_tokens`` [batch, patches, embed_dim] are context-encoder outputs on the patch grid (other
        positions are ignored); ``context`` and ``targets`` are disjoint boolean masks [batch, patches].
        """

        batch, patches = context.shape
        position = self.predictor_pos_embed.expand(batch, -1, -1)
        x = self.predictor_embed(context_tokens) + position
        queries = self.mask_token.expand(batch, patches, -1) + position
        sequence = torch.cat([x, queries], dim=1)
        keys = torch.cat([context, targets], dim=1).to(sequence.device)
        mask = keys[:, None, None, :]
        for block in self.predictor_blocks:
            sequence = block(sequence, mask)
        return self.predictor_proj(self.predictor_norm(sequence[:, patches:]))


def default_checkpoint_path(name: str) -> Path:
    """Where the official checkpoint of ``name`` lives on scratch."""

    from cospro.tracking.artifacts import scratch_root

    return scratch_root() / "pretrained" / "ijepa" / IJEPA_SPECS[name].filename


def ensure_checkpoint(name: str, checkpoint: str | Path = "") -> Path:
    """The local checkpoint path, downloading the official file once when none is given."""

    path = Path(checkpoint) if checkpoint else default_checkpoint_path(name)
    if path.exists():
        return path
    if checkpoint:
        raise FileNotFoundError(f"I-JEPA checkpoint not found: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading {IJEPA_SPECS[name].url} to {path} (about 10 GB)")
    partial = path.with_suffix(path.suffix + ".partial")
    torch.hub.download_url_to_file(IJEPA_SPECS[name].url, str(partial), progress=False)
    partial.replace(path)
    return path


def build_ijepa_encoder(name: str, checkpoint: str | Path = "") -> tuple[IJEPAEncoder, int]:
    """The frozen target encoder of the official ``name`` checkpoint and its feature dimension."""

    if name not in IJEPA_SPECS:
        raise ValueError(f"Unknown I-JEPA model {name!r}. Choices: {list(IJEPA_MODEL_NAMES)}")
    spec = IJEPA_SPECS[name]
    path = ensure_checkpoint(name, checkpoint)
    print(f"[INFO] Loading I-JEPA target encoder from {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    encoder = IJEPAEncoder(spec)
    encoder.load_state_dict(target_encoder_state(state), strict=True)
    del state
    return encoder, spec.embed_dim


def build_ijepa_world_model(name: str, checkpoint: str | Path = "") -> tuple[IJEPAEncoder, IJEPAEncoder, IJEPAPredictor]:
    """Target encoder, context encoder and predictor of the official ``name`` checkpoint, all frozen."""

    if name not in IJEPA_SPECS:
        raise ValueError(f"Unknown I-JEPA model {name!r}. Choices: {list(IJEPA_MODEL_NAMES)}")
    spec = IJEPA_SPECS[name]
    path = ensure_checkpoint(name, checkpoint)
    print(f"[INFO] Loading I-JEPA target encoder, context encoder and predictor from {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    target, context = IJEPAEncoder(spec), IJEPAEncoder(spec)
    target.load_state_dict(checkpoint_part(state, "target_encoder"), strict=True)
    context.load_state_dict(checkpoint_part(state, "encoder"), strict=True)
    predictor = IJEPAPredictor.from_state(checkpoint_part(state, "predictor"), spec.num_heads)
    del state
    return target, context, predictor
