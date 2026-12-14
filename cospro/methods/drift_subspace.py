"""Paired near and far edits, the direction-selective drift basis and the structural gates.

Shared by the frozen gates of the structural pilot (``cospro.cli.ijepa_structural_gate``) and the
idea-3 training auxiliary (``cospro.cli.ijepa_cross_context``). Everything here uses unlabeled training
images, patch coordinates and randomness only.

Paired edits. Each host image gets one chosen block P (I-JEPA target-block geometry), its one-patch ring
and two edits of equal area with the same donor image: a *near* rectangle that touches the ring and
misses P and a *far* rectangle that misses P dilated by ``far_gap`` patches, so P and its ring keep
their pixels under the far edit. Both rectangles have the same shape, so their realized areas are equal.
The feature difference of an edit is ``LN(tokens(edited))_P - LN(tokens(clean))_P`` with a
parameter-free LayerNorm per token. A no-op (the host pasted onto itself, recomputed in another batch
order) measures the numerical noise of the same pipeline.

Idea 3 basis. With second moments C_far and C_near of the paired deltas of a fit set, the basis spans the
top ``rank`` solutions of C_far v = lambda (C_near + eps I) v (eps = reg * trace(C_near) / dim),
orthonormalized: directions that move under far edits much more than under near ones. The training
auxiliary penalizes only the projection of far-edit deltas on this fixed basis:

    L_drift = mean over P of ||B^T (LN(f(x_far))_P - sg LN(f(x))_P)||^2 / rank

Drift is reported per coordinate: projected / rank, orthogonal / (dim - rank) and total / dim.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from cospro.evaluation.jepa_diagnostics import block_masks
from cospro.methods.context_invariance import dilate

#: Geometry of the panel and of the training auxiliary (patch units on the ViT-H/14 16 x 16 grid).
BLOCK_SCALE = (0.1, 0.15)
EDIT_SHAPE = (4, 4)
FAR_GAP = 2
RANK = 8
REG = 0.05
RANDOM_BASES = 16
#: Seeds of the Haar-random control bases; the training control uses the first.
RANDOM_BASIS_SEED = 1000
BOOTSTRAP = 2000
CI = 0.95

#: Gate rules, fixed before any outcome was seen. Missing or invalid evidence fails a gate.
IDEA2_RULE = {
    "min_valid_images": 64,          # pairs with both denominators above the floor
    "min_valid_share": 0.5,          # of the panel pairs attempted
    "min_gap_lower": 0.05,           # lower CI bound of mean(coherence_far - coherence_near), per image
    "min_far_coherent": 1e-3,        # mean ||mean(delta_far)||^2 / dim: coherent shift per coordinate
    "noise_multiple": 10.0,          # coherent far shift must exceed this times the no-op drift
    "floor_noise_multiple": 4.0,     # near-zero denominator: below this times the no-op q95 drift
    "floor_absolute": 1e-6,          # per token, in the units of ||delta||^2 / dim
}
IDEA3_RULE = {
    "rank": RANK,
    "random_bases": RANDOM_BASES,
    "min_valid_images": 64,          # verify pairs
    "ratio_lower_above_random_max": True,  # lower CI bound of far/near beats every random basis' estimate
    "noise_multiple": 10.0,          # projected far drift above this times the projected no-op drift
    "min_far_vs_random": 0.25,       # projected far drift at least this share of the random bases' mean
    "floor_absolute": 1e-6,          # projected far drift per coordinate
    "models": ("official_init", "frozen_a"),  # must pass at both
}


def layer_normed(tokens: torch.Tensor) -> torch.Tensor:
    """Parameter-free LayerNorm per token in FP32, the space of I-JEPA's targets."""

    return F.layer_norm(tokens.float(), tokens.shape[-1:])


def placements(grid: int, height: int, width: int) -> torch.Tensor:
    """Every placement of a ``height`` x ``width`` rectangle on the grid, as masks [placements, patches]."""

    rows = []
    for top in range(grid - height + 1):
        for left in range(grid - width + 1):
            mask = torch.zeros(grid, grid, dtype=torch.bool)
            mask[top:top + height, left:left + width] = True
            rows.append(mask.flatten())
    return torch.stack(rows)


def pair_geometry(grid: int, generator: torch.Generator, block_scale=BLOCK_SCALE, edit_shape=EDIT_SHAPE,
                  far_gap: int = FAR_GAP, candidates: torch.Tensor | None = None
                  ) -> tuple[dict[str, torch.Tensor] | None, str]:
    """One chosen block and its near and far rectangle of equal area, or ``None`` and the skip reason."""

    if far_gap < 1:
        raise ValueError("far_gap must be at least 1 so the ring stays unchanged under far edits")
    chosen = block_masks(grid, generator, targets=1, target_scale=block_scale)[0][0]
    candidates = placements(grid, *edit_shape) if candidates is None else candidates
    ring_zone = dilate(chosen[None], grid, 1)[0]
    far_zone = dilate(chosen[None], grid, far_gap)[0]
    near_ok = ~(candidates & chosen).any(dim=1) & (candidates & ring_zone).any(dim=1)
    far_ok = ~(candidates & far_zone).any(dim=1)
    # Draw both indices whatever the outcome, so one skip does not shift later draws.
    near_pick = float(torch.rand(1, generator=generator))
    far_pick = float(torch.rand(1, generator=generator))
    if not bool(near_ok.any()):
        return None, "no_near_placement"
    if not bool(far_ok.any()):
        return None, "no_far_placement"
    near_index = near_ok.nonzero()[min(int(near_pick * int(near_ok.sum())), int(near_ok.sum()) - 1), 0]
    far_index = far_ok.nonzero()[min(int(far_pick * int(far_ok.sum())), int(far_ok.sum()) - 1), 0]
    return {"chosen": chosen, "ring": ring_zone & ~chosen, "near": candidates[near_index],
            "far": candidates[far_index]}, "ok"


@dataclass
class Panel:
    """Paired-edit panel of one split: hosts and donors are positions in the official train split."""

    split: str
    hosts: torch.Tensor
    donors: torch.Tensor
    chosen: torch.Tensor
    near: torch.Tensor
    far: torch.Tensor
    skips: list[dict] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.hosts)

    def receipt(self) -> dict:
        patches = self.chosen.shape[1] if len(self) else 0
        hasher = hashlib.sha256()
        for tensor in (self.hosts, self.donors, self.chosen, self.near, self.far):
            hasher.update(tensor.to(torch.int64).numpy().tobytes())
        return {"split": self.split, "pairs": len(self), "skipped": len(self.skips), "skips": self.skips,
                "hosts": self.hosts.tolist(), "donors": self.donors.tolist(),
                "chosen_patches_mean": float(self.chosen.sum(dim=1).float().mean()) if len(self) else 0.0,
                "near_area": sorted(set(self.near.sum(dim=1).tolist())),
                "far_area": sorted(set(self.far.sum(dim=1).tolist())),
                "area_share": (float(self.far.sum(dim=1).float().mean()) / patches) if len(self) else 0.0,
                "sha256": hasher.hexdigest()[:16]}

    def subset(self, count: int) -> "Panel":
        return Panel(self.split, self.hosts[:count], self.donors[:count], self.chosen[:count], self.near[:count],
                     self.far[:count], list(self.skips))


def build_panels(num_images: int, hosts_per_split: int, seed: int, grid: int, block_scale=BLOCK_SCALE,
                 edit_shape=EDIT_SHAPE, far_gap: int = FAR_GAP, splits=("fit", "verify")) -> dict[str, Panel]:
    """Deterministic panels with disjoint host and donor pools across all splits."""

    if num_images < 2 * len(splits) * hosts_per_split:
        raise ValueError(f"{num_images} images cannot give {len(splits)} splits of {hosts_per_split} hosts and donors")
    order = torch.randperm(num_images, generator=torch.Generator().manual_seed(seed))
    geometry_generator = torch.Generator().manual_seed(seed + 1)
    candidates = placements(grid, *edit_shape)
    panels = {}
    for index, split in enumerate(splits):
        start = 2 * index * hosts_per_split
        hosts = order[start:start + hosts_per_split]
        donors = order[start + hosts_per_split:start + 2 * hosts_per_split]
        kept, rows, skips = [], {"chosen": [], "near": [], "far": []}, []
        for row in range(hosts_per_split):
            geometry, reason = pair_geometry(grid, geometry_generator, block_scale, edit_shape, far_gap, candidates)
            if geometry is None:
                skips.append({"host": int(hosts[row]), "donor": int(donors[row]), "reason": reason})
                continue
            kept.append(row)
            for key in rows:
                rows[key].append(geometry[key])
        keep = torch.tensor(kept, dtype=torch.long)
        empty = torch.zeros(0, grid * grid, dtype=torch.bool)
        panels[split] = Panel(split, hosts[keep], donors[keep],
                              *(torch.stack(rows[key]) if rows[key] else empty for key in ("chosen", "near", "far")),
                              skips=skips)
    return panels


def paste(hosts: torch.Tensor, donors: torch.Tensor, region: torch.Tensor, patch_size: int) -> torch.Tensor:
    """``hosts`` whose patches in ``region`` [batch, patches] show the same patches of ``donors``."""

    batch, _, height, width = hosts.shape
    pixels = region.view(batch, 1, height // patch_size, width // patch_size).float()
    pixels = F.interpolate(pixels, scale_factor=patch_size, mode="nearest").to(hosts.dtype)
    return hosts * (1 - pixels) + donors * pixels


@torch.no_grad()
def panel_deltas(token_fn, hosts: torch.Tensor, donors: torch.Tensor, panel: Panel, patch_size: int,
                 batch_size: int = 16, device: str = "cpu") -> dict[str, list[torch.Tensor]]:
    """Per pair, the deltas [n_i, dim] at the chosen block for the near, far and no-op edits.

    ``token_fn(images)`` returns last-layer tokens [batch, patches, dim]. The no-op pastes the host onto
    itself in the far region and runs in reversed batch order, so it repeats the pipeline end to end.
    """

    result = {"near": [], "far": [], "noop": []}
    for start in range(0, len(panel), batch_size):
        stop = min(start + batch_size, len(panel))
        host = hosts[start:stop].to(device)
        donor = donors[start:stop].to(device)
        chosen = panel.chosen[start:stop]
        near_region = panel.near[start:stop].to(device)
        far_region = panel.far[start:stop].to(device)
        clean = layer_normed(token_fn(host)).cpu()
        near = layer_normed(token_fn(paste(host, donor, near_region, patch_size))).cpu()
        far = layer_normed(token_fn(paste(host, donor, far_region, patch_size))).cpu()
        noop = layer_normed(token_fn(paste(host, host, far_region, patch_size).flip(0))).flip(0).cpu()
        for row in range(stop - start):
            where = chosen[row]
            result["near"].append(near[row, where] - clean[row, where])
            result["far"].append(far[row, where] - clean[row, where])
            result["noop"].append(noop[row, where] - clean[row, where])
    return result


def second_moment(deltas: list[torch.Tensor]) -> torch.Tensor:
    stacked = torch.cat(deltas).double()
    return stacked.T @ stacked / max(len(stacked), 1)


def generalized_top_basis(c_far: torch.Tensor, c_near: torch.Tensor, rank: int = RANK, reg: float = REG
                          ) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthonormal basis [dim, rank] of the top generalized eigenvectors of (C_far, C_near + eps I)."""

    c_far, c_near = c_far.double(), c_near.double()
    dim = c_far.shape[0]
    eps = reg * float(torch.trace(c_near)) / dim
    eps = eps if eps > 0 else reg
    lower = torch.linalg.cholesky(c_near + eps * torch.eye(dim, dtype=torch.float64))
    half = torch.linalg.solve_triangular(lower, c_far, upper=False)
    whitened = torch.linalg.solve_triangular(lower, half.T, upper=False).T
    values, vectors = torch.linalg.eigh((whitened + whitened.T) / 2)
    top = vectors[:, -rank:].flip(-1)
    directions = torch.linalg.solve_triangular(lower.T, top, upper=True)
    return orthonormalize(directions).float(), values[-rank:].flip(0).float()


def orthonormalize(matrix: torch.Tensor) -> torch.Tensor:
    """Q of the QR decomposition with a positive diagonal of R: a deterministic orthonormal basis."""

    q, r = torch.linalg.qr(matrix)
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1
    return q * signs


def haar_basis(dim: int, rank: int, seed: int) -> torch.Tensor:
    """A Haar-random orthonormal basis [dim, rank] from a fixed seed."""

    gaussian = torch.randn(dim, rank, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return orthonormalize(gaussian).float()


def drift_per_coordinate(delta: torch.Tensor, basis: torch.Tensor) -> dict[str, float]:
    """Mean over tokens of projected, orthogonal and total squared drift, per coordinate of each space."""

    delta = delta.double()
    dim, rank = basis.shape
    projected = (delta @ basis.double()).pow(2).sum(dim=-1)
    total = delta.pow(2).sum(dim=-1)
    return {"projected": float(projected.mean()) / rank, "orthogonal": float((total - projected).mean()) / (dim - rank),
            "total": float(total.mean()) / dim}


def projected_drift_penalty(edited: torch.Tensor, clean: torch.Tensor, positions: torch.Tensor,
                            basis: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """Mean projected squared drift per coordinate over ``positions`` [batch, patches].

    ``edited`` and ``clean`` are layer-normed tokens [batch, patches, dim]; ``clean`` is detached here.
    Only ``B^T delta`` enters the penalty; the orthogonal and total drift are logged.
    """

    with torch.autocast(device_type=edited.device.type, enabled=False):
        delta = edited.float() - clean.detach().float()
        basis = basis.to(delta.device, delta.dtype)
        dim, rank = basis.shape
        weights = positions.to(delta.device).float()
        tokens = weights.sum().clamp_min(1)
        projected = (delta @ basis).pow(2).sum(dim=-1)
        penalty = (projected * weights).sum() / (tokens * rank)
    with torch.no_grad():
        total = delta.pow(2).sum(dim=-1)
        logs = {"drift_projected": float(penalty),
                "drift_orthogonal": float(((total - projected) * weights).sum() / (tokens * (dim - rank))),
                "drift_total": float((total * weights).sum() / (tokens * dim)),
                "drift_tokens": float(tokens)}
    return penalty, logs


def bootstrap_ci(statistic, count: int, resamples: int = BOOTSTRAP, seed: int = 0, level: float = CI
                 ) -> tuple[float, float]:
    """Percentile interval of ``statistic(indices)`` over image resamples."""

    if count < 2:
        return float("nan"), float("nan")
    generator = torch.Generator().manual_seed(seed)
    values = torch.tensor([statistic(torch.randint(0, count, (count,), generator=generator))
                           for _ in range(resamples)], dtype=torch.float64)
    values = values[torch.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    tail = (1 - level) / 2
    return float(torch.quantile(values, tail)), float(torch.quantile(values, 1 - tail))


def finite(*values: float) -> bool:
    return all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)
