"""Measures of how a spurious cue moves image features: the same images encoded with and without the cue.

Every function takes paired feature matrices: row ``i`` of ``clean`` and of ``cued`` encode the same image.
All computations run in float64 on the device of the inputs.
"""

from __future__ import annotations

import torch


def cosine_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine similarity of every row of ``a`` with the same row of ``b``."""

    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=1)


def random_pair_distance(features: torch.Tensor, pairs: int, generator: torch.Generator) -> float:
    """Mean Euclidean distance between two different images drawn at random."""

    n = len(features)
    first = torch.randint(n, (pairs,), generator=generator)
    offset = torch.randint(1, n, (pairs,), generator=generator)
    second = (first + offset) % n
    x = features.double()
    return float((x[first.to(x.device)] - x[second.to(x.device)]).norm(dim=1).mean())


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear centred kernel alignment (Kornblith et al., ICML 2019) of two feature sets of the same images."""

    x = x.double() - x.double().mean(0)
    y = y.double() - y.double().mean(0)
    cross = (y.T @ x).norm() ** 2
    return float(cross / ((x.T @ x).norm() * (y.T @ y).norm()))


def nearest_neighbours(features: torch.Tensor, k: int, chunk: int = 2048) -> torch.Tensor:
    """Indices [n, k] of every row's ``k`` nearest other rows by cosine similarity."""

    x = torch.nn.functional.normalize(features.float(), dim=1)
    result = []
    for start in range(0, len(x), chunk):
        similarity = x[start:start + chunk] @ x.T
        rows = torch.arange(start, min(start + chunk, len(x)), device=x.device)
        similarity[torch.arange(len(rows), device=x.device), rows] = -float("inf")
        result.append(similarity.topk(k, dim=1).indices)
    return torch.cat(result)


def neighbour_overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean share of each row's neighbours in ``a`` that are also among its neighbours in ``b``."""

    k = a.shape[1]
    shared = (a.unsqueeze(2) == b.unsqueeze(1)).any(dim=2).sum(dim=1)
    return float(shared.double().mean() / k)


def neighbour_agreement(neighbours: torch.Tensor, values: torch.Tensor) -> float:
    """Mean share of each row's neighbours that carry the row's own value (class or line colour)."""

    values = values.to(neighbours.device)
    return float((values[neighbours] == values.unsqueeze(1)).double().mean())


def explained_by_attribute(shifts: torch.Tensor, attribute: torch.Tensor) -> float:
    """Share of the shifts' squared length that the mean shift of their attribute value explains.

    1 means the cue adds one fixed vector per value; 0 means its effect depends only on the image.
    """

    shifts = shifts.double()
    residual = shifts.clone()
    for value in attribute.unique():
        rows = attribute == value
        residual[rows] -= shifts[rows].mean(0)
    return float(1 - residual.pow(2).sum() / shifts.pow(2).sum())


def probe_subspace(parameters: dict) -> torch.Tensor:
    """Orthonormal basis [features, classes - 1] of the directions a fitted logistic probe reads.

    The probe standardizes features first, so its directions in the raw space are ``weight / scale``.
    Softmax ignores a shift shared by all classes, so the class-mean direction is removed.
    """

    weight = parameters["weight"].double() / parameters["scale"].double()
    weight = weight - weight.mean(0, keepdim=True)
    basis, _ = torch.linalg.qr(weight.T)
    return basis[:, : weight.shape[0] - 1]


def share_in_subspace(shifts: torch.Tensor, basis: torch.Tensor) -> float:
    """Share of the shifts' total squared length that lies in the span of ``basis``."""

    shifts = shifts.double()
    basis = basis.to(shifts.device)
    return float((shifts @ basis).pow(2).sum() / shifts.pow(2).sum())


def effective_rank(features: torch.Tensor) -> float:
    """Exponential of the entropy of the normalized singular values of the centred features (Roy and Vetterli, 2007)."""

    x = features.double() - features.double().mean(0)
    singular = torch.linalg.svdvals(x)
    p = singular / singular.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))
