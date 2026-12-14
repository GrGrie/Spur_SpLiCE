"""Compare encoders on one panel of images: neighbourhoods, paired clean-to-lined shift, linear readability.

Every function takes feature matrices whose rows are the same images in the same order. Neighbours are the
``k`` most cosine-similar other images (the image itself excluded), as in
``cospro.cli.ijepa_representation_shift``.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from cospro.evaluation.logistic_probe import fit_logistic_probe
from cospro.evaluation.representation_shift import (
    cosine_rows, effective_rank, explained_by_attribute, linear_cka, nearest_neighbours, neighbour_overlap,
    random_pair_distance,
)
from cospro.methods.partial_finetune import logistic_logits


def row_agreement(neighbours: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Per image: share of its neighbours that carry its own value. float64 [n]."""

    values = values.to(neighbours.device)
    return (values[neighbours] == values.unsqueeze(1)).double().mean(dim=1).cpu()


def chance_agreement(values: torch.Tensor) -> float:
    """Expected neighbour agreement if neighbours were other images drawn uniformly: mean of (n_v - 1)/(n - 1)."""

    values = values.cpu().long()
    counts = torch.bincount(values).double()
    n = len(values)
    return float(((counts[values] - 1) / (n - 1)).mean())


def mean_with_ci(values: torch.Tensor) -> dict:
    """Mean and a normal-approximation 95 % interval over images."""

    values = values.double()
    mean = float(values.mean())
    half = 1.96 * float(values.std(correction=1)) / math.sqrt(len(values)) if len(values) > 1 else float("nan")
    return {"mean": round(mean, 4), "ci95": [round(mean - half, 4), round(mean + half, 4)], "n": len(values)}


def neighbourhoods(features: torch.Tensor, labels: torch.Tensor, colors: torch.Tensor, k: int, device: str
                   ) -> tuple[dict, torch.Tensor, dict[str, torch.Tensor]]:
    """Same-class and same-line-colour rates of the k nearest neighbours with their chance levels."""

    neighbours = nearest_neighbours(features.to(device), k).cpu()
    rows = {"class": row_agreement(neighbours, labels), "line_color": row_agreement(neighbours, colors)}
    report = {name: mean_with_ci(values) | {"chance": round(chance_agreement(target), 4)}
              for (name, values), target in zip(rows.items(), (labels, colors))}
    return report, neighbours, rows


def paired_shift(clean: torch.Tensor, lined: torch.Tensor, colors: torch.Tensor, clean_nn: torch.Tensor,
                 lined_nn: torch.Tensor, pairs: int, seed: int) -> dict:
    """How the line moves each image: same encoder, same image, clean against lined."""

    shift = lined.double() - clean.double()
    pair_distance = random_pair_distance(clean, pairs, torch.Generator().manual_seed(seed))
    return {
        "cosine": round(float(cosine_rows(clean, lined).mean()), 4),
        "relative_shift": round(float((shift.norm(dim=1) / clean.double().norm(dim=1)).mean()), 4),
        "shift_over_pair_distance": round(float(shift.norm(dim=1).mean()) / pair_distance, 4),
        "mean_pair_distance": round(pair_distance, 4),
        "common_direction_per_color": round(explained_by_attribute(shift, colors), 4),
        "neighbour_overlap": round(neighbour_overlap(clean_nn, lined_nn), 4),
        "linear_cka": round(linear_cka(clean, lined), 4),
    }


def probe(features: torch.Tensor, targets: torch.Tensor, fit: torch.Tensor, num_classes: int, l2: float) -> dict:
    """A logistic probe fitted on the ``fit`` rows and scored on the others, with its chance references."""

    held = ~fit
    eval_targets = targets[held]
    counts = torch.bincount(eval_targets, minlength=num_classes)
    report = {"fit_images": int(fit.sum()), "eval_images": int(held.sum()), "chance": round(1 / num_classes, 4),
              "majority": round(float(counts.max()) / max(1, int(held.sum())), 4), "l2": l2}
    parameters: dict = {}
    try:
        _, convergence = fit_logistic_probe(features[fit], targets[fit], features[held], eval_targets,
                                            num_classes=num_classes, l2=l2, parameters=parameters, verbose=False)
    except RuntimeError as error:  # a non-converged probe is reported, not hidden
        return report | {"accuracy": None, "converged": False, "error": str(error)}
    predictions = logistic_logits(parameters, features[held]).argmax(dim=1)
    correct = int((predictions == eval_targets).sum())
    return report | {"accuracy": round(correct / len(eval_targets), 4), "correct": correct,
                     "converged": bool(convergence["converged"])}


def compare_encoder(clean: torch.Tensor, lined: torch.Tensor, labels: torch.Tensor, colors: torch.Tensor,
                    fit: torch.Tensor, k: int, l2: float, pairs: int, seed: int, device: str,
                    num_classes: int = 10) -> tuple[dict, dict[str, dict[str, torch.Tensor]]]:
    """Every measure of one encoder on the clean and the lined panel of the same images."""

    clean_report, clean_nn, clean_rows = neighbourhoods(clean, labels, colors, k, device)
    lined_report, lined_nn, lined_rows = neighbourhoods(lined, labels, colors, k, device)
    report = {
        "neighbours": {"k": k, "clean": clean_report, "lined": lined_report},
        "shift": paired_shift(clean, lined, colors, clean_nn, lined_nn, pairs, seed),
        "probes": {
            "line_color_from_lined": probe(lined, colors, fit, num_classes, l2),
            "line_color_from_clean": probe(clean, colors, fit, num_classes, l2),
            "class_from_clean": probe(clean, labels, fit, num_classes, l2),
            "class_from_lined": probe(lined, labels, fit, num_classes, l2),
        },
        "effective_rank": {"clean": round(effective_rank(clean), 1), "lined": round(effective_rank(lined), 1)},
        "feature_norm": {"clean": round(float(clean.double().norm(dim=1).mean()), 4),
                         "lined": round(float(lined.double().norm(dim=1).mean()), 4)},
    }
    return report, {"clean": clean_rows, "lined": lined_rows}


def paired_difference(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Per-image ``b - a`` with its mean and 95 % interval (the same images under two encoders)."""

    return mean_with_ci(b.double() - a.double())


def joint_pca(blocks: list[torch.Tensor], components: int = 2) -> dict:
    """One PCA fitted on the stacked rows of ``blocks``: shared mean and axes for every projected set."""

    stacked = torch.cat([block.double() for block in blocks])
    mean = stacked.mean(dim=0)
    centred = stacked - mean
    covariance = centred.T @ centred / (len(centred) - 1)
    values, vectors = torch.linalg.eigh(covariance)
    order = values.argsort(descending=True)
    values, vectors = values[order], vectors[:, order]
    # A deterministic sign: the largest-magnitude loading of each axis is positive.
    signs = torch.sign(vectors.gather(0, vectors.abs().argmax(dim=0, keepdim=True)))
    vectors = vectors * signs
    total = float(values.clamp_min(0).sum())
    return {"mean": mean, "axes": vectors[:, :components],
            "explained": [round(float(v) / total, 4) for v in values[:components]], "fit_rows": len(stacked)}


def project(features: torch.Tensor, pca: dict) -> np.ndarray:
    return ((features.double() - pca["mean"]) @ pca["axes"]).numpy()
