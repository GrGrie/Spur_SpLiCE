"""Spectral measures of how many directions a set of features uses: dimensional collapse of an encoder.

Every function takes features [samples, dim] and works on the singular values of the centred matrix (RankMe
uses the raw matrix, as Garrido et al. define it). For the I-JEPA teacher, the inputs are the EMA target
encoder's mean-pooled image vectors or its individual patch tokens.

``effective_rank``       Roy and Vetterli (2007): exp of the entropy of the normalized squared singular values
                         (eigenvalues of the covariance). ``cospro.methods.context_invariance.effective_rank``.
``rankme``               Garrido et al. (ICML 2023): exp of the entropy of the L1-normalized singular values of
                         the uncentred features (plus 1e-7), the label-free predictor of downstream accuracy.
``participation_ratio``  (sum lambda)^2 / sum lambda^2 of the covariance eigenvalues lambda.
``stable_rank``          sum lambda / max lambda.
``numerical_rank``       eigenvalues above 1e-3 times the largest one.
``alpha_req``            Agrawal et al. (NeurIPS 2022): slope of the log eigenvalue against log index, fitted
                         over the first ``min(dim, samples) - 1`` eigenvalues; smaller alpha = flatter spectrum.
``top1_share``, ``top10_share``  share of the total variance in the first 1 and 10 eigen-directions.
``mean_feature_std``     mean over dimensions of the per-dimension standard deviation (complete collapse -> 0).
"""

from __future__ import annotations

import math

import torch

from cospro.methods.context_invariance import effective_rank


def covariance_spectrum(features: torch.Tensor) -> torch.Tensor:
    """Eigenvalues of the sample covariance, descending, float64."""

    centred = features.double() - features.double().mean(dim=0, keepdim=True)
    return (torch.linalg.svdvals(centred) ** 2) / max(1, len(features) - 1)


def rankme(features: torch.Tensor, epsilon: float = 1e-7) -> float:
    singular = torch.linalg.svdvals(features.double())
    p = singular / singular.sum().clamp_min(1e-12) + epsilon
    return float(torch.exp(-(p * p.log()).sum()))


def alpha_req(eigenvalues: torch.Tensor) -> float:
    values = eigenvalues[eigenvalues > eigenvalues[0] * 1e-12]
    if len(values) < 3:
        return math.nan
    values = values[:-1]
    x = torch.log(torch.arange(1, len(values) + 1, dtype=torch.float64))
    y = torch.log(values)
    x_centred = x - x.mean()
    return float(-(x_centred * (y - y.mean())).sum() / (x_centred ** 2).sum())


@torch.no_grad()
def spectrum_metrics(features: torch.Tensor) -> dict[str, float]:
    """All measures above for one feature matrix [samples, dim]."""

    features = features.detach().cpu().double()
    if features.ndim != 2 or len(features) < 2:
        raise ValueError("spectrum_metrics needs features [samples >= 2, dim].")
    eigenvalues = covariance_spectrum(features)
    total = float(eigenvalues.sum())
    largest = float(eigenvalues[0]) if len(eigenvalues) else 0.0
    return {
        "samples": int(features.shape[0]),
        "dim": int(features.shape[1]),
        "effective_rank": round(effective_rank(features), 3),
        "rankme": round(rankme(features), 3),
        "participation_ratio": round(total ** 2 / float((eigenvalues ** 2).sum()), 3) if total > 0 else 0.0,
        "stable_rank": round(total / largest, 3) if largest > 0 else 0.0,
        "numerical_rank": int((eigenvalues > largest * 1e-3).sum()) if largest > 0 else 0,
        "alpha_req": round(alpha_req(eigenvalues), 4) if largest > 0 else math.nan,
        "top1_share": round(largest / total, 4) if total > 0 else math.nan,
        "top10_share": round(float(eigenvalues[:10].sum()) / total, 4) if total > 0 else math.nan,
        "mean_feature_std": round(float(features.std(dim=0).mean()), 6),
    }


@torch.no_grad()
def teacher_rank_report(pooled: torch.Tensor, tokens: torch.Tensor | None = None, max_tokens: int = 8192,
                        seed: int = 0) -> dict[str, dict[str, float]]:
    """Spectrum measures of a teacher's mean-pooled image vectors [images, dim] and, when given, of its patch
    tokens [images, patches, dim] (all patches of all images, subsampled to ``max_tokens`` with ``seed``)."""

    report = {"image": spectrum_metrics(pooled)}
    if tokens is not None:
        flat = tokens.reshape(-1, tokens.shape[-1])
        if len(flat) > max_tokens:
            flat = flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(seed))[:max_tokens]]
        report["token"] = spectrum_metrics(flat)
    return report
