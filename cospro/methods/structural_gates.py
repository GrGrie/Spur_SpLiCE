"""Frozen gates of the structural pilot: statistics and fixed decision rules for ideas 2 and 3.

Each gate returns its own decision. A gate passes only when every rule holds on valid evidence; too few
valid pairs, a non-finite interval or a missing model fails it with the reason. Images are the unit of
uncertainty: intervals come from bootstrap resamples of panel pairs.

Idea 2 (block-relative loss). On frozen A's layer-normed EMA target tokens at the chosen block, the
coherent share of an edit's drift is n * ||mean delta||^2 / sum ||delta_i||^2. The gate passes when far
edits make the block shift together reliably more than local (near) edits do and the coherent far shift
is non-negligible and above the no-op noise.

Idea 3 (direction-selective drift). On held-out hosts and donors, the far/near ratio of projected drift in
the fitted basis must beat every Haar-random basis of the same rank, with a projected far drift above
noise and comparable to the random bases', at the official initialization and at frozen A.
"""

from __future__ import annotations

import torch

from cospro.methods.block_relative import coherence_fraction
from cospro.methods.drift_subspace import (
    BOOTSTRAP, IDEA2_RULE, IDEA3_RULE, RANDOM_BASIS_SEED, bootstrap_ci, finite, haar_basis,
)


def _quantile(values: list[float], level: float) -> float:
    return float(torch.quantile(torch.tensor(values, dtype=torch.float64), level)) if values else float("nan")


def per_coordinate_energy(delta: torch.Tensor) -> float:
    return float(delta.double().pow(2).sum(dim=-1).mean()) / delta.shape[-1] if len(delta) else float("nan")


def idea2_gate(deltas: dict[str, list[torch.Tensor]], rule: dict = IDEA2_RULE, resamples: int = BOOTSTRAP,
               seed: int = 0) -> dict:
    """Coherence of far against near (local) drift on the chosen blocks and the fixed decision."""

    noop = [per_coordinate_energy(delta) for delta in deltas["noop"]]
    noop_q95 = _quantile(noop, 0.95)
    floor = max(rule["floor_absolute"], rule["floor_noise_multiple"] * (noop_q95 if finite(noop_q95) else 0.0))
    rows, excluded = [], {"small_block": 0, "near_zero_far": 0, "near_zero_near": 0}
    for far, near in zip(deltas["far"], deltas["near"]):
        count, dim = far.shape
        if count < 2:
            excluded["small_block"] += 1
            continue
        c_far, energy_far = coherence_fraction(far)
        c_near, energy_near = coherence_fraction(near)
        threshold = count * dim * floor
        if energy_far <= threshold:
            excluded["near_zero_far"] += 1
            continue
        if energy_near <= threshold:
            excluded["near_zero_near"] += 1
            continue
        rows.append({"coherence_far": c_far, "coherence_near": c_near,
                     "coherent_far": float(far.double().mean(dim=0).pow(2).sum()) / dim,
                     "coherent_near": float(near.double().mean(dim=0).pow(2).sum()) / dim,
                     "raw_far": energy_far / (count * dim), "raw_near": energy_near / (count * dim)})
    attempted = len(deltas["far"])
    stats = {"attempted_pairs": attempted, "valid_pairs": len(rows), "excluded": excluded,
             "noop_drift_mean": sum(noop) / len(noop) if noop else float("nan"), "noop_drift_q95": noop_q95,
             "denominator_floor_per_coordinate": floor}
    for key in ("coherence_far", "coherence_near", "coherent_far", "coherent_near", "raw_far", "raw_near"):
        stats[f"{key}_mean"] = sum(row[key] for row in rows) / len(rows) if rows else float("nan")
    gaps = torch.tensor([row["coherence_far"] - row["coherence_near"] for row in rows], dtype=torch.float64)
    stats["gap_mean"] = float(gaps.mean()) if len(gaps) else float("nan")
    stats["gap_ci"] = list(bootstrap_ci(lambda index: float(gaps[index].mean()), len(gaps), resamples, seed))
    coherent = torch.tensor([row["coherent_far"] for row in rows], dtype=torch.float64)
    stats["coherent_far_ci"] = list(bootstrap_ci(lambda index: float(coherent[index].mean()), len(coherent),
                                                 resamples, seed + 1))

    reasons = []
    if len(rows) < rule["min_valid_images"] or len(rows) < rule["min_valid_share"] * max(attempted, 1):
        reasons.append("too_few_valid_pairs")
    lower = stats["gap_ci"][0]
    if not finite(lower, stats["coherent_far_mean"], stats["noop_drift_mean"]):
        reasons.append("inconclusive_non_finite")
    else:
        if lower <= rule["min_gap_lower"]:
            reasons.append("far_coherence_not_reliably_above_local")
        if stats["coherent_far_mean"] <= rule["min_far_coherent"]:
            reasons.append("coherent_far_shift_negligible")
        if stats["coherent_far_mean"] <= rule["noise_multiple"] * stats["noop_drift_mean"]:
            reasons.append("coherent_far_shift_within_noise")
    return {"statistics": stats, "rule": rule, "passed": not reasons, "reasons": reasons}


def _per_image(deltas: list[torch.Tensor], basis: torch.Tensor) -> torch.Tensor:
    """Mean over tokens of ||B^T delta||^2 / rank for each image."""

    basis = basis.double()
    return torch.tensor([float((delta.double() @ basis).pow(2).sum(dim=-1).mean()) / basis.shape[1]
                         for delta in deltas], dtype=torch.float64)


def subspace_statistics(deltas: dict[str, list[torch.Tensor]], basis: torch.Tensor, resamples: int = BOOTSTRAP,
                        seed: int = 0, with_ci: bool = True) -> dict:
    """Far/near ratio of projected drift (ratio of image means), its CI and the drift per coordinate."""

    far, near, noop = (_per_image(deltas[key], basis) for key in ("far", "near", "noop"))
    dim, rank = basis.shape
    total_far = torch.tensor([per_coordinate_energy(delta) for delta in deltas["far"]], dtype=torch.float64)
    total_near = torch.tensor([per_coordinate_energy(delta) for delta in deltas["near"]], dtype=torch.float64)
    ratio = float(far.mean() / near.mean()) if len(far) and float(near.mean()) > 0 else float("nan")
    result = {"pairs": len(far), "far_near_ratio": ratio,
              "far_projected": float(far.mean()) if len(far) else float("nan"),
              "near_projected": float(near.mean()) if len(near) else float("nan"),
              "noop_projected": float(noop.mean()) if len(noop) else float("nan"),
              "far_total": float(total_far.mean()) if len(far) else float("nan"),
              "near_total": float(total_near.mean()) if len(near) else float("nan")}
    if len(far):
        result["far_orthogonal"] = (result["far_total"] * dim - result["far_projected"] * rank) / (dim - rank)
        result["near_orthogonal"] = (result["near_total"] * dim - result["near_projected"] * rank) / (dim - rank)
    if with_ci:
        result["far_near_ratio_ci"] = list(bootstrap_ci(
            lambda index: float(far[index].mean() / near[index].mean().clamp_min(1e-30)), len(far), resamples, seed))
    return result


def idea3_gate(verify: dict[str, dict[str, list[torch.Tensor]]], basis: torch.Tensor, rule: dict = IDEA3_RULE,
               resamples: int = BOOTSTRAP, seed: int = 0) -> dict:
    """Held-out test of ``basis`` against Haar-random bases at every model of ``rule['models']``."""

    dim, rank = basis.shape
    randoms = [haar_basis(dim, rank, RANDOM_BASIS_SEED + index) for index in range(rule["random_bases"])]
    per_model, reasons = {}, []
    for model in rule["models"]:
        if model not in verify:
            reasons.append(f"{model}:missing")
            continue
        selected = subspace_statistics(verify[model], basis, resamples, seed)
        controls = [subspace_statistics(verify[model], random, with_ci=False) for random in randoms]
        random_ratios = [control["far_near_ratio"] for control in controls]
        random_far = [control["far_projected"] for control in controls]
        checks = {}
        lower = selected["far_near_ratio_ci"][0]
        valid = selected["pairs"] >= rule["min_valid_images"] and finite(
            lower, selected["far_projected"], selected["noop_projected"], *random_ratios, *random_far)
        checks["enough_valid_pairs"] = selected["pairs"] >= rule["min_valid_images"]
        checks["finite"] = valid
        if valid:
            random_far_mean = sum(random_far) / len(random_far)
            checks["ratio_lower_above_random_max"] = lower > max(random_ratios)
            checks["far_above_noise"] = selected["far_projected"] > max(
                rule["noise_multiple"] * selected["noop_projected"], rule["floor_absolute"])
            checks["far_vs_random"] = selected["far_projected"] >= rule["min_far_vs_random"] * random_far_mean
        model_passed = all(checks.values()) and len(checks) == 5
        reasons += [f"{model}:{name}" for name, ok in checks.items() if not ok]
        per_model[model] = {"selected": selected, "random_ratios": random_ratios, "random_far_projected": random_far,
                            "random_ratio_max": max(random_ratios) if random_ratios else float("nan"),
                            "checks": checks, "passed": model_passed}
    passed = not reasons and all(per_model.get(model, {}).get("passed") for model in rule["models"])
    return {"per_model": per_model, "rule": rule, "random_basis_seeds": [RANDOM_BASIS_SEED + index for index in
                                                                         range(rule["random_bases"])],
            "passed": passed, "reasons": reasons}
