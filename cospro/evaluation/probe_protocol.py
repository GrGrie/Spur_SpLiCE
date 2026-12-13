"""Which training rows a linear probe fits on, and how much of the species range those rows cover.

The legacy probe subsets ``cb_train`` and ``ds_train`` keep the *first* rows of every (class, background)
group in file order. The Waterbirds metadata is sorted by CUB species, so the legacy subsets keep whole
species and drop others: ``cb_train`` covers 47 of the 154 land-bird species and ``ds_train`` 37, and
about 70 % of the land-bird test images show a species the probe never saw. This module draws the same
per-group quotas uniformly at random under fixed seeds, fits on the full training split (no group
metadata) and splits accuracy by whether a test image's species occurred in the probe's training rows.

Group ids follow the project's convention ``background + 2 * class``: landbird on land, landbird on
water, waterbird on land, waterbird on water.
"""

from __future__ import annotations

import math

import torch

from cospro.evaluation.logistic_probe import fit_logistic_probe
from cospro.methods.partial_finetune import logistic_logits

GROUPS = 4


def group_ids(labels: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
    return background.long() + 2 * labels.long()


def first_rows(groups: torch.Tensor, quotas: list[int]) -> torch.Tensor:
    """The first ``quotas[g]`` rows of every group in row order: the legacy selection."""

    rows = [torch.nonzero(groups == group).reshape(-1)[:count] for group, count in enumerate(quotas)]
    return torch.cat(rows).sort().values


def random_rows(groups: torch.Tensor, quotas: list[int], generator: torch.Generator) -> torch.Tensor:
    """``quotas[g]`` rows of every group drawn uniformly without replacement."""

    rows = []
    for group, count in enumerate(quotas):
        members = torch.nonzero(groups == group).reshape(-1)
        if count > len(members):
            raise ValueError(f"Group {group} has {len(members)} rows; quota {count}.")
        rows.append(members[torch.randperm(len(members), generator=generator)[:count]])
    return torch.cat(rows).sort().values


def scaled_quotas(quotas: list[int], total: int) -> list[int]:
    """``quotas`` rescaled to sum to ``total`` (largest remainders), keeping every group at least 1."""

    exact = torch.tensor(quotas, dtype=torch.float64) * total / sum(quotas)
    scaled = exact.floor().long().clamp_min(1)
    shortfall = total - int(scaled.sum())
    if shortfall > 0:
        scaled[torch.argsort(exact - exact.floor(), descending=True)[:shortfall]] += 1
    return scaled.tolist()


def probe_protocols(groups: torch.Tensor, legacy: dict[str, torch.Tensor], draws: int, seed: int = 0
                    ) -> dict[str, list[torch.Tensor]]:
    """Training rows of every protocol: a list of row sets (one per draw for the randomized ones).

    ``legacy`` maps ``cb`` and ``ds`` to the rows of the legacy subsets; their per-group counts are the
    quotas the randomized draws reuse. ``small_biased`` draws as many rows as ``ds`` with the class and
    background proportions of ``cb``, so a biased and a balanced fit of the same size can be compared.
    Draws use fixed seeds and are shared by every checkpoint and readout.
    """

    quotas = {name: torch.bincount(groups[rows], minlength=GROUPS).tolist() for name, rows in legacy.items()}
    small = scaled_quotas(quotas["cb"], sum(quotas["ds"]))
    protocols: dict[str, list[torch.Tensor]] = {"full_train": [torch.arange(len(groups))]}
    for offset, (name, quota) in enumerate((("cb", quotas["cb"]), ("ds", quotas["ds"]), ("small_biased", small))):
        if name in legacy:
            protocols[f"legacy_{name}"] = [legacy[name]]
        generator = torch.Generator().manual_seed(seed + 1000 * (offset + 1))
        protocols[f"random_{name}"] = [random_rows(groups, quota, generator) for _ in range(draws)]
    return protocols


def species_coverage(species: list[str], labels: torch.Tensor, rows: torch.Tensor) -> list[set[str]]:
    """Per class, the species present among ``rows``."""

    seen: list[set[str]] = [set(), set()]
    for row in rows.tolist():
        seen[int(labels[row])].add(species[row])
    return seen


def group_scores(predictions: torch.Tensor, labels: torch.Tensor, groups: torch.Tensor) -> dict:
    correct = (predictions == labels).double()
    per_group = []
    for group in range(GROUPS):
        members = groups == group
        per_group.append(100 * float(correct[members].mean()) if members.any() else math.nan)
    valid = [value for value in per_group if not math.isnan(value)]
    return {"accuracy": 100 * float(correct.mean()), "worst_group_accuracy": min(valid),
            "group_mean_accuracy": sum(valid) / len(valid), "group_accuracy": per_group}


def fit_and_score(train_x: torch.Tensor, train_y: torch.Tensor, rows: torch.Tensor, eval_x: torch.Tensor,
                  eval_y: torch.Tensor, eval_groups: torch.Tensor, l2: float, standardize: bool = True,
                  train_species: list[str] | None = None, eval_species: list[str] | None = None) -> dict:
    """One probe on ``train_x[rows]`` scored per group on the evaluation split.

    With species lists, ``species`` holds per group the accuracy on images whose species the probe's
    rows contained (``seen``) and on the rest (``unseen``), with counts.
    """

    parameters: dict = {}
    fit_logistic_probe(train_x[rows], train_y[rows], train_x[rows[:2]], train_y[rows[:2]], num_classes=2, l2=l2,
                       parameters=parameters, standardize=standardize, verbose=False)
    predictions = logistic_logits(parameters, eval_x).argmax(dim=1)
    result = group_scores(predictions, eval_y, eval_groups)
    if train_species is not None and eval_species is not None:
        seen = species_coverage(train_species, train_y, rows)
        known = torch.tensor([eval_species[i] in seen[int(eval_y[i])] for i in range(len(eval_y))])
        correct = (predictions == eval_y).double()
        breakdown = {}
        for group in range(GROUPS):
            members = eval_groups == group
            entry = {}
            for name, mask in (("seen", members & known), ("unseen", members & ~known)):
                count = int(mask.sum())
                entry[name] = {"n": count, "accuracy": 100 * float(correct[mask].mean()) if count else None}
            breakdown[str(group)] = entry
        result["species"] = breakdown
        result["species_covered"] = [len(values) for values in seen]
    return result


def summarize(results: list[dict]) -> dict:
    """Mean and standard deviation over draws of the headline numbers, plus the per-draw values."""

    def stats(values: list[float]) -> dict:
        tensor = torch.tensor(values, dtype=torch.float64)
        return {"mean": round(float(tensor.mean()), 2),
                "std": round(float(tensor.std()), 2) if len(values) > 1 else 0.0}

    summary = {key: stats([result[key] for result in results])
               for key in ("worst_group_accuracy", "group_mean_accuracy", "accuracy")}
    summary["group_accuracy"] = [stats([result["group_accuracy"][g] for result in results])["mean"]
                                 for g in range(GROUPS)]
    summary["draws"] = len(results)
    summary["per_draw_wga"] = [round(result["worst_group_accuracy"], 2) for result in results]
    if "species" in results[0]:
        summary["species_covered"] = [stats([result["species_covered"][c] for result in results])["mean"]
                                      for c in range(2)]
        species = {}
        for group in map(str, range(GROUPS)):
            species[group] = {}
            for kind in ("seen", "unseen"):
                accuracies = [r["species"][group][kind]["accuracy"] for r in results
                              if r["species"][group][kind]["accuracy"] is not None]
                species[group][kind] = {
                    "n_mean": round(sum(r["species"][group][kind]["n"] for r in results) / len(results), 1),
                    "accuracy": round(sum(accuracies) / len(accuracies), 2) if accuracies else None}
        summary["species"] = species
    return summary
