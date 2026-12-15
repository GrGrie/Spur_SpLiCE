"""Two follow-ups of the colour-pull diagnostic on frozen I-JEPA CIFAR features: colour erasure and a correlation sweep.

    python -m cospro.cli.ijepa_cifar_colour_followups \\
        --compare_dir outputs/reports/ijepa_cifar_line_pair/seed_00/eval_job25957348 \\
        --features <local copy of that run's features.pt>

Runs on the local PC (CPU). Reads the clean and lined panel of ``cospro.cli.ijepa_cifar_line_eval`` and reuses the
fit/held-out halves of ``cospro.cli.ijepa_cifar_colour_shift`` (same ``--seed``, same ``--splits``). Every head is
fitted on lined features of the fit half (the diagnostic split, test images) and scored on the held-out half; these
heads never saw the Spur-CIFAR10 training set and report no WGA.

Erasure. A LEACE eraser (Belrose et al., 2023) removes every linear trace of the line colour from the features:
``x' = x - W⁺ P W (x - μ)``, with ``W`` the inverse square root of the feature covariance and ``P`` the projection
onto the whitened cross-covariance with the one-hot colour. Two estimates, both on the fit half:

``decorrelated``  every fit-half row with equal weight per (class, colour) group: colour independent of class.
``correlated``    the biased weights (95 % on aligned groups): what an eraser estimated on Spur-CIFAR10-like
                  data sees, where the colour also predicts the class.

For no eraser and each estimate: the biased head (``--aligned_share`` 0.95) with its extra flips toward the
colour's class, accuracy on aligned and misaligned held-out images and overall, plus a colour probe (unweighted
logistic, line colour as target) on the erased features to confirm the erasure.

Sweep. The biased head fitted with ``--shares`` of its weight on aligned groups (0.1 = no correlation in the
diagnostic panel, since 1 of 10 colours is the class colour) and the same measures, for every encoder.

Outputs in ``<compare_dir>/colour_followups/``: results.json, summary.md, erasure.png and sweep.png (PNGs local).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from cospro.cli.ijepa_cifar_colour_shift import ORDER, SHORT, half_split, head_weights, shift_measures, summarize  # noqa: E402
from cospro.cli.ijepa_cifar_line_figures import ARM_COLORS, MUTED, TEXT, sha256_file  # noqa: E402
from cospro.evaluation.logistic_probe import fit_logistic_probe  # noqa: E402
from cospro.methods.partial_finetune import logistic_logits  # noqa: E402

SCHEMA = "ijepa-cifar-colour-followups-v1"
ERASERS = ("none", "decorrelated", "correlated")
ERASER_LABELS = {"none": "no erasure", "decorrelated": "colour erased (estimated without correlation)",
                 "correlated": "colour erased (estimated on 95 % aligned weights)"}
MEASURES = ("flip_misaligned", "accuracy_aligned", "accuracy_misaligned", "accuracy_lined", "accuracy_clean",
            "colour_probe")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare_dir", type=Path, required=True, help="report folder of the eval run")
    parser.add_argument("--features", type=Path, default=None,
                        help="features.pt of that run; default: the path recorded in results.json")
    parser.add_argument("--out_dir", type=Path, default=None, help="default: <compare_dir>/colour_followups")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--aligned_share", type=float, default=0.95, help="biased head of the erasure part")
    parser.add_argument("--shares", default="0.1,0.5,0.8,0.9,0.95,0.99", help="aligned shares of the sweep")
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip", choices=("", "erasure", "sweep"), default="")
    args = parser.parse_args(argv)
    args.share_list = [float(value) for value in args.shares.split(",") if value.strip()]
    if not all(0.0 < value < 1.0 for value in [args.aligned_share, *args.share_list]):
        parser.error("aligned shares must lie strictly between 0 and 1")
    return args


# --------------------------------------------------------------------------- erasure


def fit_leace(x: torch.Tensor, z: np.ndarray, weights: np.ndarray | None, num_values: int) -> dict:
    """LEACE eraser for the one-hot attribute ``z``, from (optionally weighted) first and second moments."""

    x = x.double()
    w = torch.full((len(x),), 1.0 / len(x), dtype=torch.float64) if weights is None else \
        torch.as_tensor(weights, dtype=torch.float64) / float(np.sum(weights))
    onehot = torch.nn.functional.one_hot(torch.as_tensor(z, dtype=torch.long), num_values).double()
    mean_x = (w[:, None] * x).sum(dim=0)
    mean_z = (w[:, None] * onehot).sum(dim=0)
    centred = x - mean_x
    cov_xx = centred.T @ (w[:, None] * centred)
    cov_xz = centred.T @ (w[:, None] * (onehot - mean_z))
    values, vectors = torch.linalg.eigh(cov_xx)
    keep = values > values.max() * 1e-10
    root = torch.where(keep, values.clamp_min(0).sqrt(), torch.zeros_like(values))
    inverse_root = torch.where(keep, 1.0 / root.clamp_min(1e-300), torch.zeros_like(values))
    whiten = vectors @ torch.diag(inverse_root) @ vectors.T
    unwhiten = vectors @ torch.diag(root) @ vectors.T
    basis, singular, _ = torch.linalg.svd(whiten @ cov_xz, full_matrices=False)
    basis = basis[:, singular > singular.max() * 1e-8]
    projection = basis @ basis.T
    return {"mean": mean_x, "map": unwhiten @ projection @ whiten, "rank": int(basis.shape[1])}


def erase(eraser: dict | None, x: torch.Tensor) -> torch.Tensor:
    if eraser is None:
        return x.double()
    x = x.double()
    return x - (x - eraser["mean"]) @ eraser["map"].T


def fit_head(train_x, train_y, num_classes: int, l2: float, weights) -> dict:
    parameters: dict = {}
    fit_logistic_probe(train_x, train_y, train_x[:2], train_y[:2], num_classes=num_classes, l2=l2,
                       parameters=parameters, verbose=False, sample_weight=weights)
    return parameters


def head_measures(parameters: dict, clean: torch.Tensor, lined: torch.Tensor, labels: np.ndarray,
                  colors: np.ndarray) -> dict:
    clean_logits, lined_logits = logistic_logits(parameters, clean), logistic_logits(parameters, lined)
    shift = shift_measures(clean_logits, lined_logits, labels, colors)
    correct = (lined_logits.argmax(dim=1).numpy() == labels)
    aligned = colors == labels
    return {"flip_misaligned": shift["flip_misaligned"], "accuracy_lined": shift["accuracy_lined"],
            "accuracy_clean": shift["accuracy_clean"],
            "accuracy_aligned": 100.0 * float(correct[aligned].mean()),
            "accuracy_misaligned": 100.0 * float(correct[~aligned].mean())}


# --------------------------------------------------------------------------- runs


def run(features: dict, labels: np.ndarray, colors: np.ndarray, names: list[str], args) -> dict:
    num_classes = int(labels.max()) + 1
    erasure = {name: {kind: [] for kind in ERASERS} for name in names}
    ranks = {name: {kind: [] for kind in ERASERS[1:]} for name in names}
    sweep = {name: {str(share): [] for share in args.share_list} for name in names}
    for split in range(args.splits):
        fit = half_split(labels, colors, num_classes, args.seed + split)
        held = ~fit
        fit_t, held_t = torch.as_tensor(fit), torch.as_tensor(held)
        y_fit, c_fit = labels[fit], colors[fit]
        biased = head_weights(y_fit, c_fit, num_classes, args.aligned_share)
        neutral = head_weights(y_fit, c_fit, num_classes, None)
        for name in names:
            clean, lined = features[name]["clean"], features[name]["lined"]
            train_x, train_y = lined[fit_t], torch.as_tensor(y_fit)
            if args.skip != "erasure":
                for kind in ERASERS:
                    eraser = None if kind == "none" else fit_leace(
                        train_x, c_fit, neutral if kind == "decorrelated" else biased, num_classes)
                    if eraser is not None:
                        ranks[name][kind].append(eraser["rank"])
                    x_fit = erase(eraser, train_x)
                    x_clean, x_lined = erase(eraser, clean[held_t]), erase(eraser, lined[held_t])
                    head = fit_head(x_fit, train_y, num_classes, args.l2, biased)
                    entry = head_measures(head, x_clean, x_lined, labels[held], colors[held])
                    probe = fit_head(x_fit, torch.as_tensor(c_fit), num_classes, args.l2, None)
                    predicted = logistic_logits(probe, x_lined).argmax(dim=1).numpy()
                    entry["colour_probe"] = 100.0 * float((predicted == colors[held]).mean())
                    erasure[name][kind].append(entry)
                print(f"[INFO] split {split} erasure {name}: flips "
                      + ", ".join(f"{kind} {erasure[name][kind][-1]['flip_misaligned']:.2f}" for kind in ERASERS)
                      + "; colour probe "
                      + ", ".join(f"{kind} {erasure[name][kind][-1]['colour_probe']:.1f}" for kind in ERASERS),
                      flush=True)
            if args.skip != "sweep":
                for share in args.share_list:
                    weights = head_weights(y_fit, c_fit, num_classes, share)
                    head = fit_head(train_x, train_y, num_classes, args.l2, weights)
                    sweep[name][str(share)].append(head_measures(head, clean[held_t], lined[held_t], labels[held],
                                                                 colors[held]))
                print(f"[INFO] split {split} sweep {name}: flips "
                      + ", ".join(f"{share} {sweep[name][str(share)][-1]['flip_misaligned']:.2f}"
                                  for share in args.share_list), flush=True)

    def collect(entries: list[dict], measures) -> dict:
        return {measure: summarize([entry[measure] for entry in entries]) for measure in measures if entries
                and measure in entries[0]}

    return {
        "erasure": {name: {kind: collect(erasure[name][kind], MEASURES) for kind in ERASERS} for name in names}
        if args.skip != "erasure" else {},
        "eraser_rank": {name: {kind: sorted(set(values)) for kind, values in ranks[name].items()} for name in names},
        "sweep": {name: {share: collect(sweep[name][share], MEASURES) for share in sweep[name]} for name in names}
        if args.skip != "sweep" else {},
        "per_split": {"erasure": erasure, "sweep": sweep},
    }


# --------------------------------------------------------------------------- figures and summary


def style(axis, ylabel: str) -> None:
    axis.set_ylabel(ylabel, fontsize=9.5, color=TEXT)
    axis.grid(axis="y", color="#ececec")
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def erasure_figure(path: Path, erasure: dict) -> None:
    names = [name for name in ORDER if name in erasure]
    panels = [("flip_misaligned", "extra flips to the colour's class\n(% of correctly classified images)"),
              ("accuracy_misaligned", "accuracy on images whose line\nhas another colour (%)"),
              ("accuracy_lined", "accuracy on all lined images (%)"),
              ("colour_probe", "line-colour probe accuracy (%)\n(10 % = no colour information)")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.4))
    x = np.arange(len(names))
    width = 0.27
    alphas = {"none": 1.0, "decorrelated": 0.55, "correlated": 0.25}
    hatches = {"none": "", "decorrelated": "", "correlated": "//"}
    for axis, (measure, ylabel) in zip(axes.flat, panels):
        for index, kind in enumerate(ERASERS):
            means = [erasure[name][kind][measure]["mean"] for name in names]
            stds = [erasure[name][kind][measure]["std"] for name in names]
            positions = x + (index - 1) * width
            axis.bar(positions, means, width=width - 0.03, yerr=stds, capsize=2, alpha=alphas[kind],
                     hatch=hatches[kind], color=[ARM_COLORS[name] for name in names],
                     edgecolor=[ARM_COLORS[name] for name in names], label=ERASER_LABELS[kind],
                     error_kw={"ecolor": "#555555", "elinewidth": 0.8})
            for position, value, spread in zip(positions, means, stds):
                axis.text(position, value + spread if value >= 0 else value - spread,
                          f"{value:.2f}" if measure == "flip_misaligned" else f"{value:.1f}", ha="center",
                          va="bottom" if value >= 0 else "top", fontsize=7, color=TEXT)
        if measure != "flip_misaligned":
            low = min(erasure[name][kind][measure]["mean"] for name in names for kind in ERASERS)
            axis.set_ylim(max(0.0, low - 8.0) if measure != "colour_probe" else 0.0, 101)
        axis.axhline(0, color="#999999", linewidth=0.8)
        axis.set_xticks(x, [SHORT[name].replace(" + ", " +\n").replace(" (", "\n(") for name in names], fontsize=8.5)
        style(axis, ylabel)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9,
                        bbox_to_anchor=(0.5, -0.02))
    for handle in legend.legend_handles:
        handle.set_color("#888888")
    fig.suptitle("Erasing the line colour from frozen features, then fitting the head on 95 % aligned weights",
                 fontsize=11.5, color=TEXT)
    fig.text(0.5, -0.05, "Heads and erasers fitted on lined test images of one half (diagnostic split), scored on "
             "the other half; means over 5 halves with their standard deviation. Bar colour = encoder.",
             ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def sweep_figure(path: Path, sweep: dict) -> None:
    names = [name for name in ORDER if name in sweep]
    shares = sorted(float(share) for share in next(iter(sweep.values())))
    panels = [("flip_misaligned", "extra flips to the colour's class\n(% of correctly classified images)"),
              ("accuracy_misaligned", "accuracy on images whose line\nhas another colour (%)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    positions = np.arange(len(shares))
    for axis, (measure, ylabel) in zip(axes, panels):
        for name in names:
            means = np.array([sweep[name][str(share)][measure]["mean"] for share in shares])
            stds = np.array([sweep[name][str(share)][measure]["std"] for share in shares])
            axis.plot(positions, means, marker="o", markersize=5, linewidth=2, color=ARM_COLORS[name],
                      label=SHORT[name])
            axis.fill_between(positions, means - stds, means + stds, color=ARM_COLORS[name], alpha=0.15, linewidth=0)
        axis.set_xticks(positions, [f"{share:g}" for share in shares], fontsize=8.5)
        axis.set_xlabel("share of the head's training weight on images whose line has the class colour\n"
                        "(0.1 = no correlation, 0.95 = Spur-CIFAR10; spacing not to scale)", fontsize=9, color=TEXT)
        if measure == "flip_misaligned":
            axis.axhline(0, color="#999999", linewidth=0.8)
        style(axis, ylabel)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("How strong must the correlation in the head's data be before the head follows the colour?",
                 fontsize=11.5, color=TEXT)
    fig.text(0.5, -0.06, "Heads fitted on lined test images of one half (diagnostic split), scored on the other half; "
             "lines are means over 5 halves, bands one standard deviation.", ha="center", fontsize=8.5,
             color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary_markdown(results: dict) -> str:
    def cell(block: dict, digits: int = 2) -> str:
        return f"{block['mean']:.{digits}f} ± {block['std']:.{digits}f}"

    lines = ["# Colour erasure and correlation sweep on frozen I-JEPA CIFAR features", "",
             f"Source `{results['compare_attempt']}`, {results['splits']} halves of {results['panel_images']} test "
             "images. Heads and erasers were fitted on the diagnostic split (lined test images of one half), not "
             "on the Spur-CIFAR10 training set, and scored on the other half. No WGA here.", "",
             "Extra flips: share of images, correct without the line, that move to the colour's class with the "
             "line, minus the share that move to an average other wrong class.", ""]
    if results["erasure"]:
        lines += ["## Erasure (biased head, 95 % aligned weight)", "",
                  "| I-JEPA continued on | features | extra flips (%) | aligned acc. | misaligned acc. | "
                  "lined acc. | colour probe (%) |", "|---|---|---:|---:|---:|---:|---:|"]
        for name in ORDER:
            if name not in results["erasure"]:
                continue
            for kind in ERASERS:
                block = results["erasure"][name][kind]
                lines.append(f"| {SHORT[name]} | {ERASER_LABELS[kind]} | {cell(block['flip_misaligned'])} | "
                             f"{cell(block['accuracy_aligned'], 1)} | {cell(block['accuracy_misaligned'], 1)} | "
                             f"{cell(block['accuracy_lined'], 1)} | {cell(block['colour_probe'], 1)} |")
    if results["sweep"]:
        shares = sorted(float(share) for share in next(iter(results["sweep"].values())))
        lines += ["", "## Correlation sweep: extra flips (%) / misaligned accuracy (%)", "",
                  "| I-JEPA continued on | " + " | ".join(f"{share:g}" for share in shares) + " |",
                  "|---|" + "---:|" * len(shares)]
        for name in ORDER:
            if name not in results["sweep"]:
                continue
            row = [f"{results['sweep'][name][str(share)]['flip_misaligned']['mean']:.2f} / "
                   f"{results['sweep'][name][str(share)]['accuracy_misaligned']['mean']:.1f}" for share in shares]
            lines.append(f"| {SHORT[name]} | " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    started = time.time()
    source = json.loads((args.compare_dir / "results.json").read_text(encoding="utf-8"))
    features_path = args.features or Path(source["features"]["path"])
    features_sha = sha256_file(features_path)
    if features_sha != source["features"]["sha256"]:
        raise ValueError(f"{features_path} has SHA-256 {features_sha[:16]}, results.json records "
                         f"{source['features']['sha256'][:16]}")
    payload = torch.load(features_path, map_location="cpu", weights_only=True)
    labels = np.asarray(payload["labels"], dtype=np.int64)
    colors = np.asarray(payload["colors"], dtype=np.int64)
    names = [name for name in ORDER if name in payload["features"]]
    out_dir = args.out_dir or args.compare_dir / "colour_followups"
    out_dir.mkdir(parents=True, exist_ok=True)

    outcome = run(payload["features"], labels, colors, names, args)
    files = ["results.json", "summary.md"]
    results = {
        "schema": SCHEMA, "status": "complete",
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compare_dir": str(args.compare_dir).replace("\\", "/"),
        "compare_attempt": source.get("attempt_id"), "features_sha256": features_sha,
        "panel_images": int(len(labels)), "splits": args.splits, "seed": args.seed,
        "fit_data": "lined features of the diagnostic fit half (test images), not the Spur-CIFAR10 training set",
        "head": {"aligned_share": args.aligned_share, "l2": args.l2,
                 "solver": "cospro.evaluation.logistic_probe.fit_logistic_probe"},
        "eraser": {"method": "LEACE (closed form), one-hot line colour",
                   "decorrelated": "equal weight per (class, colour) group of the fit half",
                   "correlated": f"biased weights, {args.aligned_share} on aligned groups"},
        "shares": args.share_list,
        **outcome,
    }
    if outcome["erasure"]:
        erasure_figure(out_dir / "erasure.png", outcome["erasure"])
        files.append("erasure.png")
    if outcome["sweep"]:
        sweep_figure(out_dir / "sweep.png", outcome["sweep"])
        files.append("sweep.png")
    results["files"] = files
    results["seconds"] = round(time.time() - started, 1)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(summary_markdown(results), encoding="utf-8")
    print(f"[results] Colour follow-ups in {out_dir}", flush=True)
    return out_dir


if __name__ == "__main__":
    main()
