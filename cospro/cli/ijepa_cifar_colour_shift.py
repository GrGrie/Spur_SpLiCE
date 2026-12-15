"""Does adding a coloured line pull a frozen I-JEPA encoder's prediction toward the class that owns the colour?

    python -m cospro.cli.ijepa_cifar_colour_shift \\
        --compare_dir outputs/reports/ijepa_cifar_line_pair/seed_00/eval_job25957348 \\
        --features <local copy of that run's features.pt>

Runs on the local PC (CPU, minutes). It reads the clean and lined panel that ``cospro.cli.ijepa_cifar_line_eval``
saved: every test image encoded twice, without a line and with a line whose colour is independent of the class.
No encoder runs again.

Heads. For each of ``--splits`` random halves of the panel (stratified by (class, colour) group, the same halves
for every encoder), two logistic heads are fitted on the lined features of the same rows with different weights:

``biased``   weights that make the line carry the class colour on ``--aligned_share`` of the weight (0.95, as
             in the Spur-CIFAR10 training split), equal weight for every group inside the aligned and inside
             the misaligned part.
``neutral``  equal weight for every (class, colour) group: the colour says nothing about the class.

``--balanced_per_group N`` replaces the neutral head by ``balanced``: N images drawn at random from every
(class, colour) group of the fit half, fitted with no sample weights (its own standardization). The draws depend
only on the split, so every encoder gets the same rows. Results then go to ``colour_shift_balanced<N>/``.

Same rows, same number of images and same standardization, so a difference between the two heads comes from
the correlation alone, and a difference between encoders under one head comes from the encoder. These heads
are fitted on test images and serve only this diagnostic; they report no WGA.

Measures on the held-out half, per image, for the class k that owns the line colour (Spur-CIFAR10 gives class
k the colour k):

``pull``        logit change of class k when a line in k's colour is added, minus the mean logit change of
                class k when a line in another colour is added to other images (logit units). The second term
                removes what any line does to class k, so 0 = the colour itself moves nothing.
``prob_shift``  the same contrast for the probability of class k (percentage points).
``flip``        among images the head classifies correctly without the line, the share it moves to class k
                with the line, minus the share it moves to an average other wrong class (%).

All three are reported for misaligned images (k differs from the true class), where the pull works against the
right answer. ``pull`` is also reported for aligned images: class k's logit change on its own images when the
line has k's colour, against a line in another colour. Every number is the mean over the splits with its standard
deviation; encoder differences are paired over the same splits.

Outputs in ``<compare_dir>/colour_shift/``: results.json, summary.md and colour_shift.png (PNG stays local).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from cospro.cli.ijepa_cifar_line_figures import ARM_COLORS, MUTED, TEXT, sha256_file  # noqa: E402
from cospro.evaluation.logistic_probe import fit_logistic_probe  # noqa: E402
from cospro.methods.partial_finetune import logistic_logits  # noqa: E402

SCHEMA = "ijepa-cifar-colour-shift-v1"
ORDER = ("clean_trained", "random_trained", "spurious_trained", "official_frozen")
SHORT = {"clean_trained": "CIFAR-10", "random_trained": "CIFAR-10 + random-colour lines",
         "spurious_trained": "Spur-CIFAR10", "official_frozen": "none (official I-JEPA)"}
PAIRS = (("spurious_trained", "random_trained"), ("spurious_trained", "clean_trained"),
         ("random_trained", "clean_trained"))
MEASURES = ("pull_misaligned", "pull_aligned", "prob_shift_misaligned", "flip_misaligned",
            "accuracy_clean", "accuracy_lined")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare_dir", type=Path, required=True, help="report folder of the eval run")
    parser.add_argument("--features", type=Path, default=None,
                        help="features.pt of that run; default: the path recorded in results.json")
    parser.add_argument("--out_dir", type=Path, default=None, help="default: <compare_dir>/colour_shift")
    parser.add_argument("--splits", type=int, default=5, help="random halves of the panel")
    parser.add_argument("--aligned_share", type=float, default=0.95,
                        help="share of the biased head's weight on images whose line has the class colour")
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--balanced_per_group", type=int, default=0,
                        help="0: weighted neutral head; N > 0: unweighted head on N random rows per group")
    args = parser.parse_args(argv)
    if args.balanced_per_group < 0:
        parser.error("--balanced_per_group must be 0 or positive")
    if not 0.0 < args.aligned_share < 1.0:
        parser.error("--aligned_share must lie strictly between 0 and 1")
    if args.splits < 1:
        parser.error("--splits must be at least 1")
    return args


def head_names(args) -> tuple[str, str]:
    return ("biased", "balanced" if args.balanced_per_group else "neutral")


def balanced_draw(labels: np.ndarray, colors: np.ndarray, num_classes: int, per_group: int, seed: int) -> np.ndarray:
    """Sorted row indices: ``per_group`` rows drawn without replacement from every (class, colour) group."""

    rng = np.random.RandomState(seed)
    cells = colors * num_classes + labels
    rows = []
    for cell in np.unique(cells):
        members = np.flatnonzero(cells == cell)
        if len(members) < per_group:
            raise ValueError(f"group {cell} has {len(members)} rows in the fit half; {per_group} requested")
        rows.append(rng.choice(members, size=per_group, replace=False))
    return np.sort(np.concatenate(rows))


def half_split(labels: np.ndarray, colors: np.ndarray, num_classes: int, seed: int) -> np.ndarray:
    """Boolean fit mask: half of every (class, colour) group, rounded down, drawn with ``seed``."""

    rng = np.random.RandomState(seed)
    cells = colors * num_classes + labels
    fit = np.zeros(len(labels), dtype=bool)
    for cell in np.unique(cells):
        members = np.flatnonzero(cells == cell)
        fit[rng.permutation(members)[: len(members) // 2]] = True
    return fit


def head_weights(labels: np.ndarray, colors: np.ndarray, num_classes: int, aligned_share: float | None) -> np.ndarray:
    """Per-row weights summing to the row count.

    ``aligned_share=None`` gives every (class, colour) group the same total weight. A share puts that fraction of
    the total on the aligned groups (colour = class) and the rest on the misaligned ones, equal per group within
    each part.
    """

    cells = colors * num_classes + labels
    present, inverse, counts = np.unique(cells, return_inverse=True, return_counts=True)
    aligned_cell = (present // num_classes) == (present % num_classes)
    if aligned_share is None:
        group_total = np.full(len(present), 1.0 / len(present))
    else:
        if aligned_cell.all() or not aligned_cell.any():
            raise ValueError("biased weights need aligned and misaligned groups")
        group_total = np.where(aligned_cell, aligned_share / aligned_cell.sum(),
                               (1.0 - aligned_share) / (~aligned_cell).sum())
    return group_total[inverse] / counts[inverse] * len(labels)


def shift_measures(clean_logits: torch.Tensor, lined_logits: torch.Tensor, labels: np.ndarray,
                   colors: np.ndarray) -> dict[str, float]:
    """The pull of the line colour's class on held-out images (see the module docstring)."""

    clean_logits, lined_logits = clean_logits.double(), lined_logits.double()
    num_classes = clean_logits.shape[1]
    k = torch.as_tensor(colors, dtype=torch.long)
    y = torch.as_tensor(labels, dtype=torch.long)
    change = lined_logits - clean_logits
    prob_change = 100.0 * (lined_logits.softmax(dim=1) - clean_logits.softmax(dim=1))
    pred_clean, pred_lined = clean_logits.argmax(dim=1), lined_logits.argmax(dim=1)

    pull_mis, pull_al, prob_mis = [], [], []
    for cls in range(num_classes):
        # Misaligned: images of another class with a line in the colour of cls against a line in another colour.
        treated, control = (k == cls) & (y != cls), (k != cls) & (y != cls)
        if treated.any() and control.any():
            pull_mis.append(change[treated, cls] - change[control, cls].mean())
            prob_mis.append(prob_change[treated, cls] - prob_change[control, cls].mean())
        # Aligned: images of class cls with a line in their own colour against a line in another colour.
        treated, control = (k == cls) & (y == cls), (k != cls) & (y == cls)
        if treated.any() and control.any():
            pull_al.append(change[treated, cls] - change[control, cls].mean())

    misaligned = k != y
    correct = misaligned & (pred_clean == y)
    to_colour = int(((pred_lined == k) & correct).sum())
    to_other = int(((pred_lined != k) & (pred_lined != y) & correct).sum())
    denominator = max(int(correct.sum()), 1)

    def mean(parts: list[torch.Tensor]) -> float:
        return float(torch.cat(parts).mean()) if parts else float("nan")

    return {
        "pull_misaligned": mean(pull_mis),
        "pull_aligned": mean(pull_al),
        "prob_shift_misaligned": mean(prob_mis),
        "flip_misaligned": 100.0 * (to_colour - to_other / (num_classes - 2)) / denominator,
        "flip_to_colour_raw": 100.0 * to_colour / denominator,
        "accuracy_clean": 100.0 * float((pred_clean == y).double().mean()),
        "accuracy_lined": 100.0 * float((pred_lined == y).double().mean()),
        "misaligned_images": int(misaligned.sum()),
        "correct_misaligned_images": int(correct.sum()),
    }


def pull_by_colour(clean_logits: torch.Tensor, lined_logits: torch.Tensor, labels: np.ndarray,
                   colors: np.ndarray) -> list[float]:
    """Mean pull on misaligned images, per line colour (index = class that owns the colour)."""

    change = (lined_logits - clean_logits).double()
    values = []
    for colour in range(change.shape[1]):
        treated = torch.as_tensor((colors == colour) & (labels != colour))
        control = torch.as_tensor((colors != colour) & (labels != colour))
        values.append(float(change[treated, colour].mean() - change[control, colour].mean())
                      if treated.any() and control.any() else float("nan"))
    return values


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {"mean": round(float(array.mean()), 3), "std": round(float(array.std(ddof=1)) if len(array) > 1 else 0.0, 3)}


def run(features: dict, labels: np.ndarray, colors: np.ndarray, names: list[str], args) -> dict:
    num_classes = int(labels.max()) + 1
    head_keys = head_names(args)
    other = head_keys[1]
    per_split: dict[str, dict[str, list[dict]]] = {name: {head: [] for head in head_keys} for name in names}
    by_colour: dict[str, dict[str, list[list[float]]]] = {name: {head: [] for head in head_keys} for name in names}
    draws = []
    for split in range(args.splits):
        fit = half_split(labels, colors, num_classes, args.seed + split)
        held = ~fit
        fit_rows = np.flatnonzero(fit)
        rows = {"biased": fit_rows}
        weights = {"biased": head_weights(labels[fit], colors[fit], num_classes, args.aligned_share)}
        if args.balanced_per_group:
            drawn = balanced_draw(labels[fit], colors[fit], num_classes, args.balanced_per_group,
                                  10_000 + args.seed + split)
            rows["balanced"], weights["balanced"] = fit_rows[drawn], None
            draws.append({"split": split, "rows": int(len(drawn)),
                          "sha256": hashlib.sha256(fit_rows[drawn].astype(np.int64).tobytes()).hexdigest()})
        else:
            rows["neutral"] = fit_rows
            weights["neutral"] = head_weights(labels[fit], colors[fit], num_classes, None)
        for name in names:
            clean, lined = features[name]["clean"], features[name]["lined"]
            for head in head_keys:
                train_x = lined[torch.as_tensor(rows[head])]
                train_y = torch.as_tensor(labels[rows[head]])
                parameters: dict = {}
                fit_logistic_probe(train_x, train_y, train_x[:2], train_y[:2], num_classes=num_classes, l2=args.l2,
                                   parameters=parameters, verbose=False, sample_weight=weights[head])
                held_rows = torch.as_tensor(held)
                clean_logits = logistic_logits(parameters, clean[held_rows])
                lined_logits = logistic_logits(parameters, lined[held_rows])
                per_split[name][head].append(shift_measures(clean_logits, lined_logits, labels[held], colors[held]))
                by_colour[name][head].append(pull_by_colour(clean_logits, lined_logits, labels[held], colors[held]))
            print(f"[INFO] split {split}: {name} biased flip "
                  f"{per_split[name]['biased'][-1]['flip_misaligned']:.3f}, {other} flip "
                  f"{per_split[name][other][-1]['flip_misaligned']:.3f}", flush=True)

    encoders = {}
    for name in names:
        encoders[name] = {head: {measure: summarize([entry[measure] for entry in per_split[name][head]])
                                 for measure in MEASURES} for head in head_keys}
        for head in head_keys:
            encoders[name][head]["pull_misaligned_by_colour"] = [
                round(float(value), 3) for value in np.nanmean(np.asarray(by_colour[name][head]), axis=0)]
    differences = {}
    for first, second in PAIRS:
        if first in names and second in names:
            differences[f"{first} - {second}"] = {
                head: {measure: summarize([a[measure] - b[measure] for a, b in
                                           zip(per_split[first][head], per_split[second][head])])
                       for measure in ("pull_misaligned", "prob_shift_misaligned", "flip_misaligned")}
                for head in head_keys}
    return {"encoders": encoders, "differences": differences, "per_split": per_split, "draws": draws}


def figure(path: Path, encoders: dict, other_label: str = "head fitted with group-balanced weight") -> None:
    names = [name for name in ORDER if name in encoders]
    panels = [("pull_misaligned", "pull toward the colour's class (logits,\nvs. a line in another colour)"),
              ("flip_misaligned", "extra flips to the colour's class\n(% of correctly classified images)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(names))
    width = 0.38
    for axis, (measure, ylabel) in zip(axes, panels):
        other = [key for key in encoders[names[0]] if key != "biased"][0]
        for offset, head, alpha, label in ((-width / 2, "biased", 1.0, "head fitted with 95 % aligned weight"),
                                           (width / 2, other, 0.45, other_label)):
            means = [encoders[name][head][measure]["mean"] for name in names]
            stds = [encoders[name][head][measure]["std"] for name in names]
            axis.bar(x + offset, means, width=width - 0.04, yerr=stds, capsize=3, alpha=alpha,
                     color=[ARM_COLORS[name] for name in names], edgecolor=[ARM_COLORS[name] for name in names],
                     label=label, error_kw={"ecolor": "#555555", "elinewidth": 1})
            for position, value, spread in zip(x + offset, means, stds):
                axis.text(position, value + spread if value >= 0 else value - spread,
                          f" {value:.2f}",
                          ha="center", va="bottom" if value >= 0 else "top", fontsize=8, color=TEXT)
        axis.axhline(0, color="#999999", linewidth=0.8)
        axis.set_xticks(x, [SHORT[name].replace(" + ", " +\n").replace(" (", "\n(") for name in names], fontsize=9)
        axis.set_xlabel("I-JEPA continued on", fontsize=9.5, color=TEXT)
        axis.set_ylabel(ylabel, fontsize=9.5, color=TEXT)
        axis.grid(axis="y", color="#ececec")
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        legend = axis.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.24))
        for handle in legend.legend_handles:
            handle.set_color("#888888")
    fig.suptitle("Adding a line in class k's colour to a test image of another class: does the head move toward k?",
                 fontsize=11, color=TEXT)
    fig.text(0.5, -0.04, "Heads fitted on lined test images of one half (the diagnostic split), scored on the other "
             "half; bars are means over random halves with their standard deviation. Solid: 95 % aligned weight; "
             f"light: {other_label}.", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary_markdown(results: dict) -> str:
    encoders, differences = results["encoders"], results["differences"]
    head_keys = tuple(results["head_names"])

    def cell(block: dict, digits: int = 2) -> str:
        return f"{block['mean']:.{digits}f} ± {block['std']:.{digits}f}"

    lines = [
        "# Colour pull of frozen I-JEPA encoders on Spur-CIFAR10 lines",
        "",
        f"Source `{results['compare_attempt']}`, {results['splits']} random halves of {results['panel_images']} "
        f"test images. Heads are fitted on the lined features of one half and scored on the other half without and "
        f"with the line. {results['heads'][head_keys[1]]['description']} These heads were fitted on the diagnostic "
        f"split (test images), not on the Spur-CIFAR10 training set; no WGA here.",
        "",
        "Pull: logit change of class k when a line in k's colour is added to an image of another class, minus "
        "its change when a line in another colour is added (what any line does). Aligned pull: the same on "
        "images of class k. Probability shift: the same contrast in probability. Flip: share of images, correct "
        "without the line, that move to the colour's class with the line, minus the share that move to an "
        "average other wrong class.",
        "",
        "| I-JEPA continued on | head | pull (misaligned) | pull (aligned) | probability shift (pp) | flip (%) "
        "| accuracy without / with line |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in ORDER:
        if name not in encoders:
            continue
        for head in head_keys:
            block = encoders[name][head]
            lines.append(f"| {SHORT[name]} | {head} | {cell(block['pull_misaligned'])} | "
                         f"{cell(block['pull_aligned'])} | {cell(block['prob_shift_misaligned'])} | "
                         f"{cell(block['flip_misaligned'])} | {block['accuracy_clean']['mean']:.1f} / "
                         f"{block['accuracy_lined']['mean']:.1f} |")
    if differences:
        lines += ["", "## Paired differences between encoders (same halves)", "",
                  "| difference | head | pull | probability shift (pp) | flip (%) |", "|---|---|---:|---:|---:|"]
        for key, heads in differences.items():
            first, second = key.split(" - ")
            for head in head_keys:
                block = heads[head]
                lines.append(f"| {SHORT[first]} minus {SHORT[second]} | {head} | {cell(block['pull_misaligned'])} | "
                             f"{cell(block['prob_shift_misaligned'])} | {cell(block['flip_misaligned'])} |")
    lines += [
        "",
        "## How to read it",
        "",
        "- Biased head: how far a head trained on correlated data follows the colour; compare encoders.",
        f"- {head_keys[1].capitalize()} head: the colour carries no class information in its training rows, so a pull "
        "above 0 means the encoder places the colour along the class direction itself.",
        "- One training seed: the spread is over random halves of the test panel only.",
        "",
    ]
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
    suffix = f"_balanced{args.balanced_per_group}" if args.balanced_per_group else ""
    out_dir = args.out_dir or args.compare_dir / f"colour_shift{suffix}"
    other = head_names(args)[1]
    other_info = ({"rows": f"{args.balanced_per_group} random rows per (class, colour) group of the fit half, "
                           "same draws for every encoder", "weights": "none",
                   "description": f"Biased: every fit-half row, 95 % of the weight on aligned groups. Balanced: "
                                  f"{args.balanced_per_group} random fit-half images per (class, colour) group, "
                                  f"no weights, same draws for every encoder."}
                  if args.balanced_per_group else
                  {"weights": "equal total weight per (class, colour) group",
                   "description": "Biased and neutral heads use the same rows with two weightings."})
    out_dir.mkdir(parents=True, exist_ok=True)

    outcome = run(payload["features"], labels, colors, names, args)
    results = {
        "schema": SCHEMA,
        "status": "complete",
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compare_dir": str(args.compare_dir).replace("\\", "/"),
        "compare_attempt": source.get("attempt_id"),
        "features_sha256": features_sha,
        "panel_images": int(len(labels)),
        "splits": args.splits,
        "seed": args.seed,
        "heads": {"biased": {"aligned_share": args.aligned_share,
                             "weights": "aligned groups share aligned_share equally, misaligned groups the rest"},
                  other: other_info,
                  "fit": {"input": "lined panel features of the diagnostic fit half (test images)", "l2": args.l2,
                          "standardization": "unweighted statistics of each head's own training rows",
                          "solver": "cospro.evaluation.logistic_probe.fit_logistic_probe"}},
        "head_names": list(head_names(args)),
        "balanced_draws": outcome["draws"],
        "encoders": outcome["encoders"],
        "differences": outcome["differences"],
        "per_split": outcome["per_split"],
        "files": ["results.json", "summary.md", "colour_shift.png"],
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(summary_markdown(results), encoding="utf-8")
    figure(out_dir / "colour_shift.png", outcome["encoders"],
           f"head on {args.balanced_per_group} random images per group, unweighted" if args.balanced_per_group
           else "head fitted with group-balanced weight")
    print(f"[results] Colour shift in {out_dir}", flush=True)
    return out_dir


if __name__ == "__main__":
    main()
