"""Figures and tables of the I-JEPA spurious-background report (paper/ijepa_diagnostics/).

Reads the diagnostics JSON of both rounds under ``outputs/seeds/ijepa_diagnostics`` (the newest attempt
per model and dataset) and writes PDF and PNG figures plus small LaTeX tables to
``paper/ijepa_diagnostics/figures``. Round-2 figures appear once ``round2.json`` exists.

    python -m tools.paper.plot_ijepa_diagnostics
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np

from tools.paper.figure_style import GRID, INK, MUTED, PALETTE, save, use_paper_style
from cospro.tracking.artifacts import PROJECT_ROOT

SEEDS = PROJECT_ROOT / "outputs" / "seeds" / "ijepa_diagnostics" / "seed_00"
OUT = PROJECT_ROOT / "paper" / "ijepa_diagnostics" / "figures"
RUNS = {  # label -> arm
    "IN-1k": "ijepa_vith14_in1k_waterbirds",
    "IN-22k": "ijepa_vith14_in22k_waterbirds",
    "IN-1k MetaShift": "ijepa_vith14_in1k_metashift",
}
COLOR = {"IN-1k": PALETTE[0], "IN-22k": PALETTE[1], "IN-1k MetaShift": PALETTE[2]}
GROUP_SHORT = {"landbird on land": "land bird\non land", "landbird on water": "land bird\non water*",
               "waterbird on land": "water bird\non land*", "waterbird on water": "water bird\non water"}


def newest(arm: str, filename: str) -> dict | None:
    candidates = sorted((SEEDS / arm).glob(f"*/{filename}"))
    return json.loads(candidates[-1].read_text()) if candidates else None


def bar_labels(axis, bars, fmt="{:.0f}", size=6.5):
    for bar in bars:
        height = bar.get_height()
        if np.isfinite(height):
            axis.annotate(fmt.format(height), (bar.get_x() + bar.get_width() / 2, height), ha="center",
                          va="bottom", fontsize=size, color=INK, xytext=(0, 1), textcoords="offset points")


def quiet(axis):
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)


# ---------------------------------------------------------------------------------------------- round 1


def plot_depth(plt, round1: dict) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 2.8))
    for column, split in enumerate(("cb_train", "ds_train")):
        axis = axes[column]
        for label, result in round1.items():
            layers = sorted(result["depth"], key=int)
            values = [result["depth"][layer][split]["worst_group_accuracy"] for layer in layers]
            axis.plot([int(layer) for layer in layers], values, marker="o", markersize=3, color=COLOR[label], label=label)
        axis.set_title({"cb_train": "probe trained on biased data", "ds_train": "probe trained on group-balanced data"}[split],
                       fontsize=8.5)
        axis.set_xlabel("block")
        axis.set_ylabel("worst-group accuracy (%)")
        quiet(axis)
    axes[0].legend(frameon=False, fontsize=7)
    axis = axes[2]
    for label in ("IN-1k", "IN-22k"):
        if label not in round1 or "mixing" not in round1[label]:
            continue
        decodable = round1[label]["mixing"]["decodable"]
        layers = sorted(decodable, key=int)
        axis.plot([int(layer) for layer in layers], [decodable[layer]["background_from_all"] for layer in layers],
                  color=COLOR[label], linestyle="--", marker="s", markersize=3, label=f"{label}: background")
        axis.plot([int(layer) for layer in layers], [decodable[layer]["class_from_all"] for layer in layers],
                  color=COLOR[label], marker="o", markersize=3, label=f"{label}: bird class")
    axis.axhline(50, color=MUTED, linewidth=0.8, linestyle=":")
    axis.set_title("what a balanced probe reads (Waterbirds)", fontsize=8.5)
    axis.set_xlabel("block")
    axis.set_ylabel("group-mean accuracy (%)")
    axis.legend(frameon=False, fontsize=6.5)
    quiet(axis)
    figure.tight_layout()
    save(figure, OUT, "depth")
    plt.close(figure)


def plot_mixing(plt, round1: dict) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 2.9), gridspec_kw={"width_ratios": [1.1, 1.4]})
    axis = axes[0]
    keys = [("class_from_bird", "bird class\nfrom bird"), ("class_from_background", "bird class\nfrom background"),
            ("background_from_background", "background\nfrom background"), ("background_from_bird", "background\nfrom bird")]
    labels = [label for label in ("IN-1k", "IN-22k") if label in round1 and "mixing" in round1[label]]
    width = 0.8 / max(1, len(labels))
    for index, label in enumerate(labels):
        decodable = round1[label]["mixing"]["decodable"]
        last = decodable[max(decodable, key=int)]
        bars = axis.bar(np.arange(len(keys)) + (index - (len(labels) - 1) / 2) * width, [last[key] for key, _ in keys],
                        width, color=COLOR[label], label=label)
        bar_labels(axis, bars)
    axis.axhline(50, color=MUTED, linewidth=0.8, linestyle=":")
    axis.set_xticks(np.arange(len(keys)), [name for _, name in keys], fontsize=7)
    axis.set_ylim(40, 108)
    axis.set_ylabel("group-mean accuracy (%)")
    axis.set_title("last-block tokens: who knows what (50 = chance)", fontsize=8.5)
    axis.legend(frameon=False, fontsize=7, loc="upper center", ncol=2)
    quiet(axis)
    axis = axes[1]
    for label in labels:
        blocks = round1[label]["mixing"]["attention"]["per_block"]
        index = [entry["block"] for entry in blocks]
        axis.plot(index, [entry["background_to_bird_over_area"] for entry in blocks], color=COLOR[label],
                  label=f"{label}: background queries → bird keys")
        axis.plot(index, [entry["bird_to_background_over_area"] for entry in blocks], color=COLOR[label],
                  linestyle="--", label=f"{label}: bird queries → background keys")
    axis.axhline(1, color=MUTED, linewidth=0.8, linestyle=":")
    axis.set_xlabel("block")
    axis.set_ylabel("attention mass / key area")
    axis.set_title("attention across the bird outline (1 = uniform)", fontsize=8.5)
    axis.legend(frameon=False, fontsize=6.5, loc="lower left")
    quiet(axis)
    figure.tight_layout()
    save(figure, OUT, "mixing")
    plt.close(figure)


def plot_dilution(plt, round1: dict) -> None:
    labels = [label for label in ("IN-1k", "IN-22k") if label in round1 and "dilution" in round1[label]]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 2.9))
    axis = axes[0]
    pools = [("all", "all patches"), ("bird", "bird patches"), ("background", "background patches")]
    positions, ticks = [], []
    shades = {"all": 1.0, "bird": 0.75, "background": 0.45}
    x = 0
    for split, split_name in (("cb_train", "biased probe"), ("ds_train", "balanced probe")):
        for label in labels:
            for pool, name in pools:
                value = round1[label]["dilution"]["pools"][pool][split]["worst_group_accuracy"]
                bars = axis.bar(x, value, 0.8, color=COLOR[label], alpha=shades[pool],
                                label=f"{label}: {name}" if split == "cb_train" else None)
                bar_labels(axis, bars)
                x += 1
            x += 0.4
        ticks.append((x - 0.4 - 3 * len(labels) / 2 - 0.5 + 0.2 * (len(labels) - 1), split_name))
        x += 0.8
    axis.set_xticks([tick for tick, _ in ticks], [name for _, name in ticks])
    axis.set_ylabel("worst-group accuracy (%)")
    axis.set_title("mean-pooling all, bird or background patches", fontsize=8.5)
    axis.legend(frameon=False, fontsize=6, ncol=2, loc="upper left")
    axis.set_ylim(0, 110)
    quiet(axis)
    axis = axes[1]
    for label in labels:
        for split, style in (("cb_train", "-"), ("ds_train", "--")):
            bins = round1[label]["dilution"]["conflict_error_by_bird_area"][split]
            axis.plot(range(1, len(bins) + 1), [entry["error"] for entry in bins], marker="o", markersize=3,
                      linestyle=style, color=COLOR[label],
                      label=f"{label}, {'biased' if split == 'cb_train' else 'balanced'} probe")
    axis.set_xticks(range(1, 5), ["smallest\nquarter", "2nd", "3rd", "largest\nquarter"])
    axis.set_xlabel("bird area (quarters of minority-group images)")
    axis.set_ylabel("error on minority groups (%)")
    axis.set_title("small birds lose to their background", fontsize=8.5)
    axis.legend(frameon=False, fontsize=6.5)
    quiet(axis)
    figure.tight_layout()
    save(figure, OUT, "dilution")
    plt.close(figure)


def plot_predictor(plt, round1: dict) -> None:
    labels = [label for label in ("IN-1k", "IN-22k") if label in round1 and "bird_from_background" in
              round1[label].get("predictor_prior", {})]
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), gridspec_kw={"width_ratios": [1.5, 0.9, 1.0]})
    axis = axes[0]
    groups = list(GROUP_SHORT)
    width = 0.8 / (2 * max(1, len(labels)))
    slot = 0
    for label in labels:
        per_group = round1[label]["predictor_prior"]["bird_from_background"]["per_group"]
        for kind, alpha in (("imagined_positive_rate", 1.0), ("real_positive_rate", 0.4)):
            offset = (slot - (2 * len(labels) - 1) / 2) * width
            bars = axis.bar(np.arange(4) + offset, [per_group[group][kind] for group in groups], width, color=COLOR[label],
                            alpha=alpha, label=f"{label}: {'imagined' if kind.startswith('imagined') else 'real'} bird")
            bar_labels(axis, bars, size=5.5)
            slot += 1
    axis.set_xticks(np.arange(4), [GROUP_SHORT[group] for group in groups], fontsize=7)
    axis.set_ylabel("read as water bird (%)")
    axis.set_title("bird imagined from the background alone", fontsize=8.5)
    axis.legend(frameon=False, fontsize=6, ncol=2, loc="upper left")
    axis.set_ylim(0, 115)
    quiet(axis)
    axis = axes[1]
    label = labels[0] if labels else None
    if label:
        signal = round1[label]["predictor_prior"]["signal"]
        values = [100 * signal["bird_area"], 100 * signal["bird_share_of_targets"], 100 * signal["bird_share_of_loss"]]
        bars = axis.bar(range(3), values, 0.6, color=[MUTED, PALETTE[0], PALETTE[1]])
        bar_labels(axis, bars)
        axis.set_xticks(range(3), ["bird area", "bird share\nof targets", "bird share\nof loss"], fontsize=7)
        axis.set_ylabel("percent")
        axis.set_ylim(0, 40)
        axis.set_title(f"training signal on the bird ({label})", fontsize=8.5)
        quiet(axis)
    axis = axes[2]
    entries = []
    for label, result in round1.items():
        prior = result.get("predictor_prior", {})
        if "official_masks_surprise" in prior:
            entries.append((label, "official", prior["official_masks_surprise"]["auroc_conflict_vs_aligned"]))
    for name, short in (("bird_from_background", "bird | bg"), ("background_from_bird", "bg | bird")):
        for label in labels:
            entries.append((label, short, round1[label]["predictor_prior"][name]["surprise"]["auroc_conflict_vs_aligned"]))
    bars = axis.bar(range(len(entries)), [value for _, _, value in entries], 0.7,
                    color=[COLOR[label] for label, _, _ in entries])
    bar_labels(axis, bars, fmt="{:.2f}", size=6)
    axis.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
    axis.set_xticks(range(len(entries)), [short for _, short, _ in entries], fontsize=6.5, rotation=35)
    from matplotlib.patches import Patch
    axis.legend(handles=[Patch(color=COLOR[label], label=label) for label in round1], frameon=False, fontsize=6,
                loc="upper left")
    axis.set_ylim(0.3, 0.7)
    axis.set_ylabel("AUROC minority vs majority")
    axis.set_title("does surprise flag minority images?", fontsize=8.5)
    quiet(axis)
    figure.tight_layout()
    save(figure, OUT, "predictor")
    plt.close(figure)


# ---------------------------------------------------------------------------------------------- round 2


def plot_isolation(plt, round2: dict, name: str = "isolation") -> None:
    labels = list(round2)
    conditions = [("full/all", "whole image,\nall patches"), ("full/bird_region", "whole image,\nbird patches"),
                  ("bird_input", "only the bird\nas input")]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 2.9))
    for column, split in enumerate(("cb_train", "ds_train")):
        axis = axes[column]
        width = 0.8 / max(1, 2 * len(labels))
        slot = 0
        for label in labels:
            for encoder, alpha in (("target", 1.0), ("context", 0.5)):
                if encoder not in round2[label]["isolation"]:
                    continue
                entry = round2[label]["isolation"][encoder]
                offset = (slot - (2 * len(labels) - 1) / 2) * width
                bars = axis.bar(np.arange(len(conditions)) + offset,
                                [entry[key][split]["worst_group_accuracy"] for key, _ in conditions], width,
                                color=COLOR[label], alpha=alpha, label=f"{label}, {encoder} encoder")
                bar_labels(axis, bars, size=5.5)
                slot += 1
        axis.set_xticks(np.arange(len(conditions)), [name for _, name in conditions], fontsize=7)
        axis.set_ylabel("worst-group accuracy (%)")
        axis.set_ylim(0, 110)
        axis.set_title({"cb_train": "probe trained on biased data", "ds_train": "probe trained on group-balanced data"}[split],
                       fontsize=8.5)
        quiet(axis)
    axes[0].legend(frameon=False, fontsize=6, ncol=2, loc="upper left")
    figure.tight_layout()
    save(figure, OUT, name)
    plt.close(figure)


def plot_error_by_area(plt, round2: dict) -> None:
    labels = list(round2)
    figure, axes = plt.subplots(1, len(labels), figsize=(5.25 * len(labels), 2.9), squeeze=False)
    for column, label in enumerate(labels):
        axis = axes[0, column]
        entry = round2[label]["error_by_area"]
        for index, group in enumerate(GROUP_SHORT):
            for key, style in (("target/full/all", "-"), ("target/bird_input", ":")):
                bins = entry[key]["cb_train"][group]
                axis.plot(range(1, len(bins) + 1), [b["error"] for b in bins], linestyle=style, marker="o", markersize=3,
                          color=PALETTE[index], label=f"{GROUP_SHORT[group].replace(chr(10), ' ')}"
                          + (" (bird only)" if key.endswith("bird_input") else ""))
        axis.set_xticks(range(1, 5), ["smallest", "2nd", "3rd", "largest"])
        axis.set_xlabel("bird-area quarter (all test images)")
        axis.set_ylabel("error, biased probe (%)")
        axis.set_title(f"{label}: error by group and bird size", fontsize=8.5)
        quiet(axis)
    axes[0, 0].legend(frameon=False, fontsize=5.5, ncol=2)
    figure.tight_layout()
    save(figure, OUT, "error_by_area")
    plt.close(figure)


def plot_foreground(plt, round2: dict) -> None:
    labels = list(round2)
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 2.9))
    axis = axes[0]
    methods = [("border_contrast", "border\ncontrast"), ("pca", "first\ncomponent"), ("surprise", "prediction\nsurprise"),
               ("centre", "centre prior\n(control)")]
    width = 0.8 / max(1, len(labels))
    for index, label in enumerate(labels):
        scores = round2[label]["foreground"]["scores"]
        values = [scores.get(method, {}).get("patch_auroc", np.nan) for method, _ in methods]
        bars = axis.bar(np.arange(len(methods)) + (index - (len(labels) - 1) / 2) * width, values, width,
                        color=COLOR[label], label=label)
        bar_labels(axis, bars, fmt="{:.2f}", size=6)
    axis.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
    axis.set_xticks(np.arange(len(methods)), [name for _, name in methods], fontsize=7)
    axis.set_ylim(0.3, 1.05)
    axis.set_ylabel("patch AUROC vs CUB mask")
    axis.set_title("finding the bird without labels", fontsize=8.5)
    axis.legend(frameon=False, fontsize=7)
    quiet(axis)
    axis = axes[1]
    for index, label in enumerate(labels):
        readout = round2[label]["foreground"]["readout"]
        full = round2[label]["isolation"]["target"]["full/all"]["cb_train"]["worst_group_accuracy"]
        oracle = round2[label]["isolation"]["target"]["full/bird_region"]["cb_train"]["worst_group_accuracy"]
        for method, style, name in (("border_contrast", "-", "border contrast"), ("pca", "--", "first component"),
                                    ("centre", ":", "centre prior")):
            fractions = sorted(readout[method], key=float)
            axis.plot([100 * float(f) for f in fractions], [readout[method][f]["cb_train"]["worst_group_accuracy"]
                                                            for f in fractions],
                      linestyle=style, marker="o", markersize=3, color=COLOR[label], label=f"{label}: {name}")
        axis.axhline(full, color=COLOR[label], linewidth=0.7, alpha=0.5,
                     label=f"{label}: all patches")
        axis.axhline(oracle, color=COLOR[label], linewidth=0.7, alpha=0.5, linestyle="-.",
                     label=f"{label}: true bird mask")
    axis.set_xlabel("top-scoring patches pooled (%)")
    axis.set_ylabel("WGA, biased probe (%)")
    axis.set_title("pooling the top-scoring patches", fontsize=8.5)
    axis.legend(frameon=False, fontsize=5.5, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    quiet(axis)
    figure.tight_layout()
    save(figure, OUT, "foreground")
    plt.close(figure)


def plot_examples(plt, examples: dict, label: str) -> None:
    from PIL import Image

    rows = examples["examples"][::max(1, len(examples["examples"]) // 4)][:4]
    grid = examples["grid"]
    blocks = [str(block) for block in examples["blocks"]]
    shown = [block for block in ("16", "24", "32") if block in blocks] or blocks[-3:]
    columns = ["image", "bird mask", "border contrast", "first component", "surprise"] + \
              [f"bird query, block {block}" for block in shown] + [f"background query, block {shown[-1]}"]
    figure, axes = plt.subplots(len(rows), len(columns), figsize=(1.2 * len(columns), 1.3 * len(rows)), squeeze=False)

    def show(axis, values, image, cmap="viridis", query=None):
        array = np.array([np.nan if value is None else value for value in values], dtype=float).reshape(grid, grid)
        axis.imshow(np.asarray(image.convert("L")), cmap="gray", alpha=0.55)
        width = image.size[0]
        axis.imshow(array, cmap=cmap, interpolation="nearest", alpha=0.7, extent=(0, width, width, 0))
        if query is not None:
            cell = width / grid
            axis.scatter([(query % grid + 0.5) * cell], [(query // grid + 0.5) * cell], s=16, marker="x",
                         color="#00e5ff", linewidths=1.3)

    for row, example in enumerate(rows):
        image = Image.open(io.BytesIO(base64.b64decode(example["thumbnail_jpeg_base64"])))
        axes[row, 0].imshow(image)
        probability = example["waterbird_probability_cb_train"]
        axes[row, 0].set_ylabel(f"{GROUP_SHORT[example['group']]}\nP(water)={probability['target/full/all']:.2f}",
                                fontsize=6)
        show(axes[row, 1], example["bird_share"], image, cmap="gray")
        show(axes[row, 2], example["scores"]["border_contrast"], image)
        show(axes[row, 3], example["scores"]["pca"], image)
        show(axes[row, 4], example["scores"]["surprise"], image, cmap="magma")
        for offset, block in enumerate(shown):
            show(axes[row, 5 + offset], example["attention"][block]["bird"], image, cmap="magma",
                 query=example["queries"]["bird"])
        show(axes[row, 5 + len(shown)], example["attention"][shown[-1]]["background"], image, cmap="magma",
             query=example["queries"]["background"])
    for column, name in enumerate(columns):
        axes[0, column].set_title(name, fontsize=6.5)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(f"{label}: test images, label-free foreground scores and attention of one query patch (×)",
                    fontsize=8)
    figure.tight_layout()
    save(figure, OUT, f"examples_{label.replace('-', '').lower()}")
    plt.close(figure)


def round2_table(round2: dict) -> str:
    """LaTeX rows of the isolation test."""

    lines = []
    for label, result in round2.items():
        for encoder in ("target", "context"):
            if encoder not in result["isolation"]:
                continue
            entry = result["isolation"][encoder]
            cells = [f"{label}", encoder]
            for key in ("full/all", "full/bird_region", "bird_input"):
                cells += [f"{entry[key]['cb_train']['worst_group_accuracy']:.1f}",
                          f"{entry[key]['ds_train']['worst_group_accuracy']:.1f}"]
            cells += [f"{entry['full/background_region']['class_decodable']:.1f}",
                      f"{entry['background_input']['class_decodable']:.1f}",
                      f"{entry['full/bird_region']['background_decodable']:.1f}",
                      f"{entry['bird_input']['background_decodable']:.1f}"]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(rf"\multicolumn{{12}}{{l}}{{\footnotesize {label}: bird outline alone gives class "
                     rf"{result['isolation']['silhouette']['class_decodable']:.1f}\,\% (group-mean).}} \\")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- Spur-CIFAR10 and R1

CIFAR_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
CIFAR_PROBES = PROJECT_ROOT / "outputs" / "seeds" / "ijepa_spur_cifar10" / "seed_00" / "ijepa_vith14_in1k"
CIFAR_FINETUNE = (PROJECT_ROOT / "outputs" / "seeds" / "ijepa_finetune_spur_cifar10" / "seed_00"
                  / "ijepa_vith14_in1k")
R1_RUNS = PROJECT_ROOT / "outputs" / "seeds" / "ijepa_r1" / "seed_00"


def cifar_probes() -> dict[str, dict]:
    """Newest probe result per (train split, eval split) of frozen I-JEPA IN-1k on Spur-CIFAR10."""

    results: dict[str, dict] = {}
    for path in sorted(CIFAR_PROBES.glob("*/probe_features_epoch_0_*.json")):
        data = json.loads(path.read_text())
        results[f"{data['train_split']}_{data['eval_split']}"] = data
    return results


def cifar_finetune() -> dict[str, dict]:
    """Final test result of the fine-tuned head and of DFR on the fine-tuned encoder (newest fine-tuning run).

    Each entry carries ``accuracy``, ``worst_group_accuracy`` and ``group_accuracy`` (keyed
    "<class> with <colour class>_color") and, under ``last_epochs``, the mean and std of the last epochs.
    """

    paths = sorted(CIFAR_FINETUNE.glob("*/run.json"), key=lambda path: path.parent.name)
    if not paths:
        return {}
    data = json.loads(paths[-1].read_text())
    results = {}
    for head, key in (("finetuned_head", "finetuned"), ("dfr_head", "finetuned_dfr")):
        if head in data["final"]:
            results[key] = dict(data["final"][head]["test"], last_epochs=data["last_epochs"][head]["test"],
                                job=data["config"]["attempt_id"])
    return results


def cifar_group_matrix(result: dict) -> np.ndarray:
    """Test group accuracy as a [class, line colour] matrix (group id = 10 * class + colour)."""

    if "group_accuracy" in result:  # fine-tuning run: groups keyed by name
        accuracy = np.full((10, 10), np.nan)
        for name, value in result["group_accuracy"].items():
            label, colour = name.split(" with ")
            accuracy[CIFAR_CLASSES.index(label), CIFAR_CLASSES.index(colour.removesuffix("_color"))] = value
        return accuracy
    return np.array(result["group_metrics"]["val"]["accuracy"]).reshape(10, 10)


def cifar_summary(result: dict) -> dict[str, float]:
    accuracy = cifar_group_matrix(result)
    aligned = np.eye(10, dtype=bool)
    if "group_accuracy" in result:
        overall, worst, line = result["accuracy"], result["worst_group_accuracy"], float("nan")
    else:
        metrics = result["metrics"]
        overall, worst = metrics["Linear val acc"], metrics["Linear val worst-group acc"]
        line = metrics["Spurious probe last val acc"]
    return {"accuracy": overall, "worst_group": worst, "aligned": float(np.nanmean(accuracy[aligned])),
            "misaligned": float(np.nanmean(accuracy[~aligned])), "line_decodable": line}


def plot_cifar(plt, probes: dict[str, dict]) -> None:
    """Group accuracy heatmaps: frozen probes (top row) and, once run, fine-tuning (bottom row)."""

    panels = [("ds_train_test", "frozen: probe on group-balanced data (1,400 images)"),
              ("cb_train_test", "frozen: probe on biased data (44,680 images, 95% aligned)"),
              ("finetuned", "fine-tuned on the biased data, its own head"),
              ("finetuned_dfr", "fine-tuned, last layer retrained on balanced data (DFR)")]
    panels = [(key, title) for key, title in panels if key in probes]
    rows = (len(panels) + 1) // 2
    figure, axes = plt.subplots(rows, 2, figsize=(10.4, 4.6 * rows), squeeze=False,
                                gridspec_kw={"hspace": 0.45})
    axes = axes.ravel()
    for axis in axes[len(panels):]:
        axis.set_visible(False)
    axes = axes[:len(panels)]
    for index, (axis, (key, title)) in enumerate(zip(axes, panels)):
        accuracy = cifar_group_matrix(probes[key])
        image = axis.imshow(accuracy, cmap="Blues", vmin=40, vmax=100)
        for row in range(10):
            for column in range(10):
                value = accuracy[row, column]
                axis.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=5.5,
                          color="white" if value > 85 else INK)
        axis.set_xticks(range(10), CIFAR_CLASSES, rotation=60, ha="right", fontsize=7)
        axis.set_yticks(range(10), CIFAR_CLASSES if index % 2 == 0 else [], fontsize=7)
        if index >= len(panels) - 2:
            axis.set_xlabel("line colour, named by the class it marks in training")
        if index % 2 == 0:
            axis.set_ylabel("true class")
        summary = cifar_summary(probes[key])
        axis.set_title(f"{title}\nWGA {summary['worst_group']:.1f}, aligned {summary['aligned']:.1f}, "
                       f"misaligned {summary['misaligned']:.1f}", fontsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.colorbar(image, ax=list(axes), shrink=0.7, label="test accuracy of the group (%)")
    save(figure, OUT, "cifar_groups")
    plt.close(figure)


def cifar_table(probes: dict[str, dict]) -> str:
    """LaTeX rows: one per probe of frozen I-JEPA on Spur-CIFAR10."""

    names = {"ds_train_val": ("frozen, balanced", "val"), "ds_train_test": ("frozen, balanced", "test"),
             "cb_train_test": ("frozen, biased", "test"), "finetuned": ("fine-tuned, biased", "test"),
             "finetuned_dfr": ("fine-tuned + DFR", "test")}
    lines = []
    for key, (probe, split) in names.items():
        if key in probes:
            summary = cifar_summary(probes[key])
            line = "--" if np.isnan(summary["line_decodable"]) else f"{summary['line_decodable']:.1f}"
            lines.append(f"{probe} & {split} & {summary['accuracy']:.1f} & {summary['worst_group']:.1f} & "
                         f"{summary['aligned']:.1f} & {summary['misaligned']:.1f} & {line} \\\\")
    return "\n".join(lines) + "\n"


def r1_label(config: dict) -> str:
    """Legend and table label of an R1 run: the control, or R1 with its mode and weight."""

    weight = float(config["inv_weight"])
    if weight == 0:
        return "control ($\\lambda=0$)"
    return f"R1 {config.get('inv_mode', 'swap')} ($\\lambda={weight:g}$)"


def r1_runs() -> dict[str, dict]:
    """Newest R1 run per label (control, R1 swap, R1 drop, per weight); runs sort by job id.

    Only runs with the official four random target blocks count; the target-block runs share the study folder.
    """

    runs: dict[str, dict] = {}
    for path in sorted(R1_RUNS.glob("*/*/run.json"), key=lambda path: path.parent.name):
        data = json.loads(path.read_text())
        config = data["config"]
        if config.get("num_targets", 4) != 4 or config.get("target_placement", "random") != "random":
            continue
        runs[r1_label(config)] = data
    return dict(sorted(runs.items(), key=lambda item: (float(item[1]["config"]["inv_weight"]) > 0, item[0])))


def plot_r1(plt, runs: dict[str, dict]) -> None:
    panels = [
        ("worst-group accuracy (%)", [("worst_group_accuracy", "biased probe", "-"),
                                     ("worst_group_accuracy_balanced", "balanced probe", "--")]),
        ("probe accuracy (%), group mean", [("class_from_background", "class from background tokens", "-"),
                                            ("background_from_bird", "background from bird tokens", "--")]),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(10.0, 6.4))
    axes = axes.ravel()
    for axis, (ylabel, series) in zip(axes[:2], panels):
        for index, (label, run) in enumerate(runs.items()):
            epochs = [entry["epoch"] for entry in run["evaluations"]]
            for key, name, style in series:
                axis.plot(epochs, [entry["headline"][key] for entry in run["evaluations"]], style, marker="o",
                          markersize=3.5, linewidth=1.6, color=PALETTE[index],
                          label=f"{label}: {name}")
        axis.set_xlabel("continued-pretraining epoch")
        axis.set_ylabel(ylabel)
        quiet(axis)
        if axis is axes[1]:
            axis.set_ylim(70, 95)
            axis.legend(frameon=False, fontsize=6, loc="lower right")
        else:
            axis.legend(frameon=False, fontsize=6)
    axis = axes[2]
    for index, (label, run) in enumerate(runs.items()):
        epochs = [entry["epoch"] for entry in run["history"]]
        axis.plot(epochs, [entry["train"]["ijepa_loss"] for entry in run["history"]], "-", linewidth=1.6,
                  color=PALETTE[index], label=f"{label}: I-JEPA loss")
        axis.plot(epochs, [entry["train"]["inv_loss"] for entry in run["history"]], "--", linewidth=1.6,
                  color=PALETTE[index], label=f"{label}: invariance loss")
    axis.set_xlabel("continued-pretraining epoch")
    axis.set_ylabel("training loss")
    axis.set_ylim(0, 0.3)
    quiet(axis)
    axis.legend(frameon=False, fontsize=6, loc="upper right", ncol=2)
    axis = axes[3]
    for index, (label, run) in enumerate(runs.items()):
        evaluations = [entry for entry in run["evaluations"] if "token_rank" in entry["headline"]]
        if not evaluations:
            continue
        epochs = [entry["epoch"] for entry in evaluations]
        for key, name, style in (("token_rank", "patch tokens", "-"), ("image_rank", "image vectors", "--")):
            axis.plot(epochs, [entry["headline"][key] for entry in evaluations], style, marker="o",
                      markersize=3.5, linewidth=1.6, color=PALETTE[index], label=f"{label}: {name}")
    axis.set_xlabel("continued-pretraining epoch")
    axis.set_ylabel("effective rank (centred)")
    axis.set_ylim(bottom=0)
    quiet(axis)
    axis.legend(frameon=False, fontsize=6)
    figure.tight_layout()
    save(figure, OUT, "r1")
    plt.close(figure)


def r1_table(runs: dict[str, dict]) -> str:
    keys = ("worst_group_accuracy", "worst_group_accuracy_balanced", "border_contrast_wga", "bird_alone_wga",
            "class_from_background", "class_from_background_alone", "background_from_bird")
    def row(label: str, result: dict) -> str:
        rank = f"{result['token_rank']:.0f}" if "token_rank" in result else "--"
        return f"{label} & " + " & ".join(f"{result[key]:.1f}" for key in keys) + f" & {rank} \\\\"

    starts = [run["start"] for run in runs.values()]
    lines = [row("official checkpoint", next((start for start in starts if "token_rank" in start), starts[0]))]
    lines += [row(label, run["final"]) for label, run in runs.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    use_paper_style()
    import matplotlib.pyplot as plt

    round1 = {label: data for label, arm in RUNS.items() if (data := newest(arm, "diagnostics.json"))}
    round2 = {label: data for label, arm in RUNS.items() if (data := newest(arm, "round2.json"))}
    print(f"[INFO] Round 1: {sorted(round1)}; round 2: {sorted(round2)}")
    if round1:
        plot_depth(plt, round1)
        plot_mixing(plt, round1)
        plot_dilution(plt, round1)
        plot_predictor(plt, round1)
    OUT.mkdir(parents=True, exist_ok=True)
    table = OUT / "round2_isolation_rows.tex"
    if round2:
        plot_isolation(plt, round2)
        if "IN-1k" in round2:  # the summary reports IN-1k only
            plot_isolation(plt, {"IN-1k": round2["IN-1k"]}, "isolation_in1k")
        plot_error_by_area(plt, round2)
        plot_foreground(plt, round2)
        for label, arm in RUNS.items():
            if label in round2 and (examples := newest(arm, "examples.json")):
                plot_examples(plt, examples, label)
        table.write_text(round2_table(round2), encoding="utf-8")
    elif table.exists():
        table.unlink()
    if probes := cifar_probes() | cifar_finetune():
        plot_cifar(plt, probes)
        (OUT / "cifar_rows.tex").write_text(cifar_table(probes), encoding="utf-8")
    if runs := r1_runs():
        plot_r1(plt, runs)
        (OUT / "r1_rows.tex").write_text(r1_table(runs), encoding="utf-8")


if __name__ == "__main__":
    main()
