"""Compare the clean-trained and the spurious-trained I-JEPA encoders on the same held-out CIFAR-10 images.

    python -m cospro.cli.ijepa_cifar_line_compare --clean_run <clean run.json> --spurious_run <spurious run.json> \\
        --data_folder ~/Datasets
    python -m cospro.cli.ijepa_cifar_line_compare ... --features <features.pt>     # metrics and figures only

The two runs come from ``cospro.cli.ijepa_cifar_line_train``. Before anything is encoded the run refuses a
pair that is not matched: both runs complete, one clean and one spurious, the same recipe (initialization
fingerprint, seed, split IDs, optimizer, steps, crops, masks) and the same digests of the whole data order,
crop and mask sequence; each checkpoint must have the SHA-256, overlay, recipe and step count its run.json
records, and the official checkpoint loaded here must have the fingerprint both runs started from.

Evaluation protocol (frozen encoders, no training):

``encoders``   the EMA target encoder of each run at its final step, and (``--reference``, default on) the
               official frozen target encoder as an optional reference, never as the clean arm.
``readout``    mean of the last-layer patch tokens at 224 pixels, the readout of the Thursday comparison
               (``cospro.cli.ijepa_representation_shift``): Resize(224) bilinear, ImageNet normalization.
``panels``     the held-out images of ``--eval_split`` (default the 10,000 CIFAR-10 test images, IDs in
               ascending order). ``clean``: the CIFAR-10 pixels. ``lined``: the same images with the Spur-CIFAR10
               line in a colour assigned independently of the class (every colour 100 times per class for
               the full test set, seed 2026). Each batch is encoded by every encoder, so all encoders see
               the same pixels; the SHA-256 of each panel's input tensors is recorded.
``measures``   in the original feature space: the share of the 10 nearest neighbours (cosine, the image
               itself excluded) with the same class and with the same line colour, with chance levels; the
               paired clean-to-lined shift of every image; linear CKA of clean against lined features;
               logistic probes (L2 1e-3, standardized features) fitted on one half of the panel and scored on
               the other half, stratified by class and colour; per-image differences between the arms.
``figures``    one PCA fitted jointly on the clean and lined features of both trained encoders gives the
               common axes of every scatter plot; the reference is projected onto them and does not fit them.

Outputs: ``outputs/reports/<study>/seed_<NN>/<attempt>/`` with results.json, summary.md, panel_ids.csv and
the figures as PNG and PDF; the feature tensors go to
``<scratch>/features/Spur_SpLiCE/<study>/seed_<NN>/compare/<attempt>/features.pt``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import csv
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cospro.cli.ijepa_cifar_line_train import SCHEMA as TRAIN_SCHEMA
from cospro.cli.ijepa_structural_gate import parameter_fingerprint
from cospro.data.base import IMAGENET_MEAN, IMAGENET_STD, dataset_transforms
from cospro.data.spur_cifar10 import CIFAR10_CLASSES, LINE_COLORS, SpurCIFAR10Config, SpurCIFAR10Dataset
from cospro.evaluation.feature_space_compare import compare_encoder, joint_pca, paired_difference, project
from cospro.evaluation.representation_shift import linear_cka
from cospro.methods.cifar_line_pair import (
    PANEL_COLOR_SEED, PROBE_SPLIT_SEED, STUDY, balanced_line_colors, contingency, digest_array, digest_json,
    probe_halves, select_eval_ids,
)
from cospro.models.ijepa import IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import (
    PROJECT_ROOT, atomic_write_json, report, scratch_binary_directory, sha256_file,
)

SCHEMA = "ijepa-cifar-line-compare-v1"
FEATURE_SCHEMA = "ijepa-cifar-line-features-v1"
ARMS = {"clean_trained": "clean", "spurious_trained": "spurious"}
REFERENCE = "official_frozen"
LABELS = {"clean_trained": "I-JEPA adapted on clean CIFAR-10",
          "spurious_trained": "I-JEPA adapted on spurious CIFAR-10",
          REFERENCE: "Official I-JEPA (frozen, reference)"}
PANELS = ("clean", "lined")
READOUT = "EMA target encoder, mean of last-layer patch tokens (224 px)"
PREPROCESSING = "PIL 32 px -> Resize((224, 224)) bilinear -> ToTensor -> Normalize(ImageNet mean/std)"


class PairMismatch(ValueError):
    """The two runs, their checkpoints or the features do not form a verified matched pair."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clean_run", type=Path, required=True, help="run.json of the clean arm.")
    parser.add_argument("--spurious_run", type=Path, required=True, help="run.json of the spurious arm.")
    parser.add_argument("--reference", action=argparse.BooleanOptionalAction, default=True,
                        help="Also encode with the official frozen target encoder (optional reference).")
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty uses the scratch copy.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--features", type=Path, default=None, help="Reuse a features.pt of an earlier comparison.")
    parser.add_argument("--eval_split", default="test", choices=("val", "test"))
    parser.add_argument("--eval_per_class", type=int, default=0, help="Held-out images per class; 0 takes all.")
    parser.add_argument("--neighbours", type=int, default=10, help="k of the neighbour rates (Thursday: 10).")
    parser.add_argument("--l2", type=float, default=1e-3, help="L2 of the logistic probes (Thursday: 1e-3).")
    parser.add_argument("--pairs", type=int, default=50_000, help="Random image pairs for the typical distance.")
    parser.add_argument("--plot_points", type=int, default=3000, help="Images per scatter plot, balanced by class.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="Seed of the trained pair (output folder).")
    parser.add_argument("--study", default=STUDY)
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--save_features", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda",
                        help="cuda (default) refuses to start without a GPU; pass cpu explicitly for checks.")
    args = parser.parse_args(argv)
    if args.neighbours < 1 or args.plot_points < 10:
        parser.error("--neighbours must be positive and --plot_points at least 10.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("--device cuda but no GPU is visible; this run never falls back to CPU.")
    return args


# --------------------------------------------------------------------------- verification


def load_arm(path: Path, overlay: str) -> dict:
    """A training run, its checkpoint metadata and its target-encoder state, all checked against each other."""

    if not path.is_file():
        raise PairMismatch(f"{overlay} run.json not found: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if record.get("schema") != TRAIN_SCHEMA:
        problems.append(f"schema {record.get('schema')!r} is not {TRAIN_SCHEMA}")
    if record.get("status") != "complete":
        problems.append(f"status {record.get('status')!r}")
    if (record.get("overlay") or {}).get("overlay") != overlay:
        problems.append(f"overlay {(record.get('overlay') or {}).get('overlay')!r}, expected {overlay!r}")
    if record.get("labels_used_in_training") is not False:
        problems.append("labels_used_in_training is not False")
    recipe = record.get("recipe") or {}
    if digest_json(recipe) != record.get("recipe_sha256"):
        problems.append("recipe does not hash to its recorded recipe_sha256")
    if record.get("steps") != recipe.get("steps"):
        problems.append(f"ran {record.get('steps')} of {recipe.get('steps')} steps")
    checkpoint = record.get("checkpoint_record") or {}
    checkpoint_path = Path(checkpoint.get("path", ""))
    if not checkpoint or not checkpoint_path.is_file():
        problems.append(f"checkpoint missing: {checkpoint.get('path')!r}")
    if problems:
        raise PairMismatch(f"{path}: " + "; ".join(problems))
    actual = sha256_file(checkpoint_path)
    if actual != checkpoint.get("sha256"):
        raise PairMismatch(f"{checkpoint_path}: SHA-256 {actual[:16]} differs from run.json {checkpoint.get('sha256', '')[:16]}")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for key, expected in (("schema", TRAIN_SCHEMA), ("overlay", overlay), ("recipe_sha256", record["recipe_sha256"]),
                          ("steps", record["steps"]), ("arm", record["arm"])):
        if saved.get(key) != expected:
            raise PairMismatch(f"{checkpoint_path}: {key} {saved.get(key)!r} differs from {expected!r}")
    return {"path": path, "record": record, "run_sha256": sha256_file(path), "checkpoint_sha256": actual,
            "checkpoint_path": checkpoint_path, "state": saved["state"]}


def verify_pair(clean: dict, spurious: dict) -> list[dict]:
    """The checks that make the two runs a matched pair; raises ``PairMismatch`` on the first failure."""

    a, b = clean["record"], spurious["record"]
    checks = [
        ("same recipe (init, seed, split, optimizer, steps, crops, masks)", a["recipe"] == b["recipe"]
         and a["recipe_sha256"] == b["recipe_sha256"]),
        ("same data order over every step", a["sequence_sha256"]["order"] == b["sequence_sha256"]["order"]),
        ("same crops and flips over every step", a["sequence_sha256"]["views"] == b["sequence_sha256"]["views"]),
        ("same I-JEPA masks over every step", a["sequence_sha256"]["masks"] == b["sequence_sha256"]["masks"]),
        ("same final step", a["steps"] == b["steps"]),
        ("clean arm saw no line in its inputs", a["signal_check"]["input_differs_from_clean"] == 0),
        ("spurious arm inputs contained the line", b["signal_check"]["input_differs_from_clean"] > 0),
        ("different checkpoints", clean["checkpoint_sha256"] != spurious["checkpoint_sha256"]),
    ]
    for name, passed in checks:
        if not passed:
            raise PairMismatch(f"not a matched pair: {name} fails ({clean['path']} vs {spurious['path']})")
    return [{"check": name, "passed": True} for name, _ in checks]


# --------------------------------------------------------------------------- encoders and panel


def target_with_state(official: torch.nn.Module, state: dict) -> tuple[torch.nn.Module, int]:
    """A copy of the official target encoder with a run's trained target parameters, and how many changed."""

    encoder = copy.deepcopy(official)
    current = encoder.state_dict()
    update = state["target_encoder"]
    unknown = sorted(set(update) - set(current))
    if unknown:
        raise PairMismatch(f"checkpoint holds unknown target parameters {unknown[:3]}")
    changed = sum(int(not torch.equal(current[name].half(), value)) for name, value in update.items())
    current.update({name: value.to(current[name].dtype) for name, value in update.items()})
    encoder.load_state_dict(current, strict=True)
    return encoder.eval(), changed


class PanelImages(Dataset):
    def __init__(self, dataset, ids: np.ndarray, colors: np.ndarray | None, transform) -> None:
        self.dataset, self.ids, self.colors, self.transform = dataset, ids, colors, transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, row: int) -> torch.Tensor:
        color = None if self.colors is None else int(self.colors[row])
        return self.transform(self.dataset.render(int(self.ids[row]), color))


def build_panel(dataset, args) -> dict:
    subset = dataset.get_subset(args.eval_split)
    ids = np.asarray(subset.indices, dtype=np.int64)
    labels_all = dataset.y_array[torch.as_tensor(ids)].numpy()
    ids = select_eval_ids(ids, labels_all, args.eval_per_class, PANEL_COLOR_SEED)
    labels = dataset.y_array[torch.as_tensor(ids)].numpy().astype(np.int64)
    colors = balanced_line_colors(labels, len(LINE_COLORS), PANEL_COLOR_SEED)
    fit = probe_halves(labels, colors, PROBE_SPLIT_SEED)
    return {"ids": ids, "labels": labels, "colors": colors, "fit": fit,
            "sha256": digest_array(ids, labels, colors)}


@torch.no_grad()
def extract(dataset, panel: dict, encoders: dict, args) -> dict:
    """Features of every encoder on both panels; each batch goes through every encoder unchanged."""

    _, _, transform = dataset_transforms(next(iter(encoders.values())).spec.image_size, IMAGENET_MEAN, IMAGENET_STD)
    features: dict[str, dict[str, torch.Tensor]] = {name: {} for name in encoders}
    inputs: dict[str, str] = {}
    for panel_name in PANELS:
        colors = None if panel_name == "clean" else panel["colors"]
        loader = DataLoader(PanelImages(dataset, panel["ids"], colors, transform), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
        hasher = hashlib.sha256()
        chunks: dict[str, list[torch.Tensor]] = {name: [] for name in encoders}
        started = time.time()
        for batch in loader:
            hasher.update(batch.contiguous().numpy().tobytes())
            batch = batch.to(args.device, non_blocking=True)
            for name, encoder in encoders.items():
                chunks[name].append(encoder(batch).float().cpu())
        inputs[panel_name] = hasher.hexdigest()
        for name in encoders:
            features[name][panel_name] = torch.cat(chunks[name])
        print(f"[INFO] encoded the {panel_name} panel ({len(panel['ids'])} images) with {list(encoders)} in "
              f"{time.time() - started:.0f} s; inputs sha256 {inputs[panel_name][:16]}", flush=True)
    return {"features": features, "input_sha256": inputs}


def verify_features(payload: dict, panel: dict, arms: dict) -> None:
    """Features must hold the panel's IDs, labels and colours in order and come from these checkpoints."""

    if payload.get("schema") != FEATURE_SCHEMA:
        raise PairMismatch(f"features schema {payload.get('schema')!r}")
    for key in ("ids", "labels", "colors"):
        stored = np.asarray(payload[key])
        if stored.shape != panel[key].shape or not np.array_equal(stored, panel[key]):
            raise PairMismatch(f"features {key} differ from the evaluation panel; alignment cannot be verified")
    for name, overlay in ARMS.items():
        recorded = payload["encoders"].get(name, {}).get("checkpoint_sha256")
        if recorded != arms[overlay]["checkpoint_sha256"]:
            raise PairMismatch(f"features of {name} come from checkpoint {str(recorded)[:16]}, "
                               f"not {arms[overlay]['checkpoint_sha256'][:16]}")
    for name, panels in payload["features"].items():
        for panel_name in PANELS:
            matrix = panels[panel_name]
            if matrix.ndim != 2 or len(matrix) != len(panel["ids"]) or not torch.isfinite(matrix).all():
                raise PairMismatch(f"features of {name} on the {panel_name} panel: shape {tuple(matrix.shape)}")
    if set(payload["input_sha256"]) != set(PANELS):
        raise PairMismatch("features lack the input digest of a panel")


# --------------------------------------------------------------------------- figures


def plot_rows(labels: np.ndarray, count: int, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    per_class = max(1, count // len(np.unique(labels)))
    rows = [rng.choice(np.flatnonzero(labels == label), size=min(per_class, int((labels == label).sum())),
                       replace=False) for label in np.unique(labels)]
    return np.sort(np.concatenate(rows))


def make_figures(directory: Path, coords: dict, labels: np.ndarray, colors: np.ndarray, rows: np.ndarray,
                 metrics: dict, pca: dict) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    class_palette = plt.get_cmap("tab10").colors
    line_palette = [tuple(channel / 255 for channel in rgb) for rgb in LINE_COLORS]
    every = np.concatenate([coords[name][panel][rows] for name in coords for panel in PANELS])
    pad = 0.04 * (every.max(axis=0) - every.min(axis=0))
    limits = (every.min(axis=0) - pad, every.max(axis=0) + pad)
    axis_names = [f"joint PC{i + 1} ({100 * share:.1f} % of variance)" for i, share in enumerate(pca["explained"])]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#8a8f98", "axes.labelcolor": "#333333",
                         "xtick.color": "#555555", "ytick.color": "#555555"})

    def scatter(axis, xy, values, palette, title, note):
        axis.scatter(xy[rows, 0], xy[rows, 1], c=[palette[v] for v in values[rows]], s=7, alpha=0.8,
                     linewidths=0.15, edgecolors="#444444", rasterized=True)
        axis.set_xlim(limits[0][0], limits[1][0])
        axis.set_ylim(limits[0][1], limits[1][1])
        axis.set_title(title, fontsize=9.5, color="#333333")
        axis.text(0.02, 0.98, note, transform=axis.transAxes, va="top", fontsize=7.5, color="#333333",
                  bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.85, "pad": 2.5})
        axis.set_xlabel(axis_names[0])
        axis.set_ylabel(axis_names[1])
        axis.grid(color="#ececec", linewidth=0.6)
        axis.set_axisbelow(True)

    def note(name, panel):
        block = metrics[name]["neighbours"][panel]
        text = (f"10-NN same class {block['class']['mean']:.3f} (chance {block['class']['chance']:.3f})\n"
                f"10-NN same line colour {block['line_color']['mean']:.3f} (chance {block['line_color']['chance']:.3f})")
        if panel == "lined":
            probe = metrics[name]["probes"]["line_color_from_lined"]
            if probe.get("accuracy") is not None:
                text += f"\nline-colour probe {probe['accuracy']:.3f} (chance {probe['chance']:.2f})"
        return text

    class_handles = [Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=class_palette[i],
                            markeredgecolor="#444444", markeredgewidth=0.3, label=name)
                     for i, name in enumerate(CIFAR10_CLASSES)]
    line_handles = [Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=line_palette[i],
                           markeredgecolor="#444444", markeredgewidth=0.3, label=f"{name} colour")
                    for i, name in enumerate(CIFAR10_CLASSES)]
    footer = (f"Shared axes: one PCA fitted on the clean and lined features of both adapted encoders "
              f"({pca['fit_rows']} rows); {len(rows)} images shown, balanced by class. Descriptive only; "
              "measures are computed in the original feature space.")
    written = []

    def save(figure, stem):
        for suffix in ("png", "pdf"):
            path = directory / f"{stem}.{suffix}"
            figure.savefig(path, dpi=200 if suffix == "png" else None, bbox_inches="tight")
            written.append(path.name)
        plt.close(figure)

    trained = [name for name in ARMS if name in coords]
    figure, axes = plt.subplots(2, 2, figsize=(11, 10.5), squeeze=False)
    for row, name in enumerate(trained):
        xy = coords[name]["lined"]
        scatter(axes[row, 0], xy, labels, class_palette, f"{LABELS[name]}\nlined images, coloured by true class",
                note(name, "lined"))
        scatter(axes[row, 1], xy, colors, line_palette, f"{LABELS[name]}\nlined images, coloured by line colour",
                note(name, "lined"))
    axes[1, 0].legend(handles=class_handles, title="true class", loc="upper center", bbox_to_anchor=(0.5, -0.16),
                      ncol=5, frameon=False, fontsize=7.5)
    axes[1, 1].legend(handles=line_handles, title="line colour (assigned independently of class)",
                      loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, fontsize=7.5)
    figure.suptitle("Held-out CIFAR-10 test images with a line of a random colour", fontsize=11, color="#333333")
    figure.text(0.5, -0.04, footer, ha="center", fontsize=7.5, color="#555555", wrap=True)
    figure.tight_layout()
    save(figure, "feature_space_lined")

    figure, axes = plt.subplots(1, 2, figsize=(11, 5.6), squeeze=False)
    for column, name in enumerate(trained):
        scatter(axes[0, column], coords[name]["clean"], labels, class_palette,
                f"{LABELS[name]}\nclean images, coloured by true class", note(name, "clean"))
    axes[0, 0].legend(handles=class_handles, title="true class", loc="upper center", bbox_to_anchor=(1.1, -0.14),
                      ncol=10, frameon=False, fontsize=7.5)
    figure.suptitle("Held-out CIFAR-10 test images without a line", fontsize=11, color="#333333")
    figure.text(0.5, -0.1, footer, ha="center", fontsize=7.5, color="#555555", wrap=True)
    figure.tight_layout()
    save(figure, "feature_space_clean")

    if REFERENCE in coords:
        figure, axes = plt.subplots(1, 3, figsize=(15, 5.6), squeeze=False)
        scatter(axes[0, 0], coords[REFERENCE]["clean"], labels, class_palette,
                f"{LABELS[REFERENCE]}\nclean images, by true class", note(REFERENCE, "clean"))
        scatter(axes[0, 1], coords[REFERENCE]["lined"], labels, class_palette,
                f"{LABELS[REFERENCE]}\nlined images, by true class", note(REFERENCE, "lined"))
        scatter(axes[0, 2], coords[REFERENCE]["lined"], colors, line_palette,
                f"{LABELS[REFERENCE]}\nlined images, by line colour", note(REFERENCE, "lined"))
        axes[0, 0].legend(handles=class_handles, title="true class", loc="upper center",
                          bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=False, fontsize=7)
        axes[0, 2].legend(handles=line_handles, title="line colour", loc="upper center",
                          bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=False, fontsize=7)
        figure.suptitle("Reference: official frozen I-JEPA projected onto the same axes (not used to fit them)",
                        fontsize=11, color="#333333")
        figure.tight_layout()
        save(figure, "feature_space_reference")

    names = list(coords)
    encoder_colors = ("#2a78d6", "#eb6834", "#8a8f98")
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.2), squeeze=False)
    panels = [
        ("line-colour probe accuracy\n(lined images, held-out half)",
         [metrics[n]["probes"]["line_color_from_lined"].get("accuracy") or 0.0 for n in names],
         metrics[names[0]]["probes"]["line_color_from_lined"]["chance"]),
        ("10-NN same line colour\n(lined images)",
         [metrics[n]["neighbours"]["lined"]["line_color"]["mean"] for n in names],
         metrics[names[0]]["neighbours"]["lined"]["line_color"]["chance"]),
        ("10-NN same class\n(lined images)",
         [metrics[n]["neighbours"]["lined"]["class"]["mean"] for n in names],
         metrics[names[0]]["neighbours"]["lined"]["class"]["chance"]),
    ]
    for axis, (title, values, chance) in zip(axes[0], panels):
        bars = axis.bar(range(len(names)), values, color=encoder_colors[:len(names)], width=0.6)
        axis.axhline(chance, color="#333333", linestyle="--", linewidth=1, label=f"chance {chance:.3f}")
        axis.legend(loc="upper right", frameon=False, fontsize=7.5)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
        axis.set_xticks(range(len(names)), [LABELS[n].replace(" (frozen, reference)", "\n(frozen ref.)")
                                            .replace("I-JEPA adapted on ", "adapted on\n") for n in names], fontsize=7.5)
        axis.set_ylim(0, 1.05)
        axis.set_title(title, fontsize=9.5)
        axis.grid(axis="y", color="#ececec")
        axis.set_axisbelow(True)
    figure.suptitle("Readable (probe) versus organizing (neighbourhoods): line colour in the original feature space",
                    fontsize=10.5)
    figure.tight_layout()
    save(figure, "readable_vs_organizing")
    return written


# --------------------------------------------------------------------------- report


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_panel_csv(path: Path, dataset, panel: dict, rows: np.ndarray) -> None:
    plotted = np.zeros(len(panel["ids"]), dtype=bool)
    plotted[rows] = True
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "dataset_id", "cifar10_split", "cifar10_index", "label", "class", "line_color",
                         "line_color_name", "probe_half", "plotted"])
        for row, (identifier, label, color) in enumerate(zip(panel["ids"], panel["labels"], panel["colors"])):
            source = "train" if dataset._source_is_train[identifier] else "test"
            writer.writerow([row, int(identifier), source, int(dataset._source_indices[identifier]), int(label),
                             CIFAR10_CLASSES[label], int(color), f"{CIFAR10_CLASSES[color]}_color",
                             "fit" if panel["fit"][row] else "eval", int(plotted[row])])


def fmt(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def summary_markdown(results: dict) -> str:
    metrics, panel = results["metrics"], results["panel"]
    names = list(metrics)
    lines = [
        "# I-JEPA adapted on clean versus spurious CIFAR-10: feature-space comparison",
        "",
        f"Seed {results['seed']}, attempt `{results['attempt_id']}`, written {results['written_at']}.",
        "",
        "## What was compared",
        "",
        f"Two continuations of the official I-JEPA checkpoint `{results['recipe']['model']}` with the same "
        f"self-supervised recipe and the same {results['recipe']['train_images']:,} CIFAR-10 training images, order, "
        "crops, flips and masks. The only training difference is "
        "the input overlay: the spurious arm sees the Spur-CIFAR10 line (class colour on "
        f"{results['runs']['spurious']['color_equals_class']:.0%} of training images), the clean arm the same pixels "
        "without it. The official frozen encoder appears only as a reference.",
        "",
        "| arm | steps | checkpoint SHA-256 | line rows inside the crop |",
        "|---|---:|---|---:|",
    ]
    for overlay in ("clean", "spurious"):
        run = results["runs"][overlay]
        lines.append(f"| {overlay} | {run['steps']} | `{run['checkpoint_sha256'][:16]}` | "
                     f"{run['line_in_model_input']:.1%} |")
    lines += [
        "",
        f"Pair verification: {len(results['verification'])} checks passed (recipe `{results['recipe_sha256'][:16]}`, "
        "identical order, crop and mask digests, checkpoint hashes, official initialization fingerprint).",
        "",
        "## Protocol",
        "",
        f"- Held-out images: {panel['images']} CIFAR-10 {panel['eval_split']} images, IDs in ascending order "
        f"(`panel_ids.csv`, SHA-256 `{panel['sha256'][:16]}`).",
        "- Clean panel: the CIFAR-10 pixels. Lined panel: the same images with the Spur-CIFAR10 line in a colour "
        f"assigned independently of the class (seed {PANEL_COLOR_SEED}; per class each colour "
        + (f"exactly {panel['per_class_color_min']} times)." if panel['per_class_color_min'] == panel['per_class_color_max']
           else f"{panel['per_class_color_min']} to {panel['per_class_color_max']} times)."),
        f"- Readout: {READOUT}. Preprocessing: {PREPROCESSING}. Each batch went through every encoder.",
        f"- Neighbours: k = {results['config']['neighbours']} by cosine similarity, the image itself excluded.",
        f"- Probes: logistic, L2 {results['config']['l2']}, fitted on {panel['probe_fit_images']} images and scored "
        f"on the other {panel['probe_eval_images']} (halves stratified by class and line colour).",
        "",
        "## Results (original feature space)",
        "",
        "| measure | " + " | ".join(LABELS[n] for n in names) + " | chance |",
        "|---|" + "---:|" * (len(names) + 1),
    ]

    def row(title, getter, chance):
        lines.append(f"| {title} | " + " | ".join(fmt(getter(metrics[n])) for n in names) + f" | {fmt(chance)} |")

    first = metrics[names[0]]
    row("10-NN same class, clean images", lambda m: m["neighbours"]["clean"]["class"]["mean"],
        first["neighbours"]["clean"]["class"]["chance"])
    row("10-NN same class, lined images", lambda m: m["neighbours"]["lined"]["class"]["mean"],
        first["neighbours"]["lined"]["class"]["chance"])
    row("10-NN same line colour, lined images", lambda m: m["neighbours"]["lined"]["line_color"]["mean"],
        first["neighbours"]["lined"]["line_color"]["chance"])
    row("10-NN same assigned colour, clean images (control)", lambda m: m["neighbours"]["clean"]["line_color"]["mean"],
        first["neighbours"]["clean"]["line_color"]["chance"])
    row("line-colour probe, lined images", lambda m: m["probes"]["line_color_from_lined"]["accuracy"], 0.1)
    row("line-colour probe, clean images (control)", lambda m: m["probes"]["line_color_from_clean"]["accuracy"], 0.1)
    row("class probe, clean images", lambda m: m["probes"]["class_from_clean"]["accuracy"], 0.1)
    row("class probe, lined images", lambda m: m["probes"]["class_from_lined"]["accuracy"], 0.1)
    row("clean-to-lined cosine (paired)", lambda m: m["shift"]["cosine"], None)
    row("clean-to-lined shift / random-pair distance", lambda m: m["shift"]["shift_over_pair_distance"], None)
    row("share of shift explained by colour mean", lambda m: m["shift"]["common_direction_per_color"], None)
    row("10-NN overlap clean vs lined", lambda m: m["shift"]["neighbour_overlap"], None)
    row("linear CKA clean vs lined", lambda m: m["shift"]["linear_cka"], None)
    difference = results["differences"]["spurious_minus_clean"]
    lines += [
        "",
        "Per-image differences, spurious-trained minus clean-trained (same images, 95 % interval over images):",
        "",
    ]
    for key, value in difference.items():
        lines.append(f"- {key.replace('_', ' ')}: {value['mean']:+.4f} [{value['ci95'][0]:+.4f}, {value['ci95'][1]:+.4f}]")
    cross = results["differences"]["cka_between_arms"]
    lines += [f"- linear CKA between the two arms: clean images {cross['clean']:.4f}, lined images {cross['lined']:.4f}",
              "",
              "## How to read it",
              "",
              "- *Colour is readable* when the line-colour probe on lined images scores above 0.10; "
              "the probe on clean images is the control and should stay near 0.10.",
              "- *Colour organizes neighbourhoods* when the 10-NN same-line-colour rate on lined images rises above "
              "its chance level; a readable colour can still leave neighbourhoods organized by class.",
              "- The scatter plots share one jointly fitted PCA and are descriptive; the numbers above come from the "
              "full-dimensional features.",
              "- Clean versus lined training separates the effect of training on lined images from no line; it "
              "cannot tell learning the colour-class correlation apart from mere exposure to lines. A third arm with "
              "line colours drawn independently of the class (Spur-CIFAR10 with train correlation 0.1) would "
              "separate the two and is the recommended next control.",
              "- One seed: differences between arms carry no seed-to-seed spread yet.",
              "",
              "## Files",
              ""]
    lines += [f"- `{name}`" for name in results["files"]]
    lines += [f"- features (scratch): `{results['features']['path']}` (SHA-256 "
              f"`{str(results['features']['sha256'])[:16]}`)", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    started = time.time()
    out_dir = report(args.study, f"seed_{args.seed:02d}", args.attempt_id)
    if (out_dir / "results.json").exists():
        raise FileExistsError(f"{out_dir / 'results.json'} exists; choose another --attempt_id.")
    print(f"[results] Report directory: {out_dir}", flush=True)
    arms = {"clean": load_arm(args.clean_run, "clean"), "spurious": load_arm(args.spurious_run, "spurious")}
    verification = verify_pair(arms["clean"], arms["spurious"])
    recipe = arms["clean"]["record"]["recipe"]
    model = recipe["model"]

    dataset = SpurCIFAR10Dataset.from_config(SpurCIFAR10Config(root_dir=str(args.data_folder), **recipe["dataset_config"]))
    train_ids = np.asarray(dataset.get_subset("train").indices, dtype=np.int64)
    if digest_array(train_ids) != recipe["train_ids_sha256"]:
        raise PairMismatch("the training split IDs built here differ from the ones the runs trained on")
    verification.append({"check": "training split IDs rebuilt identically", "passed": True})
    panel = build_panel(dataset, args)
    train_overlap = np.intersect1d(panel["ids"], train_ids)
    if len(train_overlap):
        raise PairMismatch(f"{len(train_overlap)} evaluation images were training images")
    verification.append({"check": "evaluation images disjoint from training images", "passed": True})

    identity = {"study": args.study, "seed": args.seed, "arm": "compare", "attempt_id": args.attempt_id}
    if args.features is not None:
        payload = torch.load(args.features, map_location="cpu", weights_only=True)
        features_path = args.features
    else:
        world = build_ijepa_world_model(model, args.ckpt)
        fingerprint = digest_json([parameter_fingerprint(module) for module in world])
        if fingerprint != recipe["init_fingerprint"]:
            raise PairMismatch("the official checkpoint loaded here is not the initialization both runs started from")
        verification.append({"check": "official initialization fingerprint matches both runs", "passed": True})
        official = world[0].eval()
        del world
        encoders, encoder_info = {}, {}
        for name, overlay in ARMS.items():
            encoder, changed = target_with_state(official, arms[overlay]["state"])
            if changed == 0:
                raise PairMismatch(f"the {overlay} checkpoint leaves the target encoder unchanged")
            encoders[name] = encoder
            encoder_info[name] = {"overlay": overlay, "run_json": str(arms[overlay]["path"]),
                                  "checkpoint": str(arms[overlay]["checkpoint_path"]),
                                  "checkpoint_sha256": arms[overlay]["checkpoint_sha256"],
                                  "changed_target_tensors": changed}
        if args.reference:
            encoders[REFERENCE] = official
            encoder_info[REFERENCE] = {"overlay": None, "checkpoint": "official", "checkpoint_sha256": None,
                                       "init_fingerprint": fingerprint}
        for name in encoders:
            encoders[name] = encoders[name].to(args.device).eval()
        extracted = extract(dataset, panel, encoders, args)
        del encoders
        payload = {"schema": FEATURE_SCHEMA, "ids": torch.as_tensor(panel["ids"]),
                   "labels": torch.as_tensor(panel["labels"]), "colors": torch.as_tensor(panel["colors"]),
                   "fit": torch.as_tensor(panel["fit"]), "features": extracted["features"],
                   "input_sha256": extracted["input_sha256"], "encoders": encoder_info,
                   "readout": READOUT, "preprocessing": PREPROCESSING, "eval_split": args.eval_split,
                   "image_size": IJEPA_SPECS[model].image_size}
        features_path = None
        if args.save_features:
            features_path = scratch_binary_directory("features", identity) / "features.pt"
            if features_path.exists():
                raise FileExistsError(f"{features_path} exists; choose another --attempt_id.")
            features_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, features_path)
            print(f"[results] Saved features {features_path}", flush=True)
    payload["ids"], payload["labels"], payload["colors"] = (np.asarray(payload[key]) for key in ("ids", "labels", "colors"))
    verify_features(payload, panel, arms)
    verification.append({"check": "features aligned with panel IDs, labels, colours and checkpoints", "passed": True})

    labels = torch.as_tensor(panel["labels"])
    colors = torch.as_tensor(panel["colors"])
    fit = torch.as_tensor(panel["fit"])
    features = payload["features"]
    metrics, per_row = {}, {}
    for name in [*ARMS, REFERENCE]:
        if name not in features:
            continue
        metrics[name], per_row[name] = compare_encoder(features[name]["clean"], features[name]["lined"], labels, colors,
                                                       fit, args.neighbours, args.l2, args.pairs, args.seed,
                                                       args.device)
        print(f"[INFO] {name}: {json.dumps(metrics[name]['neighbours'])}", flush=True)
    differences = {
        "spurious_minus_clean": {
            f"{panel_name}_{measure}_neighbour_rate": paired_difference(per_row["clean_trained"][panel_name][measure],
                                                                        per_row["spurious_trained"][panel_name][measure])
            for panel_name in PANELS for measure in ("class", "line_color")},
        "cka_between_arms": {panel_name: round(linear_cka(features["clean_trained"][panel_name],
                                                          features["spurious_trained"][panel_name]), 4)
                             for panel_name in PANELS},
    }
    pca = joint_pca([features[name][panel_name] for name in ARMS for panel_name in PANELS])
    coords = {name: {panel_name: project(features[name][panel_name], pca) for panel_name in PANELS}
              for name in features}
    rows = plot_rows(panel["labels"], args.plot_points)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_panel_csv(out_dir / "panel_ids.csv", dataset, panel, rows)
    figures = make_figures(out_dir, coords, panel["labels"], panel["colors"], rows, metrics, pca)
    table = np.asarray(contingency(panel["labels"], panel["colors"], 10, 10))
    results = {
        "schema": SCHEMA,
        "status": "complete",
        "seed": args.seed,
        "attempt_id": args.attempt_id,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "recipe": recipe,
        "recipe_sha256": arms["clean"]["record"]["recipe_sha256"],
        "runs": {overlay: {"run_json": str(arm["path"]), "run_json_sha256": arm["run_sha256"],
                           "arm": arm["record"]["arm"], "steps": arm["record"]["steps"],
                           "checkpoint": str(arm["checkpoint_path"]), "checkpoint_sha256": arm["checkpoint_sha256"],
                           "sequence_sha256": arm["record"]["sequence_sha256"],
                           "line_in_model_input": arm["record"]["line_in_model_input"]["share"],
                           "signal_check": arm["record"]["signal_check"],
                           "color_equals_class": arm["record"]["overlay"].get("color_equals_class", 0.0),
                           "slurm_job_id": arm["record"].get("slurm_job_id")}
                 for overlay, arm in arms.items()},
        "verification": verification,
        "protocol": {"encoders": {name: LABELS[name] for name in features}, "readout": READOUT,
                     "preprocessing": PREPROCESSING, "panels": list(PANELS),
                     "lined_panel_colors": f"balanced within class, independent of class, seed {PANEL_COLOR_SEED}",
                     "neighbours": f"k={args.neighbours}, cosine, self excluded",
                     "probes": f"logistic L2 {args.l2}, standardized, fit/eval halves stratified by class x colour "
                               f"(seed {PROBE_SPLIT_SEED})",
                     "projection": "one PCA (covariance eigenvectors) fitted on clean and lined features of both "
                                   "adapted encoders; reference projected, not fitted"},
        "panel": {"eval_split": args.eval_split, "images": int(len(panel["ids"])), "sha256": panel["sha256"],
                  "ids_sha256": digest_array(panel["ids"]), "input_sha256": payload["input_sha256"],
                  "class_counts": np.bincount(panel["labels"], minlength=10).tolist(),
                  "color_counts": np.bincount(panel["colors"], minlength=10).tolist(),
                  "class_by_color": table.tolist(), "per_class_color_min": int(table.min()),
                  "per_class_color_max": int(table.max()), "probe_fit_images": int(panel["fit"].sum()),
                  "probe_eval_images": int((~panel["fit"]).sum()), "plotted_images": int(len(rows))},
        "metrics": metrics,
        "differences": differences,
        "pca": {"explained": pca["explained"], "fit_rows": pca["fit_rows"], "fit_sets": [
            f"{name}/{panel_name}" for name in ARMS for panel_name in PANELS]},
        "features": {"path": str(features_path) if features_path else None,
                     "sha256": sha256_file(features_path) if features_path else None,
                     "encoders": payload["encoders"]},
        "files": sorted(figures + ["panel_ids.csv", "summary.md", "results.json"]),
        "panel_ids_sha256": sha256_file(out_dir / "panel_ids.csv"),
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "summary.md").write_text(summary_markdown(results), encoding="utf-8")
    path = atomic_write_json(out_dir / "results.json", results)
    print(f"[results] Wrote {path} and {len(figures)} figure files", flush=True)
    return path


if __name__ == "__main__":
    main()
