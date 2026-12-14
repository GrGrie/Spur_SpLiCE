"""Readable figures for the I-JEPA CIFAR line arms (``ijepa_cifar_line_compare`` or ``ijepa_cifar_line_eval``).

    python -m cospro.cli.ijepa_cifar_line_figures \\
        --compare_dir outputs/reports/ijepa_cifar_line_pair/seed_00/job25951785 \\
        --features <local copy of the compare run's features.pt>

Runs on the local PC (plotting only). It reads the panel features the run saved and its ``results.json``
(every trained arm it holds: clean, random and spurious) and writes into ``<compare_dir>/figures/``:

``feature_space_tsne.png``  one t-SNE map per encoder of the same held-out test images with a line in a
                            class-independent colour: top row coloured by class, bottom row by line colour.
                            Each panel carries the matching 10-nearest-neighbour rate from ``results.json``.
``line_shift.png``          per image, the cosine similarity between its features without and with the line,
                            for both encoders (1 = the line leaves the features unchanged).
``wga.png``                 (eval runs only) worst-group accuracy of the biased and balanced heads, and the
                            biased head's accuracy on aligned and misaligned test images, per encoder.
``figures.json``            parameters, input digests and the per-encoder numbers shown in the figures.

t-SNE runs separately per encoder on L2-normalized features reduced to 50 PCA components, so the two maps
share no axes; their shapes are comparable, their coordinates are not.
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
import matplotlib.patheffects as path_effects  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

from cospro.data.spur_cifar10 import CIFAR10_CLASSES, LINE_COLORS  # noqa: E402

ARM_LABELS = {"clean_trained": "Trained on CIFAR-10",
              "random_trained": "Trained on CIFAR-10 + random-colour lines",
              "spurious_trained": "Trained on Spur-CIFAR10",
              "official_frozen": "Official I-JEPA (frozen)"}
ARM_COLORS = {"clean_trained": "#2a78d6", "random_trained": "#1baf7a", "spurious_trained": "#eb6834",
              "official_frozen": "#8a8f98"}
TRAINED = ("clean_trained", "random_trained", "spurious_trained")
LINE_COLOR_NAMES = ["red", "green", "yellow", "blue", "orange", "purple", "cyan", "magenta", "lime", "pink"]
SCHEMA = "ijepa_cifar_line_figures/v2"
TEXT = "#333333"
MUTED = "#666666"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare_dir", type=Path, required=True,
                        help="report folder of the compare run (holds results.json)")
    parser.add_argument("--features", type=Path, default=None,
                        help="features.pt of the compare run; default: the path recorded in results.json")
    parser.add_argument("--out_dir", type=Path, default=None, help="default: <compare_dir>/figures")
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--pca_components", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_jobs", type=int, default=4)
    return parser.parse_args(argv)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized(features: torch.Tensor) -> np.ndarray:
    array = features.double().numpy()
    return array / np.linalg.norm(array, axis=1, keepdims=True)


def tsne_map(features: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    reduced = PCA(n_components=args.pca_components, random_state=args.seed).fit_transform(features)
    return TSNE(n_components=2, perplexity=args.perplexity, init="pca", learning_rate="auto",
                random_state=args.seed, n_jobs=args.n_jobs).fit_transform(reduced)


def strip(axis) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color("#dddddd")


def tsne_figure(path: Path, maps: dict, labels: np.ndarray, colors: np.ndarray, numbers: dict) -> None:
    class_palette = plt.get_cmap("tab10").colors
    line_palette = np.asarray(LINE_COLORS) / 255.0
    halo = [path_effects.withStroke(linewidth=3, foreground="white")]
    arms = list(maps)
    figure, axes = plt.subplots(2, len(arms), figsize=(5.5 * len(arms), 10.5), squeeze=False)
    for column, name in enumerate(arms):
        xy = maps[name]
        top, bottom = axes[0, column], axes[1, column]
        top.scatter(xy[:, 0], xy[:, 1], s=2.5, c=np.asarray(class_palette)[labels], linewidths=0, rasterized=True)
        for label, class_name in enumerate(CIFAR10_CLASSES):
            centre = np.median(xy[labels == label], axis=0)
            top.text(centre[0], centre[1], class_name, ha="center", va="center", fontsize=9, color=TEXT,
                     weight="bold", path_effects=halo)
        bottom.scatter(xy[:, 0], xy[:, 1], s=2.5, c=line_palette[colors], linewidths=0.1, edgecolors="#00000040",
                       rasterized=True)
        top.set_title(f"{ARM_LABELS[name]}\ncoloured by class", fontsize=11, color=TEXT)
        bottom.set_title(f"{ARM_LABELS[name]}\ncoloured by line colour", fontsize=11, color=TEXT)
        top.set_xlabel(f"{numbers[name]['class']:.0%} of each image's 10 nearest neighbours share its class",
                       fontsize=9.5, color=MUTED)
        bottom.set_xlabel(f"{numbers[name]['line_color']:.0%} of each image's 10 nearest neighbours share its "
                          "line colour", fontsize=9.5, color=MUTED)
        strip(top)
        strip(bottom)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=6, color=line_palette[index],
                          markeredgecolor="#00000040", label=LINE_COLOR_NAMES[index])
               for index in range(len(LINE_COLORS))]
    figure.legend(handles=handles, title="line colour", loc="lower center", ncol=10, frameon=False, fontsize=8.5,
                  title_fontsize=9, bbox_to_anchor=(0.5, -0.005))
    figure.suptitle("Same 10,000 CIFAR-10 test images, each with a line of a random colour (unrelated to the class)",
                    fontsize=12, color=TEXT)
    figure.text(0.5, 0.935, "t-SNE map per model: nearby points have similar features; the axes have no units.",
                ha="center", fontsize=9.5, color=MUTED)
    figure.tight_layout(rect=(0, 0.04, 1, 0.93))
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def shift_figure(path: Path, cosines: dict) -> None:
    figure, axis = plt.subplots(figsize=(9, 5))
    low = min(float(np.quantile(values, 0.002)) for values in cosines.values())
    bins = np.linspace(low, 1.0, 80)
    for name, values in cosines.items():
        axis.hist(values, bins=bins, color=ARM_COLORS[name], alpha=0.18)
        axis.hist(values, bins=bins, color=ARM_COLORS[name], histtype="step", linewidth=1.8,
                  label=f"{ARM_LABELS[name]} (average {values.mean():.2f})")
        axis.axvline(values.mean(), color=ARM_COLORS[name], linewidth=2)
    axis.set_xlabel("cosine similarity between the features of the same image without and with the line",
                    fontsize=10, color=TEXT)
    axis.set_ylabel("number of test images (of 10,000)", fontsize=10, color=TEXT)
    axis.set_title("How much does adding the line change each image's features?", fontsize=12, color=TEXT,
                   pad=34)
    axis.text(0.5, 1.03, "Each test image is encoded twice, without and with a line.\n"
              "The histogram counts images by how similar the two feature vectors are.",
              transform=axis.transAxes, ha="center", va="bottom", fontsize=9, color=MUTED)
    axis.text(0.0, -0.2, "← line changes the features more", transform=axis.transAxes, ha="left",
              va="center", fontsize=9, color=MUTED)
    axis.text(1.0, -0.2, "line changes the features less →", transform=axis.transAxes, ha="right",
              va="center", fontsize=9, color=MUTED)
    axis.legend(frameon=False, fontsize=9.5, loc="upper left")
    axis.grid(axis="y", color="#ececec")
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def wga_figure(path: Path, heads: dict) -> None:
    names = [name for name in (*TRAINED, "official_frozen") if name in heads]
    short = {"clean_trained": "CIFAR-10", "random_trained": "CIFAR-10 +\nrandom-colour lines",
             "spurious_trained": "Spur-CIFAR10", "official_frozen": "none\n(official I-JEPA)"}
    ticks = [short[name] for name in names]
    x = np.arange(len(names))
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 5.2))
    panels = [
        (left, "Worst-group accuracy (lowest of the 100 class \u00d7 line-colour groups)",
         [("biased", "worst_group_accuracy", "head trained on Spur-CIFAR10 (95 % aligned)", 1.0),
          ("balanced", "worst_group_accuracy", "head trained on group-balanced data", 0.45)]),
        (right, "Head trained on Spur-CIFAR10: does it follow the line colour?",
         [("biased", "aligned_accuracy", "test images whose line has the class colour", 1.0),
          ("biased", "misaligned_accuracy", "test images whose line has another colour", 0.45)]),
    ]
    width = 0.38
    for axis, title, bars in panels:
        for offset, (head, key, label, alpha) in zip((-width / 2, width / 2), bars):
            values = [heads[name][head][key] for name in names]
            rects = axis.bar(x + offset, values, width=width - 0.04, color=[ARM_COLORS[n] for n in names], alpha=alpha,
                             edgecolor=[ARM_COLORS[n] for n in names], linewidth=1.2, label=label)
            for rect, value in zip(rects, values):
                axis.text(rect.get_x() + rect.get_width() / 2, value + 1, f"{value:.0f}", ha="center", va="bottom",
                          fontsize=8.5, color=TEXT)
        axis.set_xticks(x, ticks, fontsize=9)
        axis.set_xlabel("I-JEPA continued on", fontsize=9.5, color=TEXT)
        axis.set_ylim(0, 108)
        axis.set_ylabel("accuracy on test images (%)", fontsize=9.5, color=TEXT)
        axis.set_title(title, fontsize=10.5, color=TEXT)
        axis.grid(axis="y", color="#ececec")
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        legend = axis.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
        for handle in legend.legend_handles:
            handle.set_color("#888888")
    figure.text(0.5, -0.03, "Solid bars: first legend entry; light bars: second. Linear heads on frozen features "
                "(mean of patch tokens).", ha="center", fontsize=8.5, color=MUTED)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    started = time.time()
    results = json.loads((args.compare_dir / "results.json").read_text(encoding="utf-8"))
    features_path = args.features or Path(results["features"]["path"])
    features_sha = sha256_file(features_path)
    if features_sha != results["features"]["sha256"]:
        raise ValueError(f"{features_path} has SHA-256 {features_sha[:16]}, results.json records "
                         f"{results['features']['sha256'][:16]}")
    payload = torch.load(features_path, map_location="cpu", weights_only=True)
    labels = np.asarray(payload["labels"], dtype=np.int64)
    colors = np.asarray(payload["colors"], dtype=np.int64)
    out_dir = args.out_dir or args.compare_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = [name for name in TRAINED if name in payload["features"] and name in results["metrics"]]
    maps, cosines, numbers = {}, {}, {}
    for name in arms:
        clean = normalized(payload["features"][name]["clean"])
        lined = normalized(payload["features"][name]["lined"])
        cosines[name] = (clean * lined).sum(axis=1)
        print(f"[INFO] t-SNE for {name} on {len(lined)} lined images", flush=True)
        maps[name] = tsne_map(lined, args)
        block = results["metrics"][name]["neighbours"]["lined"]
        numbers[name] = {"class": block["class"]["mean"], "line_color": block["line_color"]["mean"],
                         "mean_clean_to_lined_cosine": round(float(cosines[name].mean()), 4)}

    tsne_figure(out_dir / "feature_space_tsne.png", maps, labels, colors, numbers)
    shift_figure(out_dir / "line_shift.png", cosines)
    files = ["feature_space_tsne.png", "line_shift.png"]
    if "heads" in results:
        wga_figure(out_dir / "wga.png", results["heads"])
        files.append("wga.png")
    record = {
        "schema": SCHEMA, "status": "complete", "compare_dir": str(args.compare_dir).replace("\\", "/"),
        "compare_attempt": results["attempt_id"], "features_sha256": features_sha,
        "tsne": {"perplexity": args.perplexity, "pca_components": args.pca_components, "seed": args.seed,
                 "input": "lined panel, L2-normalized, PCA then t-SNE per encoder"},
        "arms": arms, "numbers": numbers, "files": files,
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "figures.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"[results] Figures in {out_dir}", flush=True)
    return out_dir


if __name__ == "__main__":
    main()
