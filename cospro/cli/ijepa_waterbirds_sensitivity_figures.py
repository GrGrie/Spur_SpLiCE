"""Figures for ``cospro.cli.ijepa_waterbirds_sensitivity``: how far each encoder's features move without the bird
or without the background.

    python -m cospro.cli.ijepa_waterbirds_sensitivity_figures \\
        --report_dir outputs/reports/ijepa_waterbirds_sensitivity/seed_00/<attempt>

Runs on the local PC (plotting only) from ``results.json`` and ``per_image.csv``; writes into
``<report_dir>/figures/``:

``sensitivity_overview.png``  one row per encoder, one panel per measure: median shift (dot) and the middle
                              half of the images (bar). Shift 1 = as different as two unrelated images.
``sensitivity_hist.png``      histograms of the two image-vector shifts for the official encoder and the
                              encoders named by ``--highlight``.
``figures.json``              inputs and the files written.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MEASURES = {
    "vector_bird_removed": "image vector,\nbird removed",
    "vector_background_removed": "image vector,\nbackground removed",
    "bird_tokens_background_removed": "bird tokens,\nbackground removed",
    "background_tokens_bird_removed": "background tokens,\nbird removed",
}
HIGHLIGHT_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
OFFICIAL_COLOR = "#8a8f98"
TEXT = "#333333"
MUTED = "#666666"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report_dir", type=Path, required=True)
    parser.add_argument("--highlight", default="ijepa_cross_context/ijepa_vith14_in1k_waterbirds_plain",
                        help="Comma-separated encoder labels drawn in colour (besides the official encoder).")
    parser.add_argument("--out_dir", type=Path, default=None, help="default: <report_dir>/figures")
    return parser.parse_args(argv)


def short(label: str) -> str:
    """Readable name: study prefix and model name trimmed."""

    study, _, arm = label.partition("/")
    if not arm:
        return "official (frozen)"
    arm = arm.replace("ijepa_vith14_in1k_", "").replace("waterbirds_", "")
    tag = {"ijepa_regularizers": "reg v1", "ijepa_regularizers_v2": "reg v2", "ijepa_cross_context": "cross-ctx",
           "ijepa_structural_pilot": "pilot"}.get(study, study)
    return f"{arm} ({tag})"


def read_rows(path: Path) -> dict[str, dict[str, np.ndarray]]:
    values: dict[str, dict[str, list[float]]] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            entry = values.setdefault(row["encoder"], {name: [] for name in MEASURES})
            for name in MEASURES:
                entry[name].append(float(row[f"{name}_distance"]))
    return {label: {name: np.asarray(v) for name, v in entry.items()} for label, entry in values.items()}


def color_of(label: str, highlights: list[str]) -> str:
    if label == "official":
        return OFFICIAL_COLOR
    if label in highlights:
        return HIGHLIGHT_COLORS[highlights.index(label) % len(HIGHLIGHT_COLORS)]
    return "#444444"


def overview(path: Path, rows: dict, highlights: list[str]) -> None:
    labels = list(rows)
    figure, axes = plt.subplots(1, len(MEASURES), figsize=(3.3 * len(MEASURES) + 2.2, 0.38 * len(labels) + 1.8),
                                sharey=True)
    y = np.arange(len(labels))[::-1]
    for axis, (name, title) in zip(axes, MEASURES.items()):
        for position, label in zip(y, labels):
            q25, median, q75 = np.percentile(rows[label][name], [25, 50, 75])
            color = color_of(label, highlights)
            axis.plot([q25, q75], [position, position], color=color, linewidth=3, alpha=0.35, solid_capstyle="round")
            axis.plot([median], [position], "o", color=color, markersize=6)
        axis.set_title(title, fontsize=10, color=TEXT)
        axis.grid(axis="x", color="#ececec")
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.set_xlim(left=0)
    axes[0].set_yticks(y, [short(label) for label in labels], fontsize=8.5)
    for tick, label in zip(axes[0].get_yticklabels(), labels):
        tick.set_color(color_of(label, highlights) if label == "official" or label in highlights else TEXT)
    figure.suptitle("How far do the features move when part of the image is removed? (Waterbirds validation)",
                    fontsize=11.5, color=TEXT)
    figure.text(0.5, -0.02, "Shift = distance between the features with and without the region, divided by the "
                "typical distance between two different images (1 = as different as two unrelated images). "
                "Dot: median image; bar: middle half of the images.", ha="center", fontsize=8.5, color=MUTED,
                wrap=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def histograms(path: Path, rows: dict, highlights: list[str]) -> None:
    labels = [label for label in rows if label == "official" or label in highlights]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for axis, name in zip(axes, ("vector_bird_removed", "vector_background_removed")):
        upper = max(float(np.percentile(rows[label][name], 99.5)) for label in labels)
        bins = np.linspace(0, upper, 60)
        for label in labels:
            values, color = rows[label][name], color_of(label, highlights)
            axis.hist(values, bins=bins, color=color, alpha=0.15)
            axis.hist(values, bins=bins, color=color, histtype="step", linewidth=1.8,
                      label=f"{short(label)} (median {np.median(values):.2f})")
        axis.set_title(MEASURES[name].replace("\n", " "), fontsize=10.5, color=TEXT)
        axis.set_xlabel("shift (1 = as different as two unrelated images)", fontsize=9.5, color=TEXT)
        axis.legend(frameon=False, fontsize=8.5)
        axis.grid(axis="y", color="#ececec")
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel("number of validation images", fontsize=9.5, color=TEXT)
    figure.suptitle("How far the image vector moves without the bird and without the background",
                    fontsize=11.5, color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    results = json.loads((args.report_dir / "results.json").read_text(encoding="utf-8"))
    rows = read_rows(args.report_dir / "per_image.csv")
    highlights = [label for label in args.highlight.split(",") if label in rows]
    out_dir = args.out_dir or args.report_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    overview(out_dir / "sensitivity_overview.png", rows, highlights)
    histograms(out_dir / "sensitivity_hist.png", rows, highlights)
    record = {"schema": "ijepa_waterbirds_sensitivity_figures/v1", "report_attempt": results["attempt_id"],
              "encoders": list(rows), "highlight": highlights,
              "files": ["sensitivity_overview.png", "sensitivity_hist.png"]}
    (out_dir / "figures.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"[results] Figures in {out_dir}", flush=True)
    return out_dir


if __name__ == "__main__":
    main()
