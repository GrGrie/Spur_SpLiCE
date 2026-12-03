"""Picture figures for the I-JEPA reports from ``visuals.json`` of ``cospro.cli.ijepa_visual_examples``.

Reads the newest ``visuals.json`` of the IN-1k Waterbirds arm (or the file given) and writes
``paper/ijepa_diagnostics/figures/visual_*.pdf`` and ``.png``, one figure per hypothesis:

* ``visual_h1_depth``: where a balanced probe finds the class and the background, block by block;
* ``visual_h2_mixing``: class evidence on the whole image and with the bird removed; attention of one patch;
* ``visual_h3_votes`` and ``visual_h3_area``: the biased probe's votes by patch, and minority images by bird size;
* ``visual_h4_targets``: I-JEPA's target blocks over the bird;
* ``visual_h5_predictor``: the bird the predictor imagines from the background, and its surprise map.

Evidence maps use one diverging scale: blue patches push the probe toward the true answer, orange patches away
from it. The bird outline (patches at least half bird) is drawn in black.

    python -m tools.paper.plot_ijepa_visuals [path/to/visuals.json]
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np

from tools.paper.figure_style import INK, MUTED, PALETTE, save, use_paper_style
from cospro.tracking.artifacts import PROJECT_ROOT

SEEDS = PROJECT_ROOT / "outputs" / "seeds" / "ijepa_diagnostics" / "seed_00"
OUT = PROJECT_ROOT / "paper" / "ijepa_diagnostics" / "figures"
ARM = "ijepa_vith14_in1k_waterbirds"
MINORITY = ("landbird on water", "waterbird on land")
SHORT = {"landbird on land": "land bird on land", "landbird on water": "land bird on water*",
         "waterbird on land": "water bird on land*", "waterbird on water": "water bird on water"}


def newest(path: str | None = None) -> dict | None:
    if path:
        return json.loads(Path(path).read_text())
    files = sorted((SEEDS / ARM).glob("*/visuals.json"), key=lambda item: item.parent.name)
    return json.loads(files[-1].read_text()) if files else None


def thumbnail(entry: dict) -> np.ndarray:
    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(entry["thumbnail_jpeg_base64"]))).convert("RGB")
    return np.asarray(image)


def as_grid(values: list, grid: int) -> np.ndarray:
    return np.array([np.nan if value is None else value for value in values], dtype=float).reshape(grid, grid)


def evidence_map():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("evidence", [PALETTE[1], "#ffffff", PALETTE[0]])


def outline(axis, entry: dict, grid: int, colour: str = "black") -> None:
    share = as_grid(entry["bird_share"], grid)
    if share.max() >= 0.5 > share.min():
        centres = np.arange(grid)
        axis.contour(centres, centres, share, levels=[0.5], colors=colour, linewidths=1.0)


def blank(axis) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def show_image(axis, entry: dict, title: str | None = None) -> None:
    axis.imshow(thumbnail(entry))
    blank(axis)
    if title:
        axis.set_title(title, fontsize=7)


def underlay(axis, entry: dict, grid: int) -> tuple[float, float, float, float]:
    """A faint grey copy of the photo on the patch grid; returns the extent maps share with it."""

    extent = (-0.5, grid - 0.5, grid - 0.5, -0.5)
    axis.imshow(thumbnail(entry).mean(axis=2), cmap="gray", extent=extent, vmin=0, vmax=255)
    return extent


def show_map(axis, values: np.ndarray, entry: dict, grid: int, limit: float, cmap=None, title: str = "",
             marker: int | None = None) -> object:
    extent = underlay(axis, entry, grid)
    image = axis.imshow(values, cmap=cmap or evidence_map(), vmin=-limit if cmap is None else 0, vmax=limit,
                        interpolation="nearest", alpha=0.78, extent=extent)
    outline(axis, entry, grid)
    if marker is not None:
        axis.plot(marker % grid, marker // grid, marker="*", color=PALETTE[3], markersize=9,
                  markeredgecolor="black", markeredgewidth=0.6)
    blank(axis)
    axis.set_title(title, fontsize=7)
    return image


def pick(examples: list[dict], groups: tuple[str, ...], count: int) -> list[dict]:
    """Up to ``count`` examples, cycling through ``groups`` in order, then any others."""

    chosen = []
    pools = {group: [entry for entry in examples if entry["group"] == group] for group in groups}
    while len(chosen) < count and any(pools.values()):
        for group in groups:
            if pools[group] and len(chosen) < count:
                chosen.append(pools[group].pop(0))
    rest = [entry for entry in examples if entry not in chosen]
    return chosen + rest[:count - len(chosen)]


def toward_truth(values: list, positive: bool, grid: int) -> np.ndarray:
    return as_grid(values, grid) * (1 if positive else -1)


def colourbar_below(figure, image, axis, label: str, span: float = 1.0, offset: float = -0.18) -> None:
    """A horizontal colour bar under ``axis``, ``span`` axis widths long; the subplot grid keeps its shape."""

    cax = axis.inset_axes([0.05, offset, span - 0.1, 0.06])
    bar = figure.colorbar(image, cax=cax, orientation="horizontal")
    bar.set_label(label, fontsize=7)
    bar.ax.tick_params(labelsize=6)


def colourbar(figure, image, axes, label: str) -> None:
    bar = figure.colorbar(image, ax=axes, shrink=0.8, pad=0.02)
    bar.set_label(label, fontsize=7)
    bar.ax.tick_params(labelsize=6)


def plot_depth(plt, data: dict) -> None:
    grid, blocks = data["grid"], data["blocks"]
    examples = pick(data["examples"], MINORITY, 2)
    rows = [(entry, kind) for entry in examples for kind in ("class", "background")]

    def raw(entry, kind, block):
        positive = entry["label"] == 1 if kind == "class" else entry["background"] == 1
        return toward_truth(entry["depth"][str(block)][kind], positive, grid)

    # Token scores shrink with depth; scale each block and probe by its 98th percentile over the shown images.
    scale = {(kind, block): np.nanpercentile(np.abs(np.concatenate([raw(entry, kind, block).ravel()
                                                                    for entry in examples])), 98) or 1.0
             for kind in ("class", "background") for block in blocks}
    figure, axes = plt.subplots(len(rows), len(blocks) + 1, figsize=(1.45 * (len(blocks) + 1) + 0.8, 1.5 * len(rows)),
                                squeeze=False)
    for row, (entry, kind) in enumerate(rows):
        maps = [raw(entry, kind, block) / scale[(kind, block)] for block in blocks]
        limit = 1.0
        if kind == "class":
            show_image(axes[row, 0], entry, SHORT[entry["group"]])
        else:
            blank(axes[row, 0])
        axes[row, 0].set_ylabel("bird class" if kind == "class" else "background", fontsize=7)
        axes[row, 0].yaxis.set_visible(True)
        for column, (block, values) in enumerate(zip(blocks, maps), start=1):
            image = show_map(axes[row, column], values, entry, grid, limit,
                             title=f"block {block}" if row == 0 else "")
    bar = figure.colorbar(image, ax=axes, shrink=0.8, pad=0.02, ticks=[-1, 0, 1])
    bar.ax.set_yticklabels(["against", "0", "for"], fontsize=6)
    bar.set_label("evidence for the true answer\n(each block on its own scale)", fontsize=7)
    save(figure, OUT, "visual_h1_depth")
    plt.close(figure)


def plot_mixing(plt, data: dict) -> None:
    grid = data["grid"]
    attention_blocks = data["attention_blocks"]
    last = attention_blocks[-1]
    middle = next((block for block in attention_blocks if block >= 24 and block != last), attention_blocks[0])
    def drop(entry):
        sign = 1 if entry["label"] == 1 else -1
        return sign * (entry["mixing"]["image_score_whole"] - entry["mixing"]["image_score_bird_removed"])

    examples = sorted(data["examples"], key=drop, reverse=True)[:3]
    figure, axes = plt.subplots(len(examples), 5, figsize=(9.2, 1.75 * len(examples)), squeeze=False)
    for row, entry in enumerate(examples):
        mixing = entry["mixing"]
        positive = entry["label"] == 1
        whole = toward_truth(mixing["class_whole_image"], positive, grid)
        removed = toward_truth(mixing["class_bird_removed"], positive, grid)
        limit = np.nanmax(np.abs(whole)) or 1.0
        show_image(axes[row, 0], entry, SHORT[entry["group"]])
        image = show_map(axes[row, 1], whole, entry, grid, limit,
                         title="class evidence:\nwhole image" if row == 0 else "")
        show_map(axes[row, 2], removed, entry, grid, limit,
                 title="class evidence:\nbird removed from input" if row == 0 else "")
        for column, (query, block, label) in enumerate((("background", middle, "background patch"),
                                                        ("bird", last, "bird patch")), start=3):
            weights = as_grid(mixing["attention"][str(block)][query], grid)
            index = mixing["queries"][query]
            weights.flat[index] = np.nan  # a patch attends to itself most; hide it to show the rest
            attention = show_map(axes[row, column], weights, entry, grid, np.nanpercentile(weights, 97),
                                 cmap="Purples",
                                 title=f"where a {label} looks\n(block {block})" if row == 0 else "", marker=index)
    gap = 1.22  # one axis width plus the space between columns
    colourbar_below(figure, image, axes[-1, 1], "class evidence (blue: true class)", span=1.0 + gap)
    colourbar_below(figure, attention, axes[-1, 3], "attention (darker: more; top 3% clipped)", span=1.0 + gap)
    save(figure, OUT, "visual_h2_mixing")
    plt.close(figure)


def plot_votes(plt, data: dict) -> None:
    grid = data["grid"]
    examples = pick(data["examples"], MINORITY, 4)
    figure, axes = plt.subplots(2, len(examples), figsize=(1.9 * len(examples) + 0.8, 4.6), squeeze=False)
    for column, entry in enumerate(examples):
        dilution = entry["dilution"]
        sign = 1 if entry["label"] == 1 else -1
        values = toward_truth(dilution["biased_token_score"], entry["label"] == 1, grid)
        limit = np.nanmax(np.abs(values)) or 1.0
        show_image(axes[0, column], entry, SHORT[entry["group"]])
        verdict = "right" if sign * dilution["image_score"] > 0 else "wrong"
        image = show_map(axes[1, column], values, entry, grid, limit)
        axes[1, column].set_xlabel(f"bird patches {sign * dilution['bird_votes']:+.2f}\n"
                                   f"background patches {sign * dilution['background_votes']:+.2f}\n"
                                   f"total {sign * dilution['image_score']:+.2f}: {verdict}\n"
                                   f"(bird is {100 * dilution['bird_area']:.0f}% of the image)", fontsize=7)
    colourbar(figure, image, list(axes[1]), "biased probe's vote\n(blue: true class)")
    save(figure, OUT, "visual_h3_votes")
    plt.close(figure)


def plot_area(plt, data: dict) -> None:
    quartiles = data["area_grid"]["quartiles"]
    if not quartiles:
        return
    columns = max(len(quartile["examples"]) for quartile in quartiles)
    figure, axes = plt.subplots(len(quartiles), columns, figsize=(0.95 * columns + 1.6, 1.05 * len(quartiles)),
                                squeeze=False)
    for row, quartile in enumerate(quartiles):
        for column in range(columns):
            axis = axes[row, column]
            blank(axis)
            if column >= len(quartile["examples"]):
                continue
            example = quartile["examples"][column]
            axis.imshow(thumbnail(example))
            colour = PALETTE[2] if example["correct"] else PALETTE[1]
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color(colour)
                spine.set_linewidth(2.5)
        axes[row, 0].set_ylabel(f"bird {100 * quartile['low']:.0f}-{100 * quartile['high']:.0f}%\n"
                                f"error {quartile['error']:.0f}%", fontsize=7, rotation=0, ha="right", va="center")
    figure.suptitle("minority images by bird size (green frame: biased probe right, orange: wrong)", fontsize=8)
    save(figure, OUT, "visual_h3_area")
    plt.close(figure)


def plot_targets(plt, data: dict) -> None:
    from matplotlib.patches import Rectangle

    grid = data["grid"]
    examples = pick(data["examples"], tuple(data["group_names"]), 3)
    draws = len(examples[0]["signal"]["draws"])
    figure, axes = plt.subplots(len(examples), draws + 1, figsize=(1.6 * (draws + 1), 1.65 * len(examples)),
                                squeeze=False)
    for row, entry in enumerate(examples):
        show_image(axes[row, 0], entry, SHORT[entry["group"]])
        share = as_grid(entry["bird_share"], grid)
        for column, draw in enumerate(entry["signal"]["draws"], start=1):
            axis = axes[row, column]
            underlay(axis, entry, grid)
            outline(axis, entry, grid, colour=PALETTE[0])
            for block in draw["targets"]:
                cells = np.argwhere(as_grid(block, grid) > 0)
                if len(cells):
                    (top, left), (bottom, right) = cells.min(axis=0), cells.max(axis=0)
                    axis.add_patch(Rectangle((left - 0.5, top - 0.5), right - left + 1, bottom - top + 1,
                                             fill=False, edgecolor=PALETTE[1], linewidth=1.4))
            blank(axis)
            axis.set_title(f"{100 * draw['bird_share_of_targets']:.0f}% of targets on bird", fontsize=7)
    save(figure, OUT, "visual_h4_targets")
    plt.close(figure)


def plot_predictor(plt, data: dict) -> None:
    grid = data["grid"]
    examples = pick(data["examples"], MINORITY + ("landbird on land", "waterbird on water"), 4)
    figure, axes = plt.subplots(len(examples), 4, figsize=(7.6, 2.0 * len(examples) + 0.6), squeeze=False)
    surprise_limit = max(np.nanmax(as_grid(entry["predictor"]["surprise"], grid)) for entry in examples)
    for row, entry in enumerate(examples):
        predictor = entry["predictor"]
        show_image(axes[row, 0], entry, SHORT[entry["group"]])
        share = as_grid(entry["bird_share"], grid)
        photo = thumbnail(entry).copy()
        cells = np.kron(share >= 0.5, np.ones((photo.shape[0] // grid + 1, photo.shape[1] // grid + 1)))
        photo[cells[:photo.shape[0], :photo.shape[1]].astype(bool)] = 255
        axes[row, 1].imshow(photo, extent=(-0.5, grid - 0.5, grid - 0.5, -0.5))
        outline(axes[row, 1], entry, grid)
        blank(axes[row, 1])
        axes[row, 1].set_title("input: background only\n(bird patches removed)" if row == 0 else "", fontsize=7)
        imagined = as_grid(predictor["imagined_score"], grid)
        limit = np.nanmax(np.abs(imagined)) if np.isfinite(imagined).any() else 1.0
        image = show_map(axes[row, 2], imagined, entry, grid, limit or 1.0,
                         title=("bird the predictor imagines" if row == 0 else ""))
        axes[row, 2].set_xlabel(f"p(water bird): imagined {predictor['imagined_waterbird_probability']:.2f}\n"
                                f"real bird {predictor['real_waterbird_probability']:.2f}", fontsize=7)
        surprise = show_map(axes[row, 3], as_grid(predictor["surprise"], grid), entry, grid, surprise_limit,
                            cmap="Purples", title="surprise (prediction loss)" if row == 0 else "")
        axes[row, 3].set_xlabel(f"image mean {predictor['mean_surprise']:.3f}", fontsize=7)
    colourbar_below(figure, image, axes[-1, 2], "imagined bird (blue: water bird)", offset=-0.42)
    colourbar_below(figure, surprise, axes[-1, 3], "loss per patch", offset=-0.42)
    save(figure, OUT, "visual_h5_predictor")
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    data = newest(argv[0] if argv else None)
    if data is None:
        print(f"[INFO] No visuals.json under {SEEDS / ARM}; run scripts/ijepa_visual_examples.sbatch first.")
        return
    use_paper_style()
    import matplotlib.pyplot as plt

    plot_depth(plt, data)
    plot_mixing(plt, data)
    plot_votes(plt, data)
    plot_area(plt, data)
    plot_targets(plt, data)
    plot_predictor(plt, data)


if __name__ == "__main__":
    main()
