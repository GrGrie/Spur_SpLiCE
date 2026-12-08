"""LaTeX rows of the region-probe results (cospro.cli.ijepa_region_probes) for paper/ijepa_diagnostics/region_probes.tex.

    python -m tools.paper.region_probe_tables

Reads the newest ``region_probes.json`` of the frozen and of the continued-pretraining encoder and writes
``figures/region_rows_<encoder>.tex`` and ``figures/region_zero_shot.tex``. Cells listed in ``HIGHLIGHT`` get a
light-green background.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "outputs" / "seeds" / "ijepa_region_probes" / "seed_00"
OUT = ROOT / "paper" / "ijepa_diagnostics" / "figures"
ARMS = {"frozen": "ijepa_vith14_in1k_waterbirds", "continued": "ijepa_vith14_in1k_r1_w0_waterbirds"}
INPUTS = ("full", "bird", "background")
SETS = (("unbalanced", "Unbalanced"), ("balanced", "Balanced"))
METRICS = (("worst_group_accuracy", "wga"), ("accuracy", "acc"), ("group_mean_accuracy", "gm"))
# (encoder, training set, training input, test input, metric)
HIGHLIGHT = {
    ("frozen", "unbalanced", "full", "full", "wga"),
    ("frozen", "unbalanced", "bird", "bird", "wga"),
    ("frozen", "unbalanced", "full", "background", "wga"),
    ("frozen", "balanced", "bird", "background", "wga"),
    ("frozen", "balanced", "full", "full", "wga"),
    ("frozen", "balanced", "bird", "bird", "wga"),
    ("continued", "unbalanced", "bird", "bird", "wga"),
    ("continued", "balanced", "full", "full", "wga"),
    ("continued", "balanced", "full", "background", "acc"),
}


def newest(arm: str) -> dict:
    files = sorted((RESULTS / arm).glob("*/region_probes.json"), key=lambda path: path.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No region_probes.json under {RESULTS / arm}")
    return json.loads(files[-1].read_text())


def cell(value: float, marked: bool) -> str:
    text = f"{value:.1f}"
    return rf"\cellcolor{{hl}}{text}" if marked else text


def probe_rows(encoder: str, data: dict) -> str:
    lines = []
    for set_key, set_name in SETS:
        for index, train_kind in enumerate(INPUTS):
            head = rf"\multirow{{3}}{{*}}{{{set_name}}}" if index == 0 else ""
            cells = [cell(data["probes"][set_key][train_kind][test_kind][metric],
                          (encoder, set_key, train_kind, test_kind, short) in HIGHLIGHT)
                     for test_kind in INPUTS for metric, short in METRICS]
            lines.append(f"{head} & {train_kind} & " + " & ".join(cells) + r" \\")
        if set_key == "unbalanced":
            lines.append(r"\midrule")
    return "\n".join(lines) + "\n"


def zero_shot_rows(results: dict) -> str:
    lines = []
    for encoder, data in results.items():
        for kind in INPUTS:
            entry = data["zero_shot"][kind]
            lines.append(f"{encoder} & {kind} & "
                         f"{entry['accuracy']['mean']:.1f} $\\pm$ {entry['accuracy']['std']:.1f} & "
                         f"{entry['worst_group_accuracy']['mean']:.1f} $\\pm$ {entry['worst_group_accuracy']['std']:.1f} & "
                         f"{entry['group_mean_accuracy']['mean']:.1f} & {entry['accuracy']['max']:.1f} \\\\")
    return "\n".join(lines) + "\n"


def main() -> None:
    results = {encoder: newest(arm) for encoder, arm in ARMS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    for encoder, data in results.items():
        (OUT / f"region_rows_{encoder}.tex").write_text(probe_rows(encoder, data), encoding="utf-8")
    (OUT / "region_zero_shot.tex").write_text(zero_shot_rows(results), encoding="utf-8")
    print(f"[INFO] Wrote region-probe rows to {OUT}")


if __name__ == "__main__":
    main()
