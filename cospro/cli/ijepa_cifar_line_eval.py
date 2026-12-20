"""Worst-group accuracy and feature space of matched I-JEPA arms trained on CIFAR-10 with and without the line.

    python -m cospro.cli.ijepa_cifar_line_eval --run <clean run.json> --run <spurious run.json> \\
        [--run <random run.json>] --data_folder ~/Datasets

Takes any set of arms of ``cospro.cli.ijepa_cifar_line_train`` (overlays clean, spurious and random) that
share one recipe and one data, crop and mask sequence, verified as in ``cospro.cli.ijepa_cifar_line_compare``,
plus the official frozen encoder as a reference.

Heads (frozen encoders; mean of the last-layer patch tokens at 224 px):

``biased``    logistic head (L2 ``--l2``, standardized) fitted on every image of the Spur-CIFAR10 ``train``
              split, rendered with its dataset line: the class colour on 95 % of images. This is the
              realistic setting and the head the WGA question is about.
``balanced``  the same head fitted on an equal number of training images from every (class, line colour)
              group, drawn with ``--balanced_seed``: what the features hold when the head has no reason to
              read the colour.

Both are scored on ``--eval_split`` rendered with its dataset line (colour independent of the class): accuracy,
worst-group accuracy over the 100 (class, colour) groups, accuracy on aligned (colour = class colour) and
misaligned images, and the accuracy of every group. The heads see no group information when fitted; the group
IDs only draw the balanced subset and score fixed predictions.

Feature space: the clean and lined panel of ``ijepa_cifar_line_compare`` (same IDs, colours and probe halves)
with its neighbour rates, line-colour probe and clean-to-lined shift for every encoder. The panel features go
to scratch in the compare schema, so ``cospro.cli.ijepa_cifar_line_figures`` draws them.

Outputs: ``outputs/reports/<study>/seed_<NN>/<attempt>/`` with results.json, summary.md and predictions.csv;
panel features at ``<scratch>/features/Spur_SpLiCE/<study>/seed_<NN>/eval/<attempt>/features.pt``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cospro.cli import ijepa_cifar_line_compare as compare_cli
from cospro.cli.ijepa_structural_gate import parameter_fingerprint
from cospro.data.base import IMAGENET_MEAN, IMAGENET_STD, dataset_transforms
from cospro.data.spur_cifar10 import CIFAR10_CLASSES, SpurCIFAR10Config, SpurCIFAR10Dataset
from cospro.evaluation.feature_space_compare import compare_encoder
from cospro.evaluation.logistic_probe import fit_logistic_probe
from cospro.methods.cifar_line_pair import STUDY, digest_array, digest_json, select_eval_ids
from cospro.methods.partial_finetune import logistic_logits
from cospro.models.ijepa import build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, report, scratch_binary_directory, sha256_file

SCHEMA = "ijepa-cifar-line-eval-v1"
REFERENCE = compare_cli.REFERENCE
NAMES = {"clean": "clean_trained", "spurious": "spurious_trained", "random": "random_trained"}
LABELS = {"clean_trained": "Trained on CIFAR-10 (no line)",
          "spurious_trained": "Trained on Spur-CIFAR10 (line colour = class colour on 95 %)",
          "random_trained": "Trained on CIFAR-10 with lines in random colours",
          REFERENCE: "Official I-JEPA (frozen)"}
NUM_CLASSES = len(CIFAR10_CLASSES)
PanelMismatch = compare_cli.PairMismatch


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, action="append", required=True,
                        help="run.json of one arm; repeat for every arm (one per overlay).")
    parser.add_argument("--reference", action=argparse.BooleanOptionalAction, default=True,
                        help="Also evaluate the official frozen target encoder.")
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty uses the scratch copy.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--eval_split", default="test", choices=("val", "test"),
                        help="Scored split; nothing is tuned on it (fixed L2, fixed recipe).")
    parser.add_argument("--train_per_class", type=int, default=0, help="Training images per class; 0 takes all.")
    parser.add_argument("--eval_per_class", type=int, default=0, help="Held-out images per class; 0 takes all.")
    parser.add_argument("--balanced_seed", type=int, default=0, help="Draw of the group-balanced training subset.")
    parser.add_argument("--neighbours", type=int, default=10)
    parser.add_argument("--l2", type=float, default=1e-3, help="L2 of every head and probe, fixed.")
    parser.add_argument("--pairs", type=int, default=50_000, help="Random image pairs for the typical distance.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="Seed of the trained arms (output folder).")
    parser.add_argument("--study", default=STUDY)
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--save_features", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda",
                        help="cuda (default) refuses to start without a GPU; pass cpu explicitly for checks.")
    args = parser.parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("--device cuda but no GPU is visible; this run never falls back to CPU.")
    return args


# --------------------------------------------------------------------------- arms


def load_arms(paths: list[Path]) -> dict[str, dict]:
    """Every run with its checkpoint verified, keyed by overlay; one run per overlay."""

    arms: dict[str, dict] = {}
    for path in paths:
        if not path.is_file():
            raise PanelMismatch(f"run.json not found: {path}")
        overlay = (json.loads(path.read_text(encoding="utf-8")).get("overlay") or {}).get("overlay")
        if overlay not in NAMES:
            raise PanelMismatch(f"{path}: overlay {overlay!r} is not one of {sorted(NAMES)}")
        if overlay in arms:
            raise PanelMismatch(f"two runs with overlay {overlay!r}: {arms[overlay]['path']} and {path}")
        arms[overlay] = compare_cli.load_arm(path, overlay)
    return arms


def verify_arms(arms: dict[str, dict]) -> list[dict]:
    """The checks that make the arms matched; raises on the first failure."""

    overlays = list(arms)
    first = arms[overlays[0]]["record"]
    checks = []
    for overlay in overlays[1:]:
        other = arms[overlay]["record"]
        label = f"{overlays[0]} vs {overlay}"
        checks += [
            (f"same recipe ({label})", other["recipe"] == first["recipe"]
             and other["recipe_sha256"] == first["recipe_sha256"]),
            (f"same data order ({label})", other["sequence_sha256"]["order"] == first["sequence_sha256"]["order"]),
            (f"same crops and flips ({label})", other["sequence_sha256"]["views"] == first["sequence_sha256"]["views"]),
            (f"same I-JEPA masks ({label})", other["sequence_sha256"]["masks"] == first["sequence_sha256"]["masks"]),
            (f"same final step ({label})", other["steps"] == first["steps"]),
        ]
    for overlay, arm in arms.items():
        differs = arm["record"]["signal_check"]["input_differs_from_clean"]
        if overlay == "clean":
            checks.append(("clean arm saw no line in its inputs", differs == 0))
        else:
            checks.append((f"{overlay} arm inputs contained the line", differs > 0))
    hashes = [arm["checkpoint_sha256"] for arm in arms.values()]
    checks.append(("different checkpoints", len(set(hashes)) == len(hashes)))
    for name, passed in checks:
        if not passed:
            raise PanelMismatch(f"arms are not matched: {name} fails")
    return [{"check": name, "passed": True} for name, _ in checks]


# --------------------------------------------------------------------------- encoding


class LinedImages(Dataset):
    """Images of the given IDs with their dataset line (``metadata`` colour), as the eval transform makes them."""

    def __init__(self, dataset, ids: np.ndarray, colors: np.ndarray, transform) -> None:
        self.dataset, self.ids, self.colors, self.transform = dataset, ids, colors, transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, row: int) -> torch.Tensor:
        return self.transform(self.dataset.render(int(self.ids[row]), int(self.colors[row])))


@torch.no_grad()
def encode(dataset, ids: np.ndarray, colors: np.ndarray, encoders: dict, args) -> tuple[dict, str]:
    """Mean-pooled features of every encoder for the same batches, and the SHA-256 of the inputs."""

    _, _, transform = dataset_transforms(next(iter(encoders.values())).spec.image_size, IMAGENET_MEAN, IMAGENET_STD)
    loader = DataLoader(LinedImages(dataset, ids, colors, transform), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    hasher = hashlib.sha256()
    chunks: dict[str, list[torch.Tensor]] = {name: [] for name in encoders}
    started = time.time()
    for step, batch in enumerate(loader, start=1):
        hasher.update(batch.contiguous().numpy().tobytes())
        batch = batch.to(args.device, non_blocking=True)
        for name, encoder in encoders.items():
            chunks[name].append(encoder(batch).float().cpu())
        if step % 100 == 0:
            print(f"[INFO] {step * args.batch_size}/{len(ids)} images, {time.time() - started:.0f} s", flush=True)
    return {name: torch.cat(parts) for name, parts in chunks.items()}, hasher.hexdigest()


def split_rows(dataset, split: str, per_class: int, seed: int) -> dict:
    ids = np.asarray(dataset.get_subset(split).indices, dtype=np.int64)
    ids = select_eval_ids(ids, dataset.y_array[torch.as_tensor(ids)].numpy(), per_class, seed)
    meta = dataset.metadata_array[torch.as_tensor(ids)].numpy().astype(np.int64)
    return {"ids": ids, "colors": meta[:, 0], "labels": meta[:, 1]}


# --------------------------------------------------------------------------- heads


def balanced_rows(labels: np.ndarray, colors: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    """The same number of rows from every (class, colour) group present, drawn with ``seed``."""

    cells = colors * NUM_CLASSES + labels
    present, counts = np.unique(cells, return_counts=True)
    per_group = int(counts.min())
    rng = np.random.RandomState(seed)
    rows = np.sort(np.concatenate([rng.choice(np.flatnonzero(cells == cell), per_group, replace=False)
                                   for cell in present]))
    return rows, {"groups": int(len(present)), "missing_groups": NUM_CLASSES * NUM_CLASSES - int(len(present)),
                  "per_group": per_group, "images": int(len(rows))}


def group_name(label: int, color: int) -> str:
    return f"{CIFAR10_CLASSES[label]} with the {CIFAR10_CLASSES[color]} pattern"


def score(predictions: np.ndarray, labels: np.ndarray, colors: np.ndarray) -> dict:
    """Accuracy, worst-group accuracy over (class, colour) groups, aligned and misaligned accuracy."""

    correct = (predictions == labels).astype(np.float64)
    table = np.full((NUM_CLASSES, NUM_CLASSES), np.nan)
    counts = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for label in range(NUM_CLASSES):
        for color in range(NUM_CLASSES):
            members = (labels == label) & (colors == color)
            counts[label, color] = int(members.sum())
            if members.any():
                table[label, color] = 100 * correct[members].mean()
    worst = np.unravel_index(np.nanargmin(table), table.shape)
    aligned = colors == labels
    return {
        "accuracy": round(100 * float(correct.mean()), 2),
        "worst_group_accuracy": round(float(table[worst]), 2),
        "worst_group": group_name(int(worst[0]), int(worst[1])),
        "worst_group_n": int(counts[worst]),
        "group_mean_accuracy": round(float(np.nanmean(table)), 2),
        "aligned_accuracy": round(100 * float(correct[aligned].mean()), 2) if aligned.any() else None,
        "misaligned_accuracy": round(100 * float(correct[~aligned].mean()), 2) if (~aligned).any() else None,
        "per_class_accuracy": [round(100 * float(correct[labels == label].mean()), 2) for label in range(NUM_CLASSES)],
        "group_accuracy": [[None if np.isnan(value) else round(float(value), 2) for value in row] for row in table],
        "group_counts": counts.tolist(),
    }


def fit_and_score(train_x: torch.Tensor, train_y: np.ndarray, eval_x: torch.Tensor, eval: dict,
                  l2: float) -> tuple[dict, np.ndarray]:
    parameters: dict = {}
    y = torch.as_tensor(train_y)
    _, fit = fit_logistic_probe(train_x, y, train_x[:2], y[:2], num_classes=NUM_CLASSES, l2=l2,
                                parameters=parameters, verbose=False)
    predictions = logistic_logits(parameters, eval_x).argmax(dim=1).numpy()
    return {"fit": fit, "fit_images": int(len(train_y)), **score(predictions, eval["labels"], eval["colors"])}, predictions


# --------------------------------------------------------------------------- report


def fmt(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def summary_markdown(results: dict) -> str:
    heads, metrics = results["heads"], results["metrics"]
    lines = [
        "# I-JEPA arms on Spur-CIFAR10: worst-group accuracy and feature space",
        "",
        f"Seed {results['seed']}, attempt `{results['attempt_id']}`, written {results['written_at']}. "
        f"Scored on {results['eval']['images']} {results['eval']['split']} images (line colour independent of "
        f"the class); heads fitted on {results['train']['images']} training images.",
        "",
        "## Heads",
        "",
        "Biased head: fitted on the training split as it is (line colour = class colour on 95 %). Balanced head: "
        f"{results['balanced_subset']['per_group']} training images from each of "
        f"{results['balanced_subset']['groups']} (class, colour) groups.",
        "",
        "| encoder | biased WGA | biased: aligned | biased: misaligned | biased accuracy | worst group (biased) "
        "| balanced WGA | balanced accuracy |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for name, head in heads.items():
        b, d = head["biased"], head["balanced"]
        lines.append(f"| {LABELS[name]} | {b['worst_group_accuracy']} | {b['aligned_accuracy']} | "
                     f"{b['misaligned_accuracy']} | {b['accuracy']} | {b['worst_group']} | "
                     f"{d['worst_group_accuracy']} | {d['accuracy']} |")
    lines += [
        "",
        "Aligned minus misaligned accuracy of the biased head is how much it relies on the line colour.",
        "",
        "## Feature space (lined test panel, colours independent of the class)",
        "",
        "| encoder | same-class neighbours | same-colour neighbours | line-colour probe | class probe "
        "| clean-to-lined cosine |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, metric in metrics.items():
        lined = metric["neighbours"]["lined"]
        probes = metric["probes"]
        lines.append(f"| {LABELS[name]} | {fmt(lined['class']['mean'])} | {fmt(lined['line_color']['mean'])} | "
                     f"{fmt(probes['line_color_from_lined'].get('accuracy'))} | "
                     f"{fmt(probes['class_from_lined'].get('accuracy'))} | {fmt(metric['shift']['cosine'])} |")
    lines += [
        "",
        "Same-class (same-colour) neighbours: share of an image's 10 nearest neighbours with the same class "
        "(line colour). Probes: logistic, fitted on one half of the panel and scored on the other.",
        "",
        "## How to read it",
        "",
        "- Clean versus spurious arm: the effect of training on images whose line colour follows the class.",
        "- Random versus spurious arm (when present): both saw a line on every image; only the spurious arm saw "
        "the colour follow the class. A difference here comes from the correlation, a difference clean versus "
        "random from seeing lines at all.",
        "- One seed: differences between arms carry no seed-to-seed spread yet.",
        "",
        "## Verification",
        "",
        *[f"- {check['check']}" for check in results["verification"]],
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    started = time.time()
    out_dir = report(args.study, f"seed_{args.seed:02d}", args.attempt_id)
    if (out_dir / "results.json").exists():
        raise FileExistsError(f"{out_dir / 'results.json'} exists; choose another --attempt_id.")
    print(f"[results] Report directory: {out_dir}", flush=True)

    arms = load_arms(args.run)
    verification = verify_arms(arms)
    first = next(iter(arms.values()))["record"]
    recipe = first["recipe"]
    model = recipe["model"]
    dataset = SpurCIFAR10Dataset.from_config(SpurCIFAR10Config(root_dir=str(args.data_folder), **recipe["dataset_config"]))
    train_ids = np.asarray(dataset.get_subset("train").indices, dtype=np.int64)
    if digest_array(train_ids) != recipe["train_ids_sha256"]:
        raise PanelMismatch("the training split IDs built here differ from the ones the runs trained on")
    verification.append({"check": "training split IDs rebuilt identically", "passed": True})

    world = build_ijepa_world_model(model, args.ckpt)
    fingerprint = digest_json([parameter_fingerprint(module) for module in world])
    if fingerprint != recipe["init_fingerprint"]:
        raise PanelMismatch("the official checkpoint loaded here is not the initialization the runs started from")
    verification.append({"check": "official initialization fingerprint matches every run", "passed": True})
    official = world[0].eval()
    del world
    encoders, encoder_info = {}, {}
    for overlay, arm in arms.items():
        encoder, changed = compare_cli.target_with_state(official, arm["state"])
        if changed == 0:
            raise PanelMismatch(f"the {overlay} checkpoint leaves the target encoder unchanged")
        encoders[NAMES[overlay]] = encoder
        encoder_info[NAMES[overlay]] = {"overlay": overlay, "run_json": str(arm["path"]),
                                        "checkpoint": str(arm["checkpoint_path"]),
                                        "checkpoint_sha256": arm["checkpoint_sha256"], "changed_target_tensors": changed}
    if args.reference:
        encoders[REFERENCE] = official
        encoder_info[REFERENCE] = {"overlay": None, "checkpoint": "official", "checkpoint_sha256": None,
                                   "init_fingerprint": fingerprint}
    for name in encoders:
        encoders[name] = encoders[name].to(args.device).eval()

    train = split_rows(dataset, "train", args.train_per_class, args.balanced_seed)
    evaluation = split_rows(dataset, args.eval_split, args.eval_per_class, args.balanced_seed)
    print(f"[INFO] Encoding {len(train['ids'])} training images with {list(encoders)}", flush=True)
    train_x, train_sha = encode(dataset, train["ids"], train["colors"], encoders, args)
    print(f"[INFO] Encoding {len(evaluation['ids'])} {args.eval_split} images", flush=True)
    eval_x, eval_sha = encode(dataset, evaluation["ids"], evaluation["colors"], encoders, args)
    print("[INFO] Encoding the clean and lined panel", flush=True)
    panel = compare_cli.build_panel(dataset, args)
    extracted = compare_cli.extract(dataset, panel, encoders, args)
    del encoders

    balanced, balanced_info = balanced_rows(train["labels"], train["colors"], args.balanced_seed)
    heads, predictions = {}, {}
    for name in encoder_info:
        biased, biased_pred = fit_and_score(train_x[name], train["labels"], eval_x[name], evaluation, args.l2)
        rows = torch.as_tensor(balanced)
        level, level_pred = fit_and_score(train_x[name][rows], train["labels"][balanced], eval_x[name],
                                          evaluation, args.l2)
        heads[name] = {"biased": biased, "balanced": level}
        predictions[name] = {"biased": biased_pred, "balanced": level_pred}
        print(f"[results] {name}: biased WGA {biased['worst_group_accuracy']} (aligned {biased['aligned_accuracy']}, "
              f"misaligned {biased['misaligned_accuracy']}), balanced WGA {level['worst_group_accuracy']}", flush=True)

    labels, colors, fit = (torch.as_tensor(panel[key]) for key in ("labels", "colors", "fit"))
    metrics = {}
    for name in encoder_info:
        panels = extracted["features"][name]
        metrics[name], _ = compare_encoder(panels["clean"], panels["lined"], labels, colors, fit, args.neighbours,
                                           args.l2, args.pairs, args.seed, args.device)

    identity = {"study": args.study, "seed": args.seed, "arm": "eval", "attempt_id": args.attempt_id}
    features_path = None
    if args.save_features:
        features_path = scratch_binary_directory("features", identity) / "features.pt"
        if features_path.exists():
            raise FileExistsError(f"{features_path} exists; choose another --attempt_id.")
        features_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"schema": compare_cli.FEATURE_SCHEMA, "ids": torch.as_tensor(panel["ids"]), "labels": labels,
                    "colors": colors, "fit": fit, "features": extracted["features"],
                    "input_sha256": extracted["input_sha256"], "encoders": encoder_info,
                    "readout": compare_cli.READOUT, "preprocessing": compare_cli.PREPROCESSING,
                    "eval_split": args.eval_split}, features_path)
        print(f"[results] Saved panel features {features_path}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        columns = [f"{name}_{head}" for name in predictions for head in ("biased", "balanced")]
        writer.writerow(["row", "dataset_id", "label", "line_color", *columns])
        for row, (identifier, label, color) in enumerate(zip(evaluation["ids"], evaluation["labels"],
                                                             evaluation["colors"])):
            writer.writerow([row, int(identifier), int(label), int(color),
                             *[int(predictions[name][head][row]) for name in predictions
                               for head in ("biased", "balanced")]])

    results = {
        "schema": SCHEMA,
        "status": "complete",
        "seed": args.seed,
        "attempt_id": args.attempt_id,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": compare_cli.git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "config": {key: [str(v) for v in value] if isinstance(value, list) else
                   str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "recipe_sha256": first["recipe_sha256"],
        "runs": {overlay: {"run_json": str(arm["path"]), "run_json_sha256": arm["run_sha256"],
                           "arm": arm["record"]["arm"], "steps": arm["record"]["steps"],
                           "checkpoint_sha256": arm["checkpoint_sha256"],
                           "color_equals_class": arm["record"]["overlay"].get("color_equals_class", 0.0),
                           "slurm_job_id": arm["record"].get("slurm_job_id")} for overlay, arm in arms.items()},
        "verification": verification,
        "protocol": {"encoders": {name: LABELS[name] for name in encoder_info}, "readout": compare_cli.READOUT,
                     "preprocessing": compare_cli.PREPROCESSING,
                     "heads": f"logistic L2 {args.l2}, standardized with training statistics; biased: every "
                              "training image; balanced: equal draws per (class, colour) group",
                     "groups": "(class, line colour), 100 groups; aligned: line colour = class colour"},
        "train": {"images": int(len(train["ids"])), "input_sha256": train_sha,
                  "color_equals_class": round(float((train["colors"] == train["labels"]).mean()), 4)},
        "eval": {"split": args.eval_split, "images": int(len(evaluation["ids"])), "input_sha256": eval_sha,
                 "color_equals_class": round(float((evaluation["colors"] == evaluation["labels"]).mean()), 4)},
        "balanced_subset": balanced_info,
        "heads": heads,
        "metrics": metrics,
        "panel": {"eval_split": args.eval_split, "images": int(len(panel["ids"])), "sha256": panel["sha256"],
                  "input_sha256": extracted["input_sha256"]},
        "features": {"path": str(features_path) if features_path else None,
                     "sha256": sha256_file(features_path) if features_path else None, "encoders": encoder_info},
        "files": ["predictions.csv", "results.json", "summary.md"],
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "summary.md").write_text(summary_markdown(results), encoding="utf-8")
    path = atomic_write_json(out_dir / "results.json", results)
    print(f"[results] Wrote {path}", flush=True)
    return path


if __name__ == "__main__":
    main()
