"""How much of each I-JEPA encoder's Waterbirds features comes from the bird and how much from the background.

    python -m cospro.cli.ijepa_waterbirds_sensitivity --run_json <run.json> [--run_json ...] \\
        --data_folder ~/Datasets

Every encoder (the official frozen target encoder and the target encoder of each continued-pretraining run)
reads every image of the evaluation split three times: whole, with the bird patches removed and with the
background patches removed. Patches are removed through the attention mask (``IJEPAEncoder.patch_tokens``
with ``keep``), as in round 2 of the diagnostics: the kept tokens equal those of an encoder that never
received the removed patches, and no pixel is painted over. Bird patches hold at least one bird pixel of the
CUB segmentation after the resize; the masks serve this measurement only.

Per image and encoder, four shifts, each the distance between two feature vectors divided by the median
distance between the whole-image vectors of two different images (so 1 = as different as two unrelated
images), and the matching cosine similarity:

``image vector, bird removed``        mean of all tokens of the whole image vs mean of the background-only input.
``image vector, background removed``  mean of all tokens of the whole image vs mean of the bird-only input.
``bird tokens, background removed``   bird-patch tokens of the whole image vs the same tokens without background.
``background tokens, bird removed``   background-patch tokens of the whole image vs the same tokens without bird.

The first two describe what a mean-pool head sees, area included. The last two compare the same patches in
both inputs, so area cancels: they measure how much attention mixes the other region into a token.
No labels or group IDs are used except to split the results by group.

Outputs: ``outputs/reports/<study>/seed_<NN>/<attempt>/`` with results.json, summary.md and per_image.csv
(one row per image and encoder); ``cospro.cli.ijepa_waterbirds_sensitivity_figures`` draws them on the PC.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cospro.cli.ijepa_cifar_line_compare import git_commit, target_with_state
from cospro.cli.ijepa_diagnostics_round2 import load_bird_shares, regions
from cospro.cli.ijepa_spurious_diagnostics import CONFLICT, GROUP_NAMES, autocast
from cospro.data.base import dataset_transforms
from cospro.data.registry import dataset_class
from cospro.evaluation.jepa_diagnostics import weighted_pool
from cospro.evaluation.protocol import resolve_evaluation_split
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, report, sha256_file

SCHEMA = "ijepa-waterbirds-sensitivity-v1"
STUDY = "ijepa_waterbirds_sensitivity"
OFFICIAL = "official"
MEASURES = {
    "vector_bird_removed": "image vector, bird removed",
    "vector_background_removed": "image vector, background removed",
    "bird_tokens_background_removed": "bird tokens, background removed",
    "background_tokens_bird_removed": "background tokens, bird removed",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_json", type=Path, action="append", default=[],
                        help="run.json of a continued-pretraining run on Waterbirds; repeat for every run.")
    parser.add_argument("--skip_missing", action="store_true",
                        help="Record and skip runs whose checkpoint is gone instead of failing.")
    parser.add_argument("--official", action=argparse.BooleanOptionalAction, default=True,
                        help="Also measure the official frozen target encoder.")
    parser.add_argument("--model", default="ijepa_vith14_in1k", choices=IJEPA_MODEL_NAMES)
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty uses the scratch copy.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--cub_root", type=Path, default=None, help="Folder holding CUB segmentations/.")
    parser.add_argument("--final_test", action="store_true", help="Measure the test split instead of validation.")
    parser.add_argument("--max_images", type=int, default=0, help="First N evaluation images; 0 takes all.")
    parser.add_argument("--pairs", type=int, default=20_000, help="Random image pairs for the typical distance.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default=STUDY)
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--device", default="cuda",
                        help="cuda (default) refuses to start without a GPU; pass cpu explicitly for checks.")
    args = parser.parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("--device cuda but no GPU is visible; this run never falls back to CPU.")
    return args


def run_label(path: Path, record: dict) -> str:
    """``<study>/<arm>``: arms of different studies may share a name."""

    parts = path.resolve().parts
    study = parts[parts.index("seeds") + 1] if "seeds" in parts else "run"
    return f"{study}/{record['arm']}"


def encoders_to_measure(args) -> tuple[dict[str, dict], list[dict]]:
    """Label -> checkpoint description of every encoder to measure, and the runs skipped."""

    chosen: dict[str, dict] = {}
    if args.official:
        chosen[OFFICIAL] = {"run_json": None, "checkpoint": None, "checkpoint_sha256": None}
    skipped = []
    for path in args.run_json:
        record = json.loads(path.read_text(encoding="utf-8"))
        model = (record.get("config") or {}).get("model")
        if model != args.model:
            raise ValueError(f"{path} continues {model!r}, not {args.model!r}")
        checkpoint = Path(record.get("checkpoint") or "")
        label = run_label(path, record)
        if not checkpoint.is_file():
            if not args.skip_missing:
                raise FileNotFoundError(f"{path}: checkpoint {checkpoint} is missing")
            skipped.append({"run_json": str(path), "checkpoint": str(checkpoint), "reason": "checkpoint missing"})
            continue
        if label in chosen:
            raise ValueError(f"two runs share the label {label}")
        chosen[label] = {"run_json": str(path), "checkpoint": str(checkpoint), "checkpoint_sha256": None}
    return chosen, skipped


@torch.no_grad()
def measure(encoder, subset, share: torch.Tensor, args) -> dict[str, torch.Tensor]:
    """The five pooled vectors of every image: whole image (all, bird region, background region), bird-only
    input (bird region) and background-only input (background region)."""

    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    out: dict[str, list[torch.Tensor]] = {}
    start, began = 0, time.time()
    for images, _labels, _metadata in loader:
        images = images.to(args.device)
        rows = slice(start, start + len(images))
        start += len(images)
        bird, background = (mask.to(args.device) for mask in regions(share[rows]))
        with autocast(args.device):
            whole = encoder.patch_tokens(images).float()
            bird_input = encoder.patch_tokens(images, keep=bird).float()
            background_input = encoder.patch_tokens(images, keep=background).float()
        for key, value in (("whole", whole.mean(dim=1)),
                           ("whole_bird", weighted_pool(whole, bird.float())),
                           ("whole_background", weighted_pool(whole, background.float())),
                           ("bird_only", weighted_pool(bird_input, bird.float())),
                           ("background_only", weighted_pool(background_input, background.float()))):
            out.setdefault(key, []).append(value.float().cpu())
        if (start // len(images)) % 20 == 0:
            print(f"[INFO] {start}/{len(subset)} images, {time.time() - began:.0f} s", flush=True)
    return {key: torch.cat(value) for key, value in out.items()}


def typical_distance(vectors: torch.Tensor, pairs: int, seed: int) -> float:
    generator = torch.Generator().manual_seed(seed)
    a = torch.randint(0, len(vectors), (pairs,), generator=generator)
    b = torch.randint(0, len(vectors), (pairs,), generator=generator)
    keep = a != b
    return float((vectors[a[keep]].double() - vectors[b[keep]].double()).norm(dim=1).median())


def shifts(pooled: dict[str, torch.Tensor], pairs: int, seed: int) -> tuple[dict, dict, float]:
    """Per image: relative distance and cosine of every measure."""

    scale = typical_distance(pooled["whole"], pairs, seed)
    pairs_of = {"vector_bird_removed": ("whole", "background_only"),
                "vector_background_removed": ("whole", "bird_only"),
                "bird_tokens_background_removed": ("whole_bird", "bird_only"),
                "background_tokens_bird_removed": ("whole_background", "background_only")}
    distance, cosine = {}, {}
    for measure_name, (a, b) in pairs_of.items():
        x, y = pooled[a].double(), pooled[b].double()
        distance[measure_name] = ((x - y).norm(dim=1) / scale).numpy()
        cosine[measure_name] = torch.nn.functional.cosine_similarity(x, y, dim=1).numpy()
    return distance, cosine, scale


def describe(values: np.ndarray) -> dict:
    quartiles = np.percentile(values, [25, 50, 75])
    return {"mean": round(float(values.mean()), 4), "q25": round(float(quartiles[0]), 4),
            "median": round(float(quartiles[1]), 4), "q75": round(float(quartiles[2]), 4), "n": int(len(values))}


def summary_markdown(results: dict) -> str:
    lines = [
        "# How much of each I-JEPA encoder's Waterbirds features comes from the bird and the background",
        "",
        f"Attempt `{results['attempt_id']}`, written {results['written_at']}, {results['images']} "
        f"{results['eval_split']} images. Shift = distance between the two feature vectors divided by the median "
        "distance between two different images (1 = as different as two unrelated images). Median per encoder.",
        "",
        "| encoder | " + " | ".join(MEASURES.values()) + " | bird/background ratio (vector) |",
        "|---|" + "---:|" * (len(MEASURES) + 1),
    ]
    for label, entry in results["encoders"].items():
        medians = [entry["distance"][name]["all"]["median"] for name in MEASURES]
        ratio = entry["distance"]["vector_bird_removed"]["all"]["median"] / max(
            entry["distance"]["vector_background_removed"]["all"]["median"], 1e-12)
        lines.append(f"| {label} | " + " | ".join(f"{value:.3f}" for value in medians) + f" | {ratio:.3f} |")
    lines += [
        "",
        "## How to read it",
        "",
        "- Image vector rows: what a mean-pool head sees. Removing the background moves the vector far, removing "
        "the bird moves it little, because the background covers most patches and the bird tokens already carry "
        "background. The ratio (bird removed / background removed) is the bird's share of the image vector.",
        "- Token rows compare the same patches with and without the other region, so area cancels. A large "
        "'bird tokens, background removed' shift means bird tokens carry background information through "
        "attention (flaw A); 'background tokens, bird removed' is the reverse.",
        "- A fix that makes tokens local lowers both token rows; one that weights the bird raises the bird's share.",
        "",
        f"Skipped runs: {len(results['skipped'])}." + (" " + "; ".join(s["run_json"] for s in results["skipped"])
                                                        if results["skipped"] else ""),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    started = time.time()
    out_dir = report(args.study, f"seed_{args.seed:02d}", args.attempt_id)
    if (out_dir / "results.json").exists():
        raise FileExistsError(f"{out_dir / 'results.json'} exists; choose another --attempt_id.")
    print(f"[results] Report directory: {out_dir}", flush=True)
    chosen, skipped = encoders_to_measure(args)
    if not chosen:
        raise ValueError("nothing to measure: no official encoder and no run with a checkpoint")

    adapter_class = dataset_class("waterbirds")
    dataset = adapter_class(str(args.data_folder))
    spec = IJEPA_SPECS[args.model]
    transform = dataset_transforms(spec.image_size, adapter_class.mean, adapter_class.std)[2]
    eval_split = resolve_evaluation_split(None, args.final_test)
    subset = dataset.get_subset(eval_split, transform=transform)
    if args.max_images:
        subset.indices = subset.indices[: args.max_images]
    grid = spec.image_size // spec.patch_size
    (share,) = load_bird_shares(args.cub_root, args.data_folder, dataset, [subset], spec.image_size, grid)
    metadata = dataset.metadata_array[torch.as_tensor(subset.indices)].long()
    groups = (metadata[:, 0] + 2 * metadata[:, 1]).numpy()
    bird_area = share.mean(dim=1).numpy()

    official = build_ijepa_world_model(args.model, args.ckpt)[0].eval()
    per_image, encoders = {}, {}
    for label, entry in chosen.items():
        if entry["checkpoint"] is None:
            encoder = official
        else:
            saved = torch.load(entry["checkpoint"], map_location="cpu", weights_only=True)
            encoder, changed = target_with_state(official, saved["state"])
            entry["changed_target_tensors"] = changed
            entry["checkpoint_sha256"] = sha256_file(Path(entry["checkpoint"]))
            del saved
        print(f"[INFO] Measuring {label} on {len(subset)} {eval_split} images", flush=True)
        encoder = encoder.to(args.device).eval()
        pooled = measure(encoder, subset, share, args)
        if encoder is not official:
            del encoder
        official = official.cpu()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        distance, cosine, scale = shifts(pooled, args.pairs, args.seed)
        per_image[label] = (distance, cosine)
        encoders[label] = {
            **entry, "typical_distance": round(scale, 6),
            "distance": {name: {"all": describe(values),
                                "conflict_groups": describe(values[np.isin(groups, CONFLICT)]),
                                **{GROUP_NAMES["waterbirds"][g]: describe(values[groups == g]) for g in range(4)}}
                         for name, values in distance.items()},
            "cosine": {name: describe(values) for name, values in cosine.items()},
        }
        print(f"[results] {label}: " + ", ".join(
            f"{MEASURES[name]} {encoders[label]['distance'][name]['all']['median']:.3f}" for name in MEASURES),
            flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["encoder", "row", "dataset_index", "group", "bird_area",
                         *[f"{name}_distance" for name in MEASURES], *[f"{name}_cosine" for name in MEASURES]])
        for label, (distance, cosine) in per_image.items():
            for row, index in enumerate(subset.indices):
                writer.writerow([label, row, int(index), GROUP_NAMES["waterbirds"][groups[row]],
                                 round(float(bird_area[row]), 4),
                                 *[round(float(distance[name][row]), 5) for name in MEASURES],
                                 *[round(float(cosine[name][row]), 5) for name in MEASURES]])
    results = {
        "schema": SCHEMA,
        "status": "complete",
        "seed": args.seed,
        "attempt_id": args.attempt_id,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "config": {key: [str(v) for v in value] if isinstance(value, list) else
                   str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "eval_split": eval_split,
        "images": int(len(subset)),
        "group_counts": {GROUP_NAMES["waterbirds"][g]: int((groups == g).sum()) for g in range(4)},
        "bird_area": describe(bird_area),
        "measures": MEASURES,
        "protocol": "patches removed through the attention mask; bird patches hold any bird pixel (CUB "
                    "segmentation); distance divided by the median distance between whole-image vectors of "
                    "random image pairs",
        "encoders": encoders,
        "skipped": skipped,
        "files": ["per_image.csv", "results.json", "summary.md"],
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "summary.md").write_text(summary_markdown(results), encoding="utf-8")
    path = atomic_write_json(out_dir / "results.json", results)
    print(f"[results] Wrote {path}", flush=True)
    return path


if __name__ == "__main__":
    main()
