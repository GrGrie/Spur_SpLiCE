"""Bird-type probes across input regions: train on one kind of input, test on every kind (H2 of the I-JEPA report).

Every Waterbirds image is encoded three ways by the I-JEPA target encoder, at the last block:

* ``full``: the whole image, mean of all 256 patch tokens;
* ``bird``: only the bird patches (at least half bird pixels) enter the encoder, mean of their tokens;
* ``background``: only the other patches (under half bird pixels) enter the encoder, mean of their tokens.

Patches are removed through the attention mask, as the I-JEPA context encoder sees a masked image, so no
pixels are painted over. An image without a patch of at least half bird pixels keeps its most-bird patch as
the bird region.

A logistic probe for the bird type (land or water bird) is fitted on each input kind of two training sets,
``train`` (all 4,795 training images, 95 % background correlation, 3:1 land birds) and ``ds_train`` (56
images per group), and scored on all three input kinds of the evaluation split: 2 x 3 x 3 = 18 results per
encoder. ``--continued`` applies a continued-pretraining checkpoint (unsupervised, I-JEPA loss) in place of the
official weights.

``zero_shot`` applies untrained linear layers (PyTorch's default initialization, ``--random_heads`` draws) to
the three input kinds: the accuracy of a classifier that learned nothing, the floor of every probe above.

    python -m cospro.cli.ijepa_region_probes --data_folder ~/Datasets --final_test
    python -m cospro.cli.ijepa_region_probes --data_folder ~/Datasets --final_test --continued <continued.pt>

Labels serve only the probes and the scoring; the CUB masks only define the regions.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cospro.cli.ijepa_diagnostics_round2 import load_bird_shares, probe_rows
from cospro.cli.ijepa_spurious_diagnostics import GROUP_NAMES, Probes, autocast, rounded
from cospro.data.base import dataset_transforms
from cospro.data.registry import dataset_class
from cospro.evaluation.jepa_diagnostics import BIRD_SHARE, layer_tokens, weighted_pool
from cospro.evaluation.protocol import resolve_evaluation_split
from cospro.methods.context_invariance import apply_continued_state
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory

SCHEMA = "ijepa-region-probes-v1"
INPUTS = ("full", "bird", "background")
TRAIN_SETS = {"unbalanced": "train", "balanced": "ds_train"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="ijepa_vith14_in1k", choices=IJEPA_MODEL_NAMES)
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty downloads it to scratch.")
    parser.add_argument("--continued", type=Path, default=None,
                        help="continued.pt of cospro.cli.ijepa_continued_pretraining, applied on the official model.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--cub_root", type=Path, default=None,
                        help="Folder holding CUB 'segmentations/'; default <data_folder>/cub_segmentations.")
    parser.add_argument("--final_test", action="store_true", help="Evaluate on test instead of val.")
    parser.add_argument("--random_heads", type=int, default=100, help="Untrained linear layers of the zero-shot floor.")
    parser.add_argument("--l2", type=float, default=1e-3, help="L2 of the logistic probes.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default="ijepa_region_probes")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def regions(share: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bird and background patch masks [images, patches] that split every image, and which images fell back.

    Bird: at least ``BIRD_SHARE`` bird pixels; an image without such a patch keeps its most-bird patch.
    Background: every other patch.
    """

    bird = share >= BIRD_SHARE
    fallback = ~bird.any(dim=1)
    top = torch.zeros_like(bird)
    top[torch.arange(len(share)), share.argmax(dim=1)] = True
    bird = torch.where(fallback[:, None], top, bird)
    return bird, ~bird, fallback


@torch.no_grad()
def encode(encoder, subset, share: torch.Tensor, args) -> dict[str, torch.Tensor]:
    """Last-block features of every image for the three input kinds, with labels and metadata."""

    depth = len(encoder.blocks)
    bird_all, background_all, _ = regions(share)
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    out: dict[str, list[torch.Tensor]] = {}
    start, began = 0, time.time()
    for step, (images, labels, metadata) in enumerate(loader):
        images = images.to(args.device)
        rows = slice(start, start + len(images))
        start += len(images)
        bird, background = bird_all[rows].to(args.device), background_all[rows].to(args.device)
        with autocast(args.device):
            full = layer_tokens(encoder, images, [depth])[depth]
            bird_input = layer_tokens(encoder, images, [depth], keep=bird)[depth]
            background_input = layer_tokens(encoder, images, [depth], keep=background)[depth]
        out.setdefault("full", []).append(full.mean(dim=1).cpu())
        out.setdefault("bird", []).append(weighted_pool(bird_input, bird.float()).cpu())
        out.setdefault("background", []).append(weighted_pool(background_input, background.float()).cpu())
        out.setdefault("y", []).append(labels)
        out.setdefault("metadata", []).append(metadata)
        if step % 20 == 0:
            print(f"[INFO] {start}/{len(subset)} images, {time.time() - began:.0f} s", flush=True)
    result = {key: torch.cat(value) for key, value in out.items()}
    result["y"], result["metadata"] = result["y"].long(), result["metadata"].long()
    return result


def summary(values: list[float]) -> dict:
    tensor = torch.tensor(values, dtype=torch.float64)
    return {"mean": rounded(float(tensor.mean())), "std": rounded(float(tensor.std())) if len(values) > 1 else 0.0,
            "min": rounded(float(tensor.min())), "max": rounded(float(tensor.max()))}


def zero_shot(evaluation: dict, fitter: Probes, args) -> dict:
    """Untrained linear layers on each input kind; the same layer of a draw scores all three kinds."""

    dim = evaluation["full"].shape[1]
    scores: dict[str, dict[str, list[float]]] = {kind: {} for kind in INPUTS}
    for draw in range(args.random_heads):
        torch.manual_seed(args.seed * 1000 + draw)
        head = torch.nn.Linear(dim, 2)
        for kind in INPUTS:
            with torch.no_grad():
                predictions = head(evaluation[kind].float()).argmax(dim=1)
            result = fitter.score_predictions(predictions, evaluation["y"])
            for metric in ("accuracy", "worst_group_accuracy", "group_mean_accuracy"):
                scores[kind].setdefault(metric, []).append(result[metric])
    return {kind: {metric: summary(values) for metric, values in entry.items()} for kind, entry in scores.items()}


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    started = time.time()
    eval_split = resolve_evaluation_split(None, args.final_test)
    continued = {}
    if args.continued is not None:
        continued = torch.load(args.continued, map_location="cpu", weights_only=True)
        continued.pop("state")
        if continued.get("model") != args.model:
            raise ValueError(f"{args.continued} continues {continued.get('model')!r}, not {args.model!r}.")
    arm = continued.get("arm", args.model)
    output_dir = run_directory(args.seed, args.study, f"{arm}_waterbirds", args.attempt_id)
    print(f"[results] Region probes JSON: {output_dir / 'region_probes.json'}", flush=True)

    adapter_class = dataset_class("waterbirds")
    dataset = adapter_class(str(args.data_folder))
    eval_transform = dataset_transforms(adapter_class.image_size, adapter_class.mean, adapter_class.std)[2]
    train = dataset.get_subset("train", transform=eval_transform)
    evaluation = dataset.get_subset(eval_split, transform=eval_transform)
    spec = IJEPA_SPECS[args.model]
    grid = spec.image_size // spec.patch_size
    share_train, share_eval = load_bird_shares(args.cub_root, args.data_folder, dataset, [train, evaluation],
                                               spec.image_size, grid)

    models = build_ijepa_world_model(args.model, args.ckpt)
    if args.continued is not None:
        apply_continued_state(models, args.continued)
    encoder = models[0].to(args.device).eval()
    del models

    print(f"[INFO] Encoding {len(train)} training images, three input kinds", flush=True)
    train_features = encode(encoder, train, share_train, args)
    print(f"[INFO] Encoding {len(evaluation)} {eval_split} images, three input kinds", flush=True)
    eval_features = encode(encoder, evaluation, share_eval, args)
    groups = eval_features["metadata"][:, 0] + 2 * eval_features["metadata"][:, 1]
    fitter = Probes(args.l2, groups, GROUP_NAMES["waterbirds"])
    rows = probe_rows(dataset, train, train_features)
    rows["train"] = torch.arange(len(train))
    rows["y"]["train"] = train_features["y"]

    probes: dict = {}
    for set_name, split in TRAIN_SETS.items():
        probes[set_name] = {}
        for train_kind in INPUTS:
            print(f"[INFO] Probe on {set_name} ({split}), {train_kind} inputs", flush=True)
            parameters = fitter.fit(train_features[train_kind][rows[split]], rows["y"][split])
            probes[set_name][train_kind] = {
                test_kind: fitter.score(parameters, eval_features[test_kind], eval_features["y"])
                for test_kind in INPUTS
            }

    def region_stats(share: torch.Tensor) -> dict:
        bird, _, fallback = regions(share)
        count = bird.sum(dim=1).float()
        return {"bird_patches_mean": rounded(float(count.mean())), "bird_patches_median": float(count.median()),
                "images_with_fallback_bird_patch": int(fallback.sum()), "images": len(share)}

    result = {
        "schema": SCHEMA,
        "model": args.model,
        "encoder": "continued" if continued else "frozen",
        "continued": {**continued, "path": str(args.continued)} if continued else None,
        "eval_split": eval_split,
        "block": len(encoder.blocks),
        "bird_share_threshold": BIRD_SHARE,
        "train_sets": {name: {"split": split, "images": len(rows[split])} for name, split in TRAIN_SETS.items()},
        "regions": {"train": region_stats(share_train), eval_split: region_stats(share_eval)},
        "group_names": list(GROUP_NAMES["waterbirds"]),
        "meaning": ("probes[train set][training input][test input]: bird-type probe fitted on one input kind of "
                    "the training set and scored on one input kind of the evaluation split. Inputs: full image; "
                    "bird patches only; background patches only, the rest removed through the attention mask. "
                    "zero_shot: untrained linear layers, mean and spread over draws."),
        "probes": probes,
        "zero_shot": zero_shot(eval_features, fitter, args),
        "random_heads": args.random_heads,
    }
    result["seconds"] = round(time.time() - started)
    path = atomic_write_json(output_dir / "region_probes.json", result)
    lines = [f"{set_name:10s} train={train_kind:10s} test={test_kind:10s} WGA {entry['worst_group_accuracy']:5.1f} "
             f"acc {entry['accuracy']:5.1f}"
             for set_name, kinds in probes.items() for train_kind, tests in kinds.items()
             for test_kind, entry in tests.items()]
    print("\n".join(lines))
    print(f"[results] Region probes: {path}")
    return path


if __name__ == "__main__":
    main()
