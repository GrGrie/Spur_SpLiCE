"""Round 2 of the I-JEPA spurious-background diagnostics on Waterbirds: three follow-up tests, one JSON.

Round 1 (``cospro.cli.ijepa_spurious_diagnostics``) found that the last-layer tokens of the background
encode the bird class and the bird tokens encode the background. Round 2 asks what that costs and
whether a label-free method can act on it.

1. ``isolation``: the encoder sees only the bird patches (or only the background patches); the rest is
   removed by an attention key mask, exactly as the I-JEPA context encoder sees a masked image. Probes
   on these inputs give the WGA of a bird representation free of background, and the class left in a
   background representation free of the bird. ``silhouette`` probes the bird's outline alone, the
   class information a removed region leaks through its shape. Both the EMA target encoder (the one
   every probe of the project reads) and the context encoder (trained on masked inputs) run.
2. ``error_by_area``: error per group and bird-area quartile, so a small-bird effect in the majority
   groups separates from background outvoting the bird in the minority groups.
3. ``foreground``: label-free foreground scores from I-JEPA's own tokens (``border_contrast``,
   ``pca``) and from its prediction loss (``surprise``), against the CUB bird masks, with a centre
   prior as control. Probes on the tokens of the top-scoring patches give the WGA a label-free
   object-aware readout would reach.

``examples.json`` holds a few test images with their masks, foreground scores, surprise maps and the
attention of a bird and a background query patch per block, for figures.

    python -m cospro.cli.ijepa_diagnostics_round2 --model ijepa_vith14_in1k --data_folder ~/Datasets --final_test

``--continued <continued.pt>`` runs every test on a model after continued pretraining
(``cospro.cli.ijepa_continued_pretraining``); results then go to the arm ``<that run's arm>_waterbirds``.

Labels serve only the probes and the grouping of results. The CUB masks serve only the evaluation.
"""

from __future__ import annotations

import argparse
import base64
import io
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from cospro.cli.ijepa_spurious_diagnostics import CONFLICT, GROUP_NAMES, PROBE_SPLITS, Probes, autocast, rounded
from cospro.data.base import dataset_transforms
from cospro.data.cub_masks import ensure_segmentations, load_masks
from cospro.data.registry import dataset_class
from cospro.evaluation.jepa_diagnostics import (
    area_edges, attention_rows, background_patches, binned_error, bird_patches, border_contrast, centre_prior,
    layer_tokens, mask_iou, patch_auroc, pca_foreground, surprise_map, top_fraction, weighted_pool,
)
from cospro.evaluation.protocol import resolve_evaluation_split
from cospro.methods.context_invariance import apply_continued_state
from cospro.methods.partial_finetune import logistic_logits
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory

SCHEMA = "ijepa-spurious-diagnostics-round2-v1"
SCORES = ("border_contrast", "pca", "centre")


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
    parser.add_argument("--fractions", default="0.1,0.2,0.3",
                        help="Shares of top-scoring patches pooled by the label-free foreground readouts.")
    parser.add_argument("--skip_context", action="store_true", help="Run the isolation test on the target encoder only.")
    parser.add_argument("--surprise_images", type=int, default=256, help="Evaluation images for the surprise maps.")
    parser.add_argument("--surprise_draws", type=int, default=8, help="Official mask draws per image for a surprise map.")
    parser.add_argument("--examples_per_group", type=int, default=2)
    parser.add_argument("--example_blocks", default="8,16,24,28,32", help="Blocks whose attention examples.json keeps.")
    parser.add_argument("--l2", type=float, default=1e-3, help="L2 of the logistic probes.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default="ijepa_diagnostics")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    args.fraction_list = [float(value) for value in args.fractions.split(",") if value.strip()]
    args.block_list = sorted({int(value) for value in args.example_blocks.split(",") if value.strip()})
    depth = IJEPA_SPECS[args.model].depth
    args.block_list = [block for block in args.block_list if 1 <= block <= depth] or [depth]
    return args


def regions(share: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Patches holding any bird pixel and patches holding none; an empty side falls back to every patch."""

    bird, background = share > 0, share <= 0
    bird = torch.where(bird.any(dim=1, keepdim=True), bird, torch.ones_like(bird))
    background = torch.where(background.any(dim=1, keepdim=True), background, torch.ones_like(background))
    return bird, background


@torch.no_grad()
def encode(models, subset, share: torch.Tensor, args) -> dict[str, torch.Tensor]:
    """Pooled last-layer features under every input condition, and the label-free foreground scores."""

    target_encoder, context_encoder, _ = models
    encoders = [("target", target_encoder)] + ([] if args.skip_context else [("context", context_encoder)])
    depth = len(target_encoder.blocks)
    grid = int(round(target_encoder.pos_embed.shape[1] ** 0.5))
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    out: dict[str, list[torch.Tensor]] = {}
    start, began = 0, time.time()

    def add(key: str, value: torch.Tensor) -> None:
        out.setdefault(key, []).append(value.float().cpu())

    for images, labels, metadata in loader:
        images = images.to(args.device)
        rows = slice(start, start + len(images))
        start += len(images)
        bird, background = (mask.to(args.device) for mask in regions(share[rows]))
        for name, encoder in encoders:
            with autocast(args.device):
                full = layer_tokens(encoder, images, [depth])[depth]
                bird_input = layer_tokens(encoder, images, [depth], keep=bird)[depth]
                background_input = layer_tokens(encoder, images, [depth], keep=background)[depth]
            add(f"{name}/full/all", full.mean(dim=1))
            add(f"{name}/full/bird_region", weighted_pool(full, bird.float()))
            add(f"{name}/full/background_region", weighted_pool(full, background.float()))
            add(f"{name}/bird_input", weighted_pool(bird_input, bird.float()))
            add(f"{name}/background_input", weighted_pool(background_input, background.float()))
            if name == "target":
                scores = {"border_contrast": border_contrast(full, grid), "pca": pca_foreground(full, grid),
                          "centre": centre_prior(grid, len(images)).to(args.device)}
                for method, score in scores.items():
                    add(f"score/{method}", score)
                    for fraction in args.fraction_list:
                        add(f"foreground/{method}/{fraction:g}", weighted_pool(full, top_fraction(score, fraction).float()))
        add("silhouette", bird.float())
        add("y", labels)
        add("metadata", metadata)
        if (start // len(images)) % 40 == 0:
            print(f"[INFO] {start}/{len(subset)} images, {time.time() - began:.0f} s", flush=True)
    result = {key: torch.cat(value) for key, value in out.items()}
    result["y"], result["metadata"] = result["y"].long(), result["metadata"].long()
    return result


def load_bird_shares(cub_root: Path | None, data_folder: str, dataset, subsets: list, image_size: int,
                     grid: int) -> list[torch.Tensor]:
    """Bird share per patch [images, patches] of every subset, from the CUB segmentations."""

    folder = ensure_segmentations(cub_root or Path(data_folder) / "cub_segmentations")
    names = dataset._input_array  # noqa: SLF001 - WILDS keeps file names here
    shares, missing, total = [], 0, 0
    for subset in subsets:
        share, absent = load_masks(folder, [str(names[i]) for i in subset.indices], image_size, grid)
        shares.append(share)
        missing += absent
        total += len(subset)
    print(f"[INFO] Bird masks: {missing} of {total} images lack one", flush=True)
    if missing > 0.01 * total:
        raise FileNotFoundError(f"More than 1 percent of the bird masks are missing under {folder}.")
    return shares


def probe_rows(dataset, train, train_features: dict) -> dict:
    """Rows of the probe-training splits inside ``train`` and their class and background labels."""

    position = {int(index): row for row, index in enumerate(train.indices)}
    rows: dict = {"y": {}, "a": {}}
    for split in PROBE_SPLITS:
        rows[split] = torch.tensor([position[int(index)] for index in dataset.get_subset(split).indices])
        rows["y"][split] = train_features["y"][rows[split]]
        rows["a"][split] = train_features["metadata"][rows[split], 0]
    return rows


def probe_entry(train, evaluation, key: str, rows, probes: Probes) -> dict:
    """WGA of probes fitted on both training splits, and class and background decodability."""

    entry = {}
    for split in PROBE_SPLITS:
        parameters = probes.fit(train[key][rows[split]], rows["y"][split])
        entry[split] = probes.score(parameters, evaluation[key], evaluation["y"])
    for target, name in (("y", "class_decodable"), ("a", "background_decodable")):
        parameters = probes.fit(train[key][rows["ds_train"]], rows[target]["ds_train"])
        entry[name] = probes.score(parameters, evaluation[key], evaluation[target])["group_mean_accuracy"]
    return entry


def isolation_block(train, evaluation, rows, probes: Probes, args) -> dict:
    result: dict = {"silhouette": probe_entry(train, evaluation, "silhouette", rows, probes)}
    for name in ("target",) + (() if args.skip_context else ("context",)):
        result[name] = {condition: probe_entry(train, evaluation, f"{name}/{condition}", rows, probes)
                        for condition in ("full/all", "full/bird_region", "full/background_region",
                                          "bird_input", "background_input")}
    result["meaning"] = ("full/*: tokens of the whole image, pooled over all, bird-region or background-region "
                         "patches; *_input: the encoder sees only that region. Regions: bird = any bird pixel.")
    return result


def error_by_area_block(train, evaluation, rows, probes: Probes, area: torch.Tensor, groups: torch.Tensor) -> dict:
    edges = area_edges(area)
    result: dict = {"edges": [round(float(edge), 4) for edge in edges]}
    for key in ("target/full/all", "target/bird_input"):
        result[key] = {}
        for split in PROBE_SPLITS:
            parameters = probes.fit(train[key][rows[split]], rows["y"][split])
            wrong = logistic_logits(parameters, evaluation[key]).argmax(dim=1) != evaluation["y"]
            result[key][split] = {name: binned_error(wrong[groups == group], area[groups == group], edges=edges)
                                  for group, name in enumerate(probes.names)}
    return result


def quality(score: torch.Tensor, share: torch.Tensor, groups: torch.Tensor, names, fractions) -> dict:
    """Patch AUROC of a foreground score against the bird masks, and IoU of its top patches."""

    positive, negative = bird_patches(share), background_patches(share)
    finite = torch.isfinite(score)
    per_image = patch_auroc(torch.nan_to_num(score, nan=0.0), positive & finite, negative & finite)
    filled = torch.where(finite, score, torch.full_like(score, -math.inf))
    return {
        "patch_auroc": rounded(float(per_image.nanmean()), 4),
        "patch_auroc_per_group": {name: rounded(float(per_image[groups == group].nanmean()), 4)
                                  for group, name in enumerate(names)},
        "iou": {f"{fraction:g}": rounded(float(mask_iou(top_fraction(filled, fraction), positive).nanmean()), 4)
                for fraction in fractions},
    }


@torch.no_grad()
def surprise_scores(models, subset, indices: list[int], args) -> torch.Tensor:
    target_encoder, context_encoder, predictor = models
    generator = torch.Generator().manual_seed(args.seed + 1)
    maps = []
    for start in range(0, len(indices), args.batch_size):
        images = torch.stack([subset[index][0] for index in indices[start:start + args.batch_size]]).to(args.device)
        with autocast(args.device):
            tokens = target_encoder.patch_tokens(images).float()
            maps.append(surprise_map(context_encoder, predictor, images, tokens, generator, args.surprise_draws).cpu())
    return torch.cat(maps)


def foreground_block(train, evaluation, rows, probes: Probes, share_eval, groups, models, subset, args) -> dict:
    result: dict = {"scores": {}, "readout": {}}
    for method in SCORES:
        result["scores"][method] = quality(evaluation[f"score/{method}"], share_eval, groups, probes.names,
                                           args.fraction_list)
        result["readout"][method] = {}
        for fraction in args.fraction_list:
            key = f"foreground/{method}/{fraction:g}"
            result["readout"][method][f"{fraction:g}"] = {split: probes.score(
                probes.fit(train[key][rows[split]], rows["y"][split]), evaluation[key], evaluation["y"])
                for split in PROBE_SPLITS}
    if args.surprise_images > 0:
        generator = torch.Generator().manual_seed(args.seed)
        count = min(args.surprise_images, len(subset))
        indices = torch.randperm(len(subset), generator=generator)[:count].tolist()
        print(f"[INFO] Surprise maps of {count} images", flush=True)
        maps = surprise_scores(models, subset, indices, args)
        result["scores"]["surprise"] = quality(maps, share_eval[indices], groups[indices], probes.names,
                                               args.fraction_list)
        result["scores"]["surprise"]["images"] = count
    result["meaning"] = ("patch_auroc: a bird patch (>= half bird) outscores a background patch (no bird pixel), "
                         "0.5 = chance; readout: probes on the mean token of the top-scoring patches")
    return result


def encode_thumbnail(image, size: int = 160) -> str:
    if isinstance(image, torch.Tensor):  # an already transformed image: rescale to [0, 1] for display
        image = transforms.functional.to_pil_image((image - image.min()) / (image.max() - image.min()).clamp_min(1e-6))
    buffer = io.BytesIO()
    image.convert("RGB").resize((size, size)).save(buffer, format="JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def examples_block(models, dataset, eval_split, subset, evaluation, share_eval, groups, train, rows,
                   probes: Probes, args) -> dict:
    """A few test images with everything a figure needs."""

    target_encoder = models[0]
    grid = int(round(target_encoder.pos_embed.shape[1] ** 0.5))
    generator = torch.Generator().manual_seed(args.seed + 2)
    chosen = []
    for group in range(len(probes.names)):
        members = torch.nonzero(groups == group).flatten()
        order = torch.randperm(len(members), generator=generator)[:args.examples_per_group]
        chosen += members[order].tolist()
    if not chosen:
        return {"examples": []}
    raw = dataset.get_subset(eval_split, transform=None)
    images = torch.stack([subset[index][0] for index in chosen]).to(args.device)
    share = share_eval[chosen]
    coordinates = torch.stack(torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij"), dim=-1)
    coordinates = coordinates.reshape(-1, 2).float()
    queries = []
    for row in share:
        bird_query = int(row.argmax())
        centroid = (coordinates * row[:, None]).sum(dim=0) / row.sum().clamp_min(1e-6)
        distance = ((coordinates - centroid) ** 2).sum(dim=1)
        distance[row > 0] = -1
        queries.append([bird_query, int(distance.argmax())])
    queries = torch.tensor(queries)
    with torch.no_grad(), autocast(args.device):
        attention = attention_rows(target_encoder, images, queries, args.block_list)
        tokens = target_encoder.patch_tokens(images).float()
        surprise = surprise_map(models[1], models[2], images, tokens, torch.Generator().manual_seed(args.seed + 3),
                                max(16, args.surprise_draws)).cpu()
    probabilities = {}
    for key in ("target/full/all", "target/full/bird_region", "target/bird_input"):
        parameters = probes.fit(train[key][rows["cb_train"]], rows["y"]["cb_train"])
        probabilities[key] = logistic_logits(parameters, evaluation[key][chosen]).softmax(dim=1)[:, 1]

    def grid_values(values: torch.Tensor, digits: int = 3) -> list:
        return [None if not math.isfinite(float(value)) else round(float(value), digits) for value in values]

    examples = []
    for position, index in enumerate(chosen):
        examples.append({
            "eval_index": index,
            "group": probes.names[int(groups[index])],
            "thumbnail_jpeg_base64": encode_thumbnail(raw[index][0]),
            "bird_share": grid_values(share[position], 2),
            "scores": {method: grid_values(evaluation[f"score/{method}"][index]) for method in SCORES}
                      | {"surprise": grid_values(surprise[position], 4)},
            "queries": {"bird": int(queries[position, 0]), "background": int(queries[position, 1])},
            "attention": {str(block): {"bird": grid_values(attention[position, slot, 0], 5),
                                       "background": grid_values(attention[position, slot, 1], 5)}
                          for slot, block in enumerate(args.block_list)},
            "waterbird_probability_cb_train": {key: round(float(probabilities[key][position]), 4)
                                               for key in probabilities},
        })
    return {"grid": grid, "blocks": args.block_list, "examples": examples}


def summary_lines(result: dict) -> list[str]:
    lines = []
    isolation = result["isolation"]
    for name in ("target", "context"):
        if name not in isolation:
            continue
        entry = isolation[name]
        for split in PROBE_SPLITS:
            lines.append(f"isolation/{name}/{split}: WGA full {entry['full/all'][split]['worst_group_accuracy']}, "
                         f"bird region of full {entry['full/bird_region'][split]['worst_group_accuracy']}, "
                         f"bird-only input {entry['bird_input'][split]['worst_group_accuracy']}")
        lines.append(f"isolation/{name}: class from background region {entry['full/background_region']['class_decodable']}"
                     f" -> background-only input {entry['background_input']['class_decodable']}; background from "
                     f"bird region {entry['full/bird_region']['background_decodable']} -> bird-only input "
                     f"{entry['bird_input']['background_decodable']}")
    lines.append(f"silhouette: class decodable {isolation['silhouette']['class_decodable']}")
    for method, entry in result["foreground"]["scores"].items():
        lines.append(f"foreground/{method}: patch AUROC {entry['patch_auroc']}, IoU {entry['iou']}")
    for method, entry in result["foreground"]["readout"].items():
        best = max(entry, key=lambda fraction: entry[fraction]["cb_train"]["worst_group_accuracy"] or -1)
        lines.append(f"readout/{method}: best cb_train WGA {entry[best]['cb_train']['worst_group_accuracy']} "
                     f"at top {best}, ds_train WGA {entry[best]['ds_train']['worst_group_accuracy']}")
    return lines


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
    print(f"[results] Round-2 JSON: {output_dir / 'round2.json'} and {output_dir / 'examples.json'}", flush=True)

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
        print(f"[INFO] Applying continued pretraining from {args.continued}", flush=True)
        apply_continued_state(models, args.continued)
    models = tuple(model.to(args.device).eval() for model in models)
    print(f"[INFO] Encoding {len(train)} training images under every input condition", flush=True)
    train_features = encode(models, train, share_train, args)
    print(f"[INFO] Encoding {len(evaluation)} {eval_split} images", flush=True)
    eval_features = encode(models, evaluation, share_eval, args)
    eval_features["a"] = eval_features["metadata"][:, 0]
    groups = eval_features["metadata"][:, 0] + 2 * eval_features["metadata"][:, 1]
    probes = Probes(args.l2, groups, GROUP_NAMES["waterbirds"])

    rows = probe_rows(dataset, train, train_features)

    result: dict = {
        "schema": SCHEMA,
        "dataset": "waterbirds",
        "model": args.model,
        "continued": {**continued, "path": str(args.continued)} if continued else None,
        "eval_split": eval_split,
        "eval_images": len(groups),
        "group_names": list(GROUP_NAMES["waterbirds"]),
        "conflict_groups": [GROUP_NAMES["waterbirds"][group] for group in CONFLICT],
        "probe_splits": {split: len(rows[split]) for split in PROBE_SPLITS},
    }
    print("[INFO] Isolation probes", flush=True)
    result["isolation"] = isolation_block(train_features, eval_features, rows, probes, args)
    print("[INFO] Error by bird area", flush=True)
    result["error_by_area"] = error_by_area_block(train_features, eval_features, rows, probes,
                                                  share_eval.mean(dim=1), groups)
    print("[INFO] Label-free foreground", flush=True)
    result["foreground"] = foreground_block(train_features, eval_features, rows, probes, share_eval, groups,
                                            models, evaluation, args)
    result["summary"] = summary_lines(result)
    print("[INFO] Examples", flush=True)
    examples = examples_block(models, dataset, eval_split, evaluation, eval_features, share_eval, groups,
                              train_features, rows, probes, args)
    examples.update({"schema": SCHEMA + "-examples", "model": args.model, "eval_split": eval_split})
    result["seconds"] = round(time.time() - started)
    path = atomic_write_json(output_dir / "round2.json", result)
    atomic_write_json(output_dir / "examples.json", examples)
    for line in result["summary"]:
        print(f"[results] {line}")
    print(f"[results] Round 2: {path}")
    return path


if __name__ == "__main__":
    main()
