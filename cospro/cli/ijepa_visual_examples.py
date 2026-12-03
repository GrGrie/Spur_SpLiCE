"""Picture examples for the I-JEPA spurious-background report: one set of maps per hypothesis, one JSON.

The numbers of rounds 1 and 2 (``cospro.cli.ijepa_spurious_diagnostics``, ``cospro.cli.ijepa_diagnostics_round2``)
say what happens on average. This job keeps, for a few Waterbirds test images, the per-patch maps that show it
on single images. ``tools/paper/plot_ijepa_visuals.py`` turns them into figures.

A linear probe on the mean of the 256 patch tokens has a useful property: its decision score for the image is
the mean of the scores it gives each token. Applied to each token, the probe therefore draws a map of where the
evidence for its decision sits, and the map averages exactly to the image's decision.

* ``depth`` (H1): per block, the token map of a balanced class probe and of a balanced background probe.
* ``mixing`` (H2): the class map of the last block on the whole image and with the bird removed (attention key
  mask), and the attention of one bird and one background query patch per block.
* ``dilution`` (H3): the biased probe's token map, split into the votes of bird and background patches; and a
  grid of minority-group images by quarter of bird area, each marked right or wrong.
* ``signal`` (H4): draws of I-JEPA's own target blocks over the bird mask.
* ``predictor`` (H5): the bird the predictor imagines from the background alone, read per patch by a class
  probe; and the per-patch prediction loss (surprise) of majority and minority images.

    python -m cospro.cli.ijepa_visual_examples --model ijepa_vith14_in1k --data_folder ~/Datasets --final_test

Labels serve only the probes and the choice of examples; the CUB masks only the evaluation.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cospro.cli.ijepa_diagnostics_round2 import encode_thumbnail, load_bird_shares, probe_rows
from cospro.cli.ijepa_spurious_diagnostics import CONFLICT, GROUP_NAMES, Probes, autocast, rounded
from cospro.data.base import dataset_transforms
from cospro.data.registry import dataset_class
from cospro.evaluation.jepa_diagnostics import (
    area_edges, attention_rows, background_patches, bird_patches, block_masks, layer_tokens, surprise_map,
    weighted_pool,
)
from cospro.evaluation.protocol import resolve_evaluation_split
from cospro.methods.context_invariance import apply_continued_state
from cospro.methods.partial_finetune import logistic_logits
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory

SCHEMA = "ijepa-visual-examples-v1"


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
    parser.add_argument("--blocks", default="8,16,24,32", help="Blocks (1-based) of the depth maps (H1).")
    parser.add_argument("--attention_blocks", default="16,24,28,32", help="Blocks of the attention maps (H2).")
    parser.add_argument("--examples_per_group", type=int, default=2)
    parser.add_argument("--grid_per_quartile", type=int, default=8, help="Minority images per area quarter (H3).")
    parser.add_argument("--mask_draws", type=int, default=3, help="Official mask draws drawn per example (H4).")
    parser.add_argument("--surprise_draws", type=int, default=16, help="Mask draws per surprise map (H5).")
    parser.add_argument("--min_bird_patches", type=int, default=4,
                        help="Examples need this many bird patches (at least half bird).")
    parser.add_argument("--l2", type=float, default=1e-3, help="L2 of the logistic probes.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default="ijepa_diagnostics")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    depth = IJEPA_SPECS[args.model].depth

    def blocks(text: str) -> list[int]:
        chosen = sorted({int(value) for value in text.split(",") if value.strip()})
        chosen = [block for block in chosen if 1 <= block <= depth]
        return sorted(set(chosen) | {depth})

    args.block_list = blocks(args.blocks)
    args.attention_list = blocks(args.attention_blocks)
    return args


@torch.no_grad()
def encode(encoder, subset, share: torch.Tensor, blocks: list[int], args) -> dict[str, torch.Tensor]:
    """Mean-pooled tokens per block, the bird pool of the layer-normed last tokens, labels and metadata."""

    depth = len(encoder.blocks)
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    out: dict[str, list[torch.Tensor]] = {}
    start, began = 0, time.time()
    for images, labels, metadata in loader:
        images = images.to(args.device)
        rows = slice(start, start + len(images))
        start += len(images)
        with autocast(args.device):
            tokens = layer_tokens(encoder, images, blocks)
        for block in blocks:
            out.setdefault(f"mean/{block}", []).append(tokens[block].mean(dim=1).cpu())
        normed = F.layer_norm(tokens[depth], tokens[depth].shape[-1:])
        bird = bird_patches(share[rows]).to(args.device).float()
        out.setdefault("bird_pool", []).append(weighted_pool(normed, bird).cpu())
        out.setdefault("y", []).append(labels)
        out.setdefault("metadata", []).append(metadata)
        if (start // len(images)) % 40 == 0:
            print(f"[INFO] {start}/{len(subset)} images, {time.time() - began:.0f} s", flush=True)
    result = {key: torch.cat(value) for key, value in out.items()}
    result["y"], result["metadata"] = result["y"].long(), result["metadata"].long()
    return result


def margin(parameters: dict, features: torch.Tensor) -> torch.Tensor:
    """Decision score of a two-class probe, positive for class 1 (water bird, or water background)."""

    logits = logistic_logits(parameters, features)
    return (logits[..., 1] - logits[..., 0]).float()


def values(tensor: torch.Tensor, digits: int = 3) -> list:
    return [None if not math.isfinite(float(value)) else round(float(value), digits) for value in tensor.flatten()]


def choose_examples(groups: torch.Tensor, share: torch.Tensor, args) -> list[int]:
    """``examples_per_group`` evaluation images per group with a visible bird and visible background."""

    usable = (bird_patches(share).sum(dim=1) >= args.min_bird_patches) & (background_patches(share).sum(dim=1) >= 2)
    if not usable.any():
        raise ValueError(f"No evaluation image has {args.min_bird_patches} bird patches and 2 background patches.")
    generator = torch.Generator().manual_seed(args.seed + 5)
    chosen = []
    for group in range(int(groups.max()) + 1):
        members = torch.nonzero((groups == group) & usable).flatten()
        chosen += members[torch.randperm(len(members), generator=generator)[:args.examples_per_group]].tolist()
    return chosen


def query_patches(share: torch.Tensor, grid: int) -> torch.Tensor:
    """Per image a bird query (most bird) and a background query (farthest from the bird), [images, 2]."""

    coordinates = torch.stack(torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij"), dim=-1)
    coordinates = coordinates.reshape(-1, 2).float()
    queries = []
    for row in share:
        centroid = (coordinates * row[:, None]).sum(dim=0) / row.sum().clamp_min(1e-6)
        distance = ((coordinates - centroid) ** 2).sum(dim=1)
        distance[row > 0] = -1
        queries.append([int(row.argmax()), int(distance.argmax())])
    return torch.tensor(queries)


@torch.no_grad()
def example_maps(models, images: torch.Tensor, share: torch.Tensor, probes: dict, args) -> list[dict]:
    """Every per-patch map of the chosen examples."""

    target_encoder, context_encoder, predictor = models
    depth = len(target_encoder.blocks)
    grid = int(round(target_encoder.pos_embed.shape[1] ** 0.5))
    images, share = images.to(args.device), share.to(args.device)
    bird, background = bird_patches(share), background_patches(share)
    with autocast(args.device):
        tokens = layer_tokens(target_encoder, images, args.block_list)
        removed = layer_tokens(target_encoder, images, [depth], keep=background)[depth]
        queries = query_patches(share.cpu(), grid)
        attention = attention_rows(target_encoder, images, queries, args.attention_list)
        target_tokens = target_encoder.patch_tokens(images).float()
        context_tokens = context_encoder.patch_tokens(images, background)
        imagined = predictor(context_tokens, background, bird).float()
        surprise = surprise_map(context_encoder, predictor, images, target_tokens,
                                torch.Generator().manual_seed(args.seed + 6), args.surprise_draws)
    tokens = {block: value.cpu() for block, value in tokens.items()}
    removed, imagined, surprise = removed.cpu(), imagined.cpu(), surprise.cpu()
    share, bird, background = share.cpu(), bird.cpu(), background.cpu()
    normed = F.layer_norm(target_tokens.cpu(), target_tokens.shape[-1:])
    generator = torch.Generator().manual_seed(args.seed + 7)
    examples = []
    for row in range(len(images)):
        depth_maps = {str(block): {"class": values(margin(probes["class"][block], tokens[block][row])),
                                   "background": values(margin(probes["background"][block], tokens[block][row]))}
                      for block in args.block_list}
        removed_map = torch.where(background[row], margin(probes["class"][depth], removed[row]),
                                  torch.full((grid * grid,), math.nan))
        biased = margin(probes["biased"], tokens[depth][row])
        weight = share[row]
        imagined_map = torch.where(bird[row], margin(probes["imagined"], imagined[row]),
                                   torch.full((grid * grid,), math.nan))
        draws = []
        for _ in range(args.mask_draws):
            blocks, context = block_masks(grid, generator)
            targets = blocks.any(dim=0)
            draws.append({"targets": [values(block.float(), 0) for block in blocks], "context": values(context.float(), 0),
                          "bird_share_of_targets": rounded(float((weight * targets).sum() / targets.sum().clamp_min(1)), 3)})
        examples.append({
            "bird_share": values(weight, 2),
            "depth": depth_maps,
            "mixing": {
                "class_whole_image": depth_maps[str(depth)]["class"],
                "class_bird_removed": values(removed_map),
                "image_score_whole": rounded(float(margin(probes["class"][depth], tokens[depth][row].mean(dim=0))), 3),
                "image_score_bird_removed": rounded(float(removed_map[background[row]].mean()), 3)
                if background[row].any() else None,
                "queries": {"bird": int(queries[row, 0]), "background": int(queries[row, 1])},
                "attention": {str(block): {"bird": values(attention[row, slot, 0], 5),
                                           "background": values(attention[row, slot, 1], 5)}
                              for slot, block in enumerate(args.attention_list)},
            },
            "dilution": {
                "biased_token_score": values(biased),
                "image_score": rounded(float(biased.mean()), 3),
                "bird_votes": rounded(float((weight * biased).sum() / biased.numel()), 3),
                "background_votes": rounded(float(((1 - weight) * biased).sum() / biased.numel()), 3),
                "bird_area": rounded(float(weight.mean()), 3),
            },
            "signal": {"draws": draws},
            "predictor": {
                "imagined_score": values(imagined_map),
                "imagined_waterbird_probability": rounded(float(torch.sigmoid(
                    margin(probes["imagined"], weighted_pool(imagined[row:row + 1], bird[row:row + 1].float()))[0])), 3)
                if bird[row].any() else None,
                "real_waterbird_probability": rounded(float(torch.sigmoid(
                    margin(probes["imagined"], weighted_pool(normed[row:row + 1], bird[row:row + 1].float()))[0])), 3)
                if bird[row].any() else None,
                "surprise": values(surprise[row], 4),
                "mean_surprise": rounded(float(surprise[row].nanmean()), 4),
            },
        })
    return examples


def area_grid(raw, evaluation: dict, share: torch.Tensor, groups: torch.Tensor, probes: dict, args) -> dict:
    """Minority images by quarter of bird area, each with the biased probe's verdict."""

    depth = max(args.block_list)
    minority = torch.nonzero((groups == CONFLICT[0]) | (groups == CONFLICT[1])).flatten()
    if len(minority) == 0:
        return {"quartiles": []}
    area = share.mean(dim=1)
    score = margin(probes["biased"], evaluation[f"mean/{depth}"])
    correct = (score > 0).long() == evaluation["y"]
    edges = area_edges(area[minority])
    generator = torch.Generator().manual_seed(args.seed + 8)
    quartiles = []
    for index in range(len(edges) - 1):
        low, high = float(edges[index]), float(edges[index + 1])
        last = index == len(edges) - 2
        inside = minority[(area[minority] >= low) & ((area[minority] <= high) if last else (area[minority] < high))]
        shown = inside[torch.randperm(len(inside), generator=generator)[:args.grid_per_quartile]].tolist()
        quartiles.append({
            "low": round(low, 4), "high": round(high, 4), "images": len(inside),
            "error": rounded(100 * float((~correct[inside]).float().mean())) if len(inside) else None,
            "examples": [{"group": GROUP_NAMES["waterbirds"][int(groups[i])], "bird_area": round(float(area[i]), 3),
                          "correct": bool(correct[i]), "waterbird_probability": round(float(torch.sigmoid(score[i])), 3),
                          "thumbnail_jpeg_base64": encode_thumbnail(raw[i][0], size=112)} for i in shown],
        })
    return {"quartiles": quartiles}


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
    print(f"[results] Visual examples JSON: {output_dir / 'visuals.json'}", flush=True)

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
    models = tuple(model.to(args.device).eval() for model in models)
    target_encoder = models[0]
    depth = len(target_encoder.blocks)

    print(f"[INFO] Encoding {len(train)} training images at blocks {args.block_list}", flush=True)
    train_features = encode(target_encoder, train, share_train, args.block_list, args)
    print(f"[INFO] Encoding {len(evaluation)} {eval_split} images", flush=True)
    eval_features = encode(target_encoder, evaluation, share_eval, [depth], args)
    groups = eval_features["metadata"][:, 0] + 2 * eval_features["metadata"][:, 1]
    fitter = Probes(args.l2, groups, GROUP_NAMES["waterbirds"])
    rows = probe_rows(dataset, train, train_features)
    balanced = rows["ds_train"]
    print("[INFO] Fitting probes", flush=True)
    probes = {
        "class": {block: fitter.fit(train_features[f"mean/{block}"][balanced], rows["y"]["ds_train"])
                  for block in args.block_list},
        "background": {block: fitter.fit(train_features[f"mean/{block}"][balanced], rows["a"]["ds_train"])
                       for block in args.block_list},
        "biased": fitter.fit(train_features[f"mean/{depth}"][rows["cb_train"]], rows["y"]["cb_train"]),
        "imagined": fitter.fit(train_features["bird_pool"][balanced], rows["y"]["ds_train"]),
    }

    chosen = choose_examples(groups, share_eval, args)
    raw = dataset.get_subset(eval_split, transform=None)
    print(f"[INFO] Maps of {len(chosen)} examples", flush=True)
    examples = []
    for start in range(0, len(chosen), args.batch_size):
        batch = chosen[start:start + args.batch_size]
        images = torch.stack([evaluation[index][0] for index in batch])
        examples += example_maps(models, images, share_eval[batch], probes, args)
    for index, entry in zip(chosen, examples):
        entry.update({"eval_index": index, "group": GROUP_NAMES["waterbirds"][int(groups[index])],
                      "label": int(eval_features["y"][index]), "background": int(eval_features["metadata"][index, 0]),
                      "thumbnail_jpeg_base64": encode_thumbnail(raw[index][0])})
    print("[INFO] Area grid of minority images", flush=True)
    result = {
        "schema": SCHEMA,
        "model": args.model,
        "continued": {**continued, "path": str(args.continued)} if continued else None,
        "eval_split": eval_split,
        "grid": grid,
        "blocks": args.block_list,
        "attention_blocks": args.attention_list,
        "group_names": list(GROUP_NAMES["waterbirds"]),
        "meaning": ("Scores are probe decision scores (logit of class 1 minus class 0): positive means water bird "
                    "(class probes) or water background (background probe). A token's score is the probe applied "
                    "to that token; the image score is their mean. 'imagined' maps read the predictor's tokens at "
                    "bird patches predicted from background patches alone."),
        "examples": examples,
        "area_grid": area_grid(raw, eval_features, share_eval, groups, probes, args),
    }
    result["seconds"] = round(time.time() - started)
    path = atomic_write_json(output_dir / "visuals.json", result)
    print(f"[results] Visual examples: {path}")
    return path


if __name__ == "__main__":
    main()
