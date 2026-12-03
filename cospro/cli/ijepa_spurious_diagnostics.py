"""Where does a frozen I-JEPA pick up the spurious background? Five measurements, one JSON.

Each block of the output tests one hypothesis about why I-JEPA's worst-group accuracy stays below what
its features allow. Waterbirds gets all five, with the exact bird masks of CUB-200-2011; datasets
without masks (MetaShift) get the depth and signal blocks without the bird/background split.

1. ``depth``: linear probes after several blocks. A middle block beating the last one means the last
   blocks add background.
2. ``dilution``: probes on bird-only, background-only and all patches, the share of the probe margin
   that bird and background patches carry per group, and the error of conflict images by bird area.
   Mean pooling over patches lets a large background outvote a small bird.
3. ``mixing``: how much bird tokens attend to the background per block, and how well the background
   label is read from bird tokens alone and the class from background tokens alone (probes fitted on
   the group-balanced ``ds_train``).
4. ``predictor_prior``: I-JEPA's own predictor fills in the bird from the background alone, and the
   background from the bird alone. A class probe reads the imagined bird; when it follows the
   background, the world model stores the spurious pairing. The prediction loss per image (surprise)
   is scored as a label-free detector of conflict images.
5. ``signal``: with the official mask sampler, the share of target patches that land on the bird and
   the share of the loss they carry.

    python -m cospro.cli.ijepa_spurious_diagnostics --model ijepa_vith14_in1k --data_folder ~/Datasets --final_test

Labels: no measurement reads labels except the probes (class labels) and the grouping of results
(group labels), as for every WGA of the project. Output:
``outputs/seeds/<study>/seed_<NN>/<model>_<dataset>/<attempt>/diagnostics.json``.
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

from cospro.data.base import dataset_transforms
from cospro.data.cub_masks import ensure_segmentations, load_masks
from cospro.data.registry import dataset_class
from cospro.evaluation.jepa_diagnostics import (
    attention_mixing, auroc, background_patches, binned_error, bird_patches, block_masks, layer_tokens,
    region_evidence, smooth_l1, weighted_pool,
)
from cospro.evaluation.logistic_probe import fit_logistic_probe
from cospro.evaluation.patch_concept_readout import margin_direction
from cospro.evaluation.protocol import resolve_evaluation_split
from cospro.evaluation.token_drop_attribution import group_accuracy
from cospro.methods.partial_finetune import logistic_logits
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory

DATASETS = ("waterbirds", "metashift")
GROUP_NAMES = {
    "waterbirds": ("landbird on land", "landbird on water", "waterbird on land", "waterbird on water"),
    "metashift": ("cat indoor", "cat outdoor", "dog indoor", "dog outdoor"),
}
#: Groups where class and spurious attribute disagree (group = attribute + 2 * class).
CONFLICT = (1, 2)
PROBE_SPLITS = ("cb_train", "ds_train")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="waterbirds", choices=DATASETS)
    parser.add_argument("--model", default="ijepa_vith14_in1k", choices=IJEPA_MODEL_NAMES)
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty downloads it to scratch.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--cub_root", type=Path, default=None,
                        help="Folder holding CUB 'segmentations/'; default <data_folder>/cub_segmentations, "
                             "downloaded once when missing.")
    parser.add_argument("--final_test", action="store_true", help="Evaluate on test instead of val.")
    parser.add_argument("--layers", default="8,16,20,24,28,32", help="Blocks (1-based) probed for the depth block.")
    parser.add_argument("--mask_draws", type=int, default=2, help="Official mask draws per image for the signal block.")
    parser.add_argument("--attention_images", type=int, default=512, help="Evaluation images for attention mixing.")
    parser.add_argument("--skip_predictor", action="store_true")
    parser.add_argument("--l2", type=float, default=1e-3, help="L2 of the logistic probes.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default="ijepa_diagnostics")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    args.layer_list = sorted({int(value) for value in args.layers.split(",") if value.strip()})
    depth = IJEPA_SPECS[args.model].depth
    if not args.layer_list or args.layer_list[0] < 1 or args.layer_list[-1] > depth:
        parser.error(f"--layers must lie in [1, {depth}].")
    if depth not in args.layer_list:
        args.layer_list.append(depth)
    return args


def autocast(device: str):
    return torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda"))


def rounded(value: float, digits: int = 2) -> float | None:
    return None if value is None or not math.isfinite(value) else round(float(value), digits)


class Probes:
    """Logistic probes fitted on training rows and scored per group on the evaluation split."""

    def __init__(self, l2: float, groups: torch.Tensor, names: tuple[str, ...]) -> None:
        self.l2, self.groups, self.names = l2, groups, names

    def fit(self, features: torch.Tensor, targets: torch.Tensor) -> dict:
        parameters: dict = {}
        fit_logistic_probe(features, targets, features[:2], targets[:2], num_classes=2, l2=self.l2,
                           parameters=parameters)
        return parameters

    def score(self, parameters: dict, features: torch.Tensor, targets: torch.Tensor) -> dict:
        return self.score_predictions(logistic_logits(parameters, features).argmax(dim=1), targets)

    def score_predictions(self, predictions: torch.Tensor, targets: torch.Tensor) -> dict:
        per_group = group_accuracy(predictions, targets, self.groups)
        return {"accuracy": rounded(100 * float((predictions == targets).float().mean())),
                "worst_group_accuracy": rounded(float(per_group.nan_to_num(nan=math.inf).min())),
                "group_mean_accuracy": rounded(float(per_group.nanmean())),
                "group_accuracy": dict(zip(self.names, [rounded(float(value)) for value in per_group]))}


@torch.no_grad()
def pooled_features(encoder, subset, share: torch.Tensor | None, args) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Per layer the mean, bird and background pools of every image, plus labels and metadata."""

    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    pools: dict[str, list[torch.Tensor]] = {}
    labels, metadata, start = [], [], 0
    began = time.time()
    for images, batch_labels, batch_metadata in loader:
        images = images.to(args.device)
        rows = slice(start, start + len(images))
        start += len(images)
        with autocast(args.device):
            tokens = layer_tokens(encoder, images, args.layer_list)
        weights = None if share is None else share[rows].to(args.device)
        for layer, values in tokens.items():
            pools.setdefault(f"{layer}/all", []).append(values.mean(dim=1).cpu())
            if weights is not None:
                pools.setdefault(f"{layer}/bird", []).append(weighted_pool(values, weights).cpu())
                pools.setdefault(f"{layer}/background", []).append(weighted_pool(values, 1 - weights).cpu())
        if weights is not None:
            # The space of I-JEPA's prediction targets: last-layer tokens under a parameter-free layer norm.
            normed = F.layer_norm(tokens[args.layer_list[-1]], tokens[args.layer_list[-1]].shape[-1:])
            pools.setdefault("target/bird", []).append(weighted_pool(normed, bird_patches(weights).float()).cpu())
            pools.setdefault("target/background", []).append(
                weighted_pool(normed, background_patches(weights).float()).cpu())
        labels.append(batch_labels)
        metadata.append(batch_metadata)
        if (start // len(images)) % 40 == 0:
            print(f"[INFO] {start}/{len(subset)} images, {time.time() - began:.0f} s", flush=True)
    return {key: torch.cat(value) for key, value in pools.items()}, torch.cat(labels).long(), torch.cat(metadata).long()


def depth_block(train, evaluation, rows, probes: Probes, args) -> dict:
    result = {}
    for layer in args.layer_list:
        result[str(layer)] = {split: probes.score(probes.fit(train[f"{layer}/all"][rows[split]], rows["y"][split]),
                                                  evaluation[f"{layer}/all"], evaluation["y"])
                              for split in PROBE_SPLITS}
    return result


def dilution_block(train, evaluation, rows, probes: Probes, share_eval, groups, args) -> dict:
    last = args.layer_list[-1]
    result: dict = {"pools": {}, "evidence": {}, "conflict_error_by_bird_area": {}}
    for pool in ("all", "bird", "background"):
        result["pools"][pool] = {split: probes.score(probes.fit(train[f"{last}/{pool}"][rows[split]], rows["y"][split]),
                                                     evaluation[f"{last}/{pool}"], evaluation["y"])
                                 for split in PROBE_SPLITS}
    area = share_eval.mean(dim=1)
    sign = 2.0 * evaluation["y"].double() - 1.0
    for split in PROBE_SPLITS:
        parameters = probes.fit(train[f"{last}/all"][rows[split]], rows["y"][split])
        direction, _ = margin_direction(parameters["weight"].double(), parameters["scale"].double(),
                                        parameters["mean"].double())
        # Centred on the probe's training mean, the two terms add up to the margin minus the bias.
        centre = parameters["mean"].double()
        bird, rest = region_evidence(direction, evaluation[f"{last}/bird"].double() - centre,
                                     evaluation[f"{last}/background"].double() - centre, area.double(), sign)
        wrong = logistic_logits(parameters, evaluation[f"{last}/all"]).argmax(dim=1) != evaluation["y"]
        per_group = {}
        for group, name in enumerate(probes.names):
            inside = groups == group
            per_group[name] = {
                "images": int(inside.sum()),
                "bird_area": rounded(float(area[inside].mean()), 4),
                "bird_evidence": rounded(float(bird[inside].mean()), 4),
                "background_evidence": rounded(float(rest[inside].mean()), 4),
                "background_outvotes_bird": rounded(100 * float(((rest < 0) & (rest.abs() > bird.abs()))[inside]
                                                                .float().mean())),
                "error": rounded(100 * float(wrong[inside].float().mean())),
            }
        result["evidence"][split] = per_group
        conflict = (groups == CONFLICT[0]) | (groups == CONFLICT[1])
        result["conflict_error_by_bird_area"][split] = binned_error(wrong[conflict], area[conflict])
    return result


def mixing_block(train, evaluation, rows, probes: Probes, attention: torch.Tensor | None, args) -> dict:
    result: dict = {"decodable": {}}
    for layer in args.layer_list:
        entry = {}
        for target, target_name in (("y", "class"), ("a", "background")):
            for pool in ("bird", "background", "all"):
                parameters = probes.fit(train[f"{layer}/{pool}"][rows["ds_train"]], rows[target]["ds_train"])
                entry[f"{target_name}_from_{pool}"] = probes.score(parameters, evaluation[f"{layer}/{pool}"],
                                                                   evaluation[target])["group_mean_accuracy"]
        result["decodable"][str(layer)] = entry
    if attention is not None:
        blocks = []
        for index, stats in enumerate(attention, start=1):
            bird_to_bg, bg_to_bird, bg_area, bird_area = stats.unbind(dim=1)
            blocks.append({"block": index,
                           "bird_to_background": rounded(float(bird_to_bg.nanmean()), 4),
                           "bird_to_background_over_area": rounded(float((bird_to_bg / bg_area).nanmean()), 3),
                           "background_to_bird": rounded(float(bg_to_bird.nanmean()), 4),
                           "background_to_bird_over_area": rounded(float((bg_to_bird / bird_area).nanmean()), 3)})
        result["attention"] = {"images": int(attention.shape[1]), "per_block": blocks,
                               "meaning": "attention mass from queries of one region to keys of the other, averaged "
                                          "over heads; over_area divides by the key region's patch share (1 = uniform)"}
    return result


@torch.no_grad()
def predictor_pass(models, subset, share: torch.Tensor | None, args) -> dict:
    """Prediction losses and imagined pools of every evaluation image under three masking schemes."""

    target_encoder, context_encoder, predictor = models
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    generator = torch.Generator().manual_seed(args.seed)
    grid = int(round(target_encoder.pos_embed.shape[1] ** 0.5))
    out: dict[str, list[torch.Tensor]] = {}
    start = 0
    began = time.time()

    def add(key: str, value: torch.Tensor) -> None:
        out.setdefault(key, []).append(value.float().cpu())

    def predict(images, tokens, context, targets):
        with autocast(args.device):
            context_tokens = context_encoder.patch_tokens(images, context)
            predicted = predictor(context_tokens, context, targets)
        loss = smooth_l1(predicted, tokens)
        count = targets.sum(dim=1).clamp_min(1)
        return predicted.float(), (loss * targets).sum(dim=1) / count, loss

    for images, _, _ in loader:
        images = images.to(args.device)
        rows = slice(start, start + len(images))
        start += len(images)
        with autocast(args.device):
            tokens = target_encoder.patch_tokens(images).float()
        normed = F.layer_norm(tokens, tokens.shape[-1:])
        weights = None if share is None else share[rows].to(args.device)
        if weights is not None:
            bird, background = bird_patches(weights), background_patches(weights)
            for name, context, targets in (("bird_from_background", background, bird),
                                           ("background_from_bird", bird, background)):
                valid = (context.sum(dim=1) >= 2) & (targets.sum(dim=1) >= 2)
                # Invalid images get a dummy split, so no attention row is empty; their values are dropped.
                context, targets = context.clone(), targets.clone()
                context[~valid], targets[~valid] = True, False
                context[~valid, 0], targets[~valid, 0] = False, True
                predicted, loss, _ = predict(images, tokens, context, targets)
                add(f"{name}/valid", valid)
                add(f"{name}/loss", torch.where(valid, loss, torch.full_like(loss, math.nan)))
                add(f"{name}/imagined", weighted_pool(predicted, targets.float()))
                add(f"{name}/real", weighted_pool(normed, targets.float()))
        # The official masks: the share of target patches on the bird and the loss they carry.
        losses, bird_target, bird_loss, total_loss = [], [], [], []
        for _ in range(args.mask_draws):
            draws = [block_masks(grid, generator) for _ in range(len(images))]
            blocks = torch.stack([draw[0] for draw in draws], dim=1).to(args.device)  # [targets, batch, patches]
            context = torch.stack([draw[1] for draw in draws]).to(args.device)
            with autocast(args.device):
                context_tokens = context_encoder.patch_tokens(images, context)
            draw_loss = torch.zeros(len(images), device=args.device)
            draw_count = torch.zeros(len(images), device=args.device)
            draw_bird = torch.zeros(len(images), device=args.device)
            draw_bird_loss = torch.zeros(len(images), device=args.device)
            for targets in blocks:
                with autocast(args.device):
                    predicted = predictor(context_tokens, context, targets)
                loss = smooth_l1(predicted, tokens) * targets
                draw_loss += loss.sum(dim=1)
                draw_count += targets.sum(dim=1)
                if weights is not None:
                    draw_bird += (weights * targets).sum(dim=1)
                    draw_bird_loss += (loss * weights).sum(dim=1)
            losses.append(draw_loss / draw_count.clamp_min(1))
            total_loss.append(draw_loss)
            if weights is not None:
                bird_target.append(draw_bird / draw_count.clamp_min(1))
                bird_loss.append(draw_bird_loss / draw_loss.clamp_min(1e-12))
        add("official/loss", torch.stack(losses).mean(dim=0))
        if weights is not None:
            add("official/bird_share_of_targets", torch.stack(bird_target).mean(dim=0))
            add("official/bird_share_of_loss", torch.stack(bird_loss).mean(dim=0))
        if (start // len(images)) % 20 == 0:
            print(f"[INFO] predictor {start}/{len(subset)} images, {time.time() - began:.0f} s", flush=True)
    return {key: torch.cat(value) for key, value in out.items()}


def predictor_block(passed: dict, train, rows, probes: Probes, evaluation, groups, share_eval) -> dict:
    conflict = (groups == CONFLICT[0]) | (groups == CONFLICT[1])
    classes = evaluation["y"]

    def surprise(scores: torch.Tensor, valid: torch.Tensor | None = None) -> dict:
        keep = torch.isfinite(scores) if valid is None else valid.bool() & torch.isfinite(scores)
        per_group = {name: rounded(float(scores[keep & (groups == group)].mean()), 5)
                     for group, name in enumerate(probes.names)}
        within = {f"class_{label}": rounded(auroc(scores[keep & (classes == label)],
                                                  conflict[keep & (classes == label)]), 4)
                  for label in (0, 1)}
        return {"per_group_mean": per_group, "auroc_conflict_vs_aligned": rounded(auroc(scores[keep], conflict[keep]), 4),
                "auroc_within_class": within}

    result: dict = {"official_masks_surprise": surprise(passed["official/loss"])}
    if "bird_from_background/loss" not in passed:
        return result
    for name, probe_pool, target_key, meaning in (
            ("bird_from_background", "target/bird", "y",
             "class a probe reads from the bird the predictor imagines given only the background"),
            ("background_from_bird", "target/background", "a",
             "background a probe reads from the background the predictor imagines given only the bird")):
        valid = passed[f"{name}/valid"].bool()
        parameters = probes.fit(train[probe_pool][rows["ds_train"]], rows[target_key]["ds_train"])
        imagined = logistic_logits(parameters, passed[f"{name}/imagined"]).softmax(dim=1)[:, 1].float()
        real = logistic_logits(parameters, passed[f"{name}/real"]).softmax(dim=1)[:, 1].float()
        per_group = {}
        for group, label in enumerate(probes.names):
            inside = valid & (groups == group)
            per_group[label] = {"images": int(inside.sum()),
                                "imagined_positive_rate": rounded(100 * float((imagined[inside] > 0.5).float().mean())),
                                "real_positive_rate": rounded(100 * float((real[inside] > 0.5).float().mean())),
                                "imagined_mean_probability": rounded(float(imagined[inside].mean()), 4)}
        imagined_label = (imagined > 0.5).long()
        result[name] = {
            "meaning": meaning + "; positive = waterbird (class) or water (background)",
            "per_group": per_group,
            "imagined_agrees_with_class": rounded(100 * float((imagined_label == evaluation["y"])[valid].float().mean())),
            "imagined_agrees_with_background": rounded(100 * float((imagined_label == evaluation["a"])[valid].float().mean())),
            "real_agrees_with_target": rounded(100 * float(((real > 0.5).long() == evaluation[target_key])[valid]
                                                           .float().mean())),
            "surprise": surprise(passed[f"{name}/loss"], valid),
        }
    area = share_eval.mean(dim=1)
    result["signal"] = {
        "bird_area": rounded(float(area.mean()), 4),
        "bird_share_of_targets": rounded(float(passed["official/bird_share_of_targets"].mean()), 4),
        "bird_share_of_loss": rounded(float(passed["official/bird_share_of_loss"].mean()), 4),
        "per_group": {name: {"bird_area": rounded(float(area[groups == group].mean()), 4),
                             "bird_share_of_loss": rounded(float(passed["official/bird_share_of_loss"][groups == group]
                                                                 .mean()), 4)}
                      for group, name in enumerate(probes.names)},
    }
    return result


def summary_lines(result: dict, args) -> list[str]:
    lines = []
    depth = result["depth"]
    for split in PROBE_SPLITS:
        best = max(depth, key=lambda layer: depth[layer][split]["worst_group_accuracy"] or -1)
        last = str(args.layer_list[-1])
        lines.append(f"depth/{split}: last block WGA {depth[last][split]['worst_group_accuracy']}, "
                     f"best block {best} WGA {depth[best][split]['worst_group_accuracy']}")
    if "dilution" in result:
        for split in PROBE_SPLITS:
            pools = result["dilution"]["pools"]
            lines.append(f"dilution/{split}: WGA all {pools['all'][split]['worst_group_accuracy']}, "
                         f"bird-only {pools['bird'][split]['worst_group_accuracy']}, "
                         f"background-only {pools['background'][split]['worst_group_accuracy']}")
        last = result["mixing"]["decodable"][str(args.layer_list[-1])]
        lines.append(f"mixing: background read from bird tokens {last['background_from_bird']}, "
                     f"class read from background tokens {last['class_from_background']} (50 = none)")
    predictor = result.get("predictor_prior", {})
    if "bird_from_background" in predictor:
        entry = predictor["bird_from_background"]
        lines.append(f"predictor: imagined bird agrees with background {entry['imagined_agrees_with_background']}, "
                     f"with class {entry['imagined_agrees_with_class']}")
    if predictor:
        lines.append(f"surprise AUROC (official masks): {predictor['official_masks_surprise']['auroc_conflict_vs_aligned']}")
    return lines


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    started = time.time()
    eval_split = resolve_evaluation_split(None, args.final_test)
    output_dir = run_directory(args.seed, args.study, f"{args.model}_{args.dataset}", args.attempt_id)
    print(f"[results] Diagnostics JSON: {output_dir / 'diagnostics.json'}", flush=True)

    adapter_class = dataset_class(args.dataset)
    dataset = adapter_class(str(args.data_folder))
    eval_transform = dataset_transforms(adapter_class.image_size, adapter_class.mean, adapter_class.std)[2]
    train = dataset.get_subset("train", transform=eval_transform)
    evaluation = dataset.get_subset(eval_split, transform=eval_transform)
    spec = IJEPA_SPECS[args.model]
    grid = spec.image_size // spec.patch_size

    share_train = share_eval = None
    if args.dataset == "waterbirds":
        folder = ensure_segmentations(args.cub_root or Path(args.data_folder) / "cub_segmentations")
        names = dataset._input_array  # noqa: SLF001 - WILDS keeps file names here
        share_train, missing_train = load_masks(folder, [str(names[i]) for i in train.indices], spec.image_size, grid)
        share_eval, missing_eval = load_masks(folder, [str(names[i]) for i in evaluation.indices], spec.image_size, grid)
        print(f"[INFO] Bird masks: {missing_train} train and {missing_eval} {eval_split} images lack one", flush=True)
        if missing_train + missing_eval > 0.01 * (len(train) + len(evaluation)):
            raise FileNotFoundError(f"More than 1 percent of the bird masks are missing under {folder}.")

    models = build_ijepa_world_model(args.model, args.ckpt)
    models = tuple(model.to(args.device).eval() for model in models)
    print(f"[INFO] Pooling {len(train)} training images", flush=True)
    train_pools, train_y, train_metadata = pooled_features(models[0], train, share_train, args)
    print(f"[INFO] Pooling {len(evaluation)} {eval_split} images", flush=True)
    eval_pools, eval_y, eval_metadata = pooled_features(models[0], evaluation, share_eval, args)
    eval_pools["y"], eval_pools["a"] = eval_y, eval_metadata[:, 0]
    groups = eval_metadata[:, 0] + 2 * eval_metadata[:, 1]
    probes = Probes(args.l2, groups, GROUP_NAMES[args.dataset])

    position = {int(index): row for row, index in enumerate(train.indices)}
    rows: dict = {"y": {}, "a": {}}
    for split in PROBE_SPLITS:
        rows[split] = torch.tensor([position[int(index)] for index in dataset.get_subset(split).indices])
        rows["y"][split] = train_y[rows[split]]
        rows["a"][split] = train_metadata[rows[split], 0]

    result: dict = {
        "schema": "ijepa-spurious-diagnostics-v1",
        "dataset": args.dataset,
        "model": args.model,
        "eval_split": eval_split,
        "eval_images": len(eval_y),
        "layers": args.layer_list,
        "group_names": list(GROUP_NAMES[args.dataset]),
        "conflict_groups": [GROUP_NAMES[args.dataset][group] for group in CONFLICT],
        "probe_splits": {split: len(rows[split]) for split in PROBE_SPLITS},
    }
    print("[INFO] Depth probes", flush=True)
    result["depth"] = depth_block(train_pools, eval_pools, rows, probes, args)
    if share_eval is not None:
        print("[INFO] Dilution and mixing", flush=True)
        result["dilution"] = dilution_block(train_pools, eval_pools, rows, probes, share_eval, groups, args)
        attention = None
        if args.attention_images > 0:
            count = min(args.attention_images, len(evaluation))
            loader = DataLoader(torch.utils.data.Subset(evaluation, range(count)), batch_size=max(1, args.batch_size // 2),
                                num_workers=args.num_workers, shuffle=False)
            parts, offset = [], 0
            for images, _, _ in loader:
                with torch.no_grad(), autocast(args.device):
                    parts.append(attention_mixing(models[0], images.to(args.device), share_eval[offset:offset + len(images)]))
                offset += len(images)
            attention = torch.cat(parts, dim=1)
        result["mixing"] = mixing_block(train_pools, eval_pools, rows, probes, attention, args)
    if not args.skip_predictor:
        print("[INFO] Predictor pass", flush=True)
        passed = predictor_pass(models, evaluation, share_eval, args)
        result["predictor_prior"] = predictor_block(passed, train_pools, rows, probes, eval_pools, groups, share_eval)
    result["summary"] = summary_lines(result, args)
    result["seconds"] = round(time.time() - started)
    path = atomic_write_json(output_dir / "diagnostics.json", result)
    for line in result["summary"]:
        print(f"[results] {line}")
    print(f"[results] Diagnostics: {path}")
    return path


if __name__ == "__main__":
    main()
