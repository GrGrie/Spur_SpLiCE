"""Full I-JEPA pretraining from random weights on the biased training split of Spur-CIFAR10 or Waterbirds.

    python -m cospro.cli.ijepa_scratch_train --dataset spur_cifar10 --data_folder ~/Datasets --use_wandb
    python -m cospro.cli.ijepa_scratch_train --dataset waterbirds   --data_folder ~/Datasets --use_wandb
    python -m cospro.cli.ijepa_scratch_train --dataset spur_cifar10 --num_targets 8 --target_placement center_edge

Every weight trains: a ViT (``--arch``, default ViT-S) with patch ``--patch_size`` and a narrow predictor start
from the I-JEPA initialization (``cospro.models.ijepa_scratch``); the target encoder (the teacher) follows the
context encoder by EMA. The loss is the plain I-JEPA smooth-L1 on the layer-normed teacher tokens of the
target blocks (``cospro.methods.cross_context.cross_context_loss``, alpha 0).

Training set: the full ``train`` split as it is, biased (``cospro.methods.biased_training``): on Spur-CIFAR10
the two-line pattern equals the class pattern on 95 % of the 45,000 images, on Waterbirds the background
matches the bird on 95 % of the 4,795 images. The run refuses to start on anything else. ``--overlay clean``
or ``random`` (Spur-CIFAR10 only) are control arms without the correlation and are marked as such.

Patching (``cospro.methods.jepa_masking``): ``--num_targets`` target blocks per image (official 4) and
``--target_placement`` ``random`` (official) or ``center_edge`` (one block on the image centre, one on a
border, the rest random). Spur-CIFAR10 arms with one seed share their data order, crops and flips, whatever
the masks (the masks draw from their own generator).

Probe (AGENTS.md protocol), every ``--probe_every`` epochs and at the last one: frozen teacher, mean of its
last-layer patch tokens, logistic head (``fit_logistic_probe`` defaults). Balanced head (headline): fitted on
the group-balanced training subset (Spur-CIFAR10: the same number per (class, pattern) group, 14; Waterbirds:
``ds_train``). Biased head (diagnostic): fitted on the whole training split. Scored on ``val``; the final
epoch is also scored on ``test`` with ``--final_test``. Nothing is selected: the final epoch is the result.
The teacher's spectrum (``cospro.evaluation.rank_metrics``: effective rank, RankMe, alpha-ReQ, ...) on the
``val`` images is logged at the same epochs.

Outputs: ``outputs/seeds/<study>/seed_<NN>/<arm>/<attempt>/run.json`` and the weights at
``<scratch>/checkpoints/Spur_SpLiCE/<study>/seed_<NN>/<arm>/<attempt>/scratch_ijepa.pt``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from cospro.cli.ijepa_continued_pretraining import autocast, pair, seed_everything
from cospro.config.settings import wandb_entity
from cospro.data.base import IMAGENET_MEAN, IMAGENET_STD
from cospro.data.spur_cifar10 import CIFAR10_MEAN, CIFAR10_STD, SpurCIFAR10Config, SpurCIFAR10Dataset
from cospro.evaluation.rank_metrics import teacher_rank_report
from cospro.methods.biased_training import SSL_TRAIN_SPLIT, require_biased, training_set_record
from cospro.methods.cifar_line_pair import (
    CROP_SEED_OFFSET, OverlayImages, apply_views, digest_array, digest_json, sample_views, training_overlay,
)
from cospro.methods.context_invariance import momentum_at
from cospro.methods.cross_context import cross_context_loss
from cospro.methods.jepa_masking import PLACEMENTS, batch_masks, mask_summary
from cospro.methods.partial_finetune import warmup_cosine
from cospro.methods.scratch_ijepa import ScratchIJEPA, parameter_groups
from cospro.models.ijepa_scratch import ARCHS, build_scratch_world
from cospro.tracking.artifacts import atomic_write_json, run_directory, scratch_binary_directory, sha256_file

SCHEMA = "ijepa-scratch-train-v1"
STUDY = "ijepa_scratch"
DATASETS = ("spur_cifar10", "waterbirds")
OVERLAYS = ("spurious", "clean", "random")
#: Per-dataset defaults of the options left at None on the command line.
DEFAULTS = {
    "spur_cifar10": {"image_size": 32, "patch_size": 4, "batch_size": 256, "epochs": 300, "warmup_epochs": 15},
    "waterbirds": {"image_size": 224, "patch_size": 16, "batch_size": 128, "epochs": 300, "warmup_epochs": 15},
}
NORMALIZATION = {"spur_cifar10": (CIFAR10_MEAN, CIFAR10_STD), "waterbirds": (IMAGENET_MEAN, IMAGENET_STD)}
#: Smallest aligned share that counts as the biased training split.
MINIMUM_ALIGNED = {"waterbirds": 0.9}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--overlay", default="spurious", choices=OVERLAYS,
                        help="Spur-CIFAR10 only: spurious (biased, default), clean or random (control arms).")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--arch", default="vit_small", choices=sorted(ARCHS))
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--patch_size", type=int, default=None)
    # Optimization (I-JEPA recipe scaled to one GPU; lr is for --batch_size and not rescaled).
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--ema", type=pair, default=(0.996, 1.0))
    parser.add_argument("--crop_scale", type=pair, default=(0.3, 1.0))
    # Patching
    parser.add_argument("--num_targets", type=int, default=4, help="Target blocks per image (official 4).")
    parser.add_argument("--target_placement", default="random", choices=PLACEMENTS)
    parser.add_argument("--target_scale", type=pair, default=(0.15, 0.2))
    parser.add_argument("--context_scale", type=pair, default=(0.85, 1.0))
    parser.add_argument("--min_context", type=int, default=4, help="Fewest context patches a draw may leave.")
    # Probe
    parser.add_argument("--probe_every", type=int, default=25, help="Epochs between probes; the last epoch always.")
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--rank_tokens_images", type=int, default=256, help="Val images whose tokens enter the token spectrum.")
    parser.add_argument("--final_test", action="store_true", help="Also score the final epoch on the test split.")
    # Records
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default=STUDY)
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--max_train_images", type=int, default=0, help="Checks only: cut the split (refused with W&B).")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_name", default="CoSpRo")
    parser.add_argument("--entity", default=wandb_entity())
    parser.add_argument("--device", default="cuda",
                        help="cuda (default) refuses to start without a GPU; pass cpu explicitly for checks.")
    args = parser.parse_args(argv)
    for key, value in DEFAULTS[args.dataset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.dataset != "spur_cifar10" and args.overlay != "spurious":
        parser.error("--overlay applies to spur_cifar10 only.")
    if args.epochs < 1 or args.batch_size < 2 or not 0 <= args.warmup_epochs < args.epochs:
        parser.error("--epochs must be positive, --batch_size at least 2 and --warmup_epochs in [0, epochs).")
    if args.max_train_images and args.use_wandb:
        parser.error("--max_train_images is for checks and never logs to W&B.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("--device cuda but no GPU is visible; this run never falls back to CPU.")
    return args


def arm_name(args) -> str:
    parts = [args.arch, f"p{args.patch_size}", args.dataset]
    if args.dataset == "spur_cifar10":
        parts.append(args.overlay)
    parts += [f"t{args.num_targets}", args.target_placement]
    return "_".join(parts)


# --------------------------------------------------------------------------- data


class AugmentedImages(Dataset):
    """Waterbirds training images with their position in the split; labels and metadata are never read."""

    def __init__(self, dataset, ids: np.ndarray, transform) -> None:
        self.dataset, self.ids, self.transform = dataset, np.asarray(ids, dtype=np.int64), transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int]:
        return self.transform(self.dataset.get_input(int(self.ids[position])).convert("RGB")), position


class EvalImages(Dataset):
    """Images of ``ids`` as the dataset renders them (Spur-CIFAR10 with its metadata pattern)."""

    def __init__(self, dataset, ids: np.ndarray, transform) -> None:
        self.dataset, self.ids, self.transform = dataset, np.asarray(ids, dtype=np.int64), transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, row: int) -> torch.Tensor:
        return self.transform(self.dataset.get_input(int(self.ids[row])).convert("RGB"))


def load_dataset(args):
    if args.dataset == "spur_cifar10":
        config = SpurCIFAR10Config(root_dir=str(args.data_folder))
        dataset = SpurCIFAR10Dataset.from_config(config)
        record = {key: value for key, value in dataclasses.asdict(config).items()
                  if key not in ("root_dir", "download", "train_split", "eval_split")}
        return dataset, record
    from cospro.data.waterbirds import WaterbirdsDataset

    return WaterbirdsDataset(str(args.data_folder)), {"name": "waterbirds"}


def eval_transform(args):
    mean, std = NORMALIZATION[args.dataset]
    return transforms.Compose([transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(),
                               transforms.Normalize(mean, std)])


# --------------------------------------------------------------------------- probe


@torch.no_grad()
def encode(model: ScratchIJEPA, dataset, ids: np.ndarray, args, token_images: int = 0
           ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mean-pooled teacher tokens of ``ids`` and the full tokens of the first ``token_images`` of them."""

    loader = DataLoader(EvalImages(dataset, ids, eval_transform(args)), batch_size=256, shuffle=False,
                        num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    pooled, tokens, seen = [], [], 0
    model.eval()
    for batch in loader:
        with autocast(args.device):
            out = model.target_tokens(batch.to(args.device, non_blocking=True)).float()
        pooled.append(out.mean(dim=1).cpu())
        if seen < token_images:
            tokens.append(out[: token_images - seen].cpu())
            seen += len(tokens[-1])
    model.train()
    return torch.cat(pooled), (torch.cat(tokens) if tokens else None)


def split_ids(dataset, split: str, limit: int = 0) -> np.ndarray:
    ids = np.sort(np.asarray(dataset.get_subset(split).indices, dtype=np.int64))
    return ids[:limit] if limit else ids


def metadata(dataset, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    meta = dataset.metadata_array[torch.as_tensor(ids)].numpy().astype(np.int64)
    return meta[:, dataset.target_metadata_index], meta[:, dataset.spurious_metadata_index]


def head_scores(args, dataset, train_x, train_ids, eval_x, eval_ids) -> dict:
    """Balanced (headline) and biased (diagnostic) heads, scored per group on the evaluation rows."""

    train_y, train_s = metadata(dataset, train_ids)
    eval_y, eval_s = metadata(dataset, eval_ids)
    if args.dataset == "spur_cifar10":
        from cospro.cli.ijepa_cifar_line_eval import balanced_rows, fit_and_score

        rows, subset = balanced_rows(train_y, train_s, seed=0)
        target = {"labels": eval_y, "colors": eval_s}
        balanced, _ = fit_and_score(train_x[rows], train_y[rows], eval_x, target, args.l2)
        biased, _ = fit_and_score(train_x, train_y, eval_x, target, args.l2)
        keep = ("accuracy", "worst_group_accuracy", "worst_group", "worst_group_n", "group_mean_accuracy",
                "aligned_accuracy", "misaligned_accuracy", "group_accuracy", "group_counts")
        return {"balanced": {k: balanced[k] for k in keep} | {"subset": subset},
                "biased": {k: biased[k] for k in keep}}
    from cospro.evaluation.probe_protocol import fit_and_score, group_ids

    groups = group_ids(torch.as_tensor(eval_y), torch.as_tensor(eval_s))
    names = ["landbird on land", "landbird on water", "waterbird on land", "waterbird on water"]
    position = {int(index): row for row, index in enumerate(train_ids)}
    ds_rows = torch.tensor(sorted(position[int(i)] for i in dataset.get_subset("ds_train").indices if int(i) in position))
    out = {}
    for name, rows in (("balanced", ds_rows), ("biased", torch.arange(len(train_ids)))):
        result = fit_and_score(train_x, torch.as_tensor(train_y), rows, eval_x, torch.as_tensor(eval_y), groups, args.l2)
        worst = int(np.nanargmin(result["group_accuracy"]))
        out[name] = {"accuracy": round(result["accuracy"], 2), "worst_group_accuracy": round(result["worst_group_accuracy"], 2),
                     "worst_group": names[worst], "worst_group_n": int((groups == worst).sum()),
                     "group_mean_accuracy": round(result["group_mean_accuracy"], 2),
                     "group_accuracy": [round(value, 2) for value in result["group_accuracy"]],
                     "group_counts": torch.bincount(groups, minlength=4).tolist(), "fit_images": int(len(rows))}
    return out


def probe(model, dataset, args, train_ids, splits: tuple[str, ...]) -> dict:
    train_x, _ = encode(model, dataset, train_ids, args)
    result = {}
    for split in splits:
        ids = split_ids(dataset, split, args.max_train_images)
        eval_x, tokens = encode(model, dataset, ids, args, token_images=args.rank_tokens_images if split == "val" else 0)
        result[split] = head_scores(args, dataset, train_x, train_ids, eval_x, ids)
        if split == "val":
            result["teacher_rank"] = teacher_rank_report(eval_x, tokens, seed=args.seed)
    return result


def flat_probe_log(epoch_probe: dict) -> dict[str, float]:
    """Stable W&B keys: <split>_wga_<head>, <split>_acc_<head>, teacher/<image|token>_<metric>."""

    out = {}
    for split in ("val", "test"):
        for head in ("balanced", "biased"):
            if split in epoch_probe:
                out[f"probe/{split}_wga_{head}"] = epoch_probe[split][head]["worst_group_accuracy"]
                out[f"probe/{split}_acc_{head}"] = epoch_probe[split][head]["accuracy"]
    for level, metrics in epoch_probe.get("teacher_rank", {}).items():
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and key not in ("samples", "dim") and math.isfinite(value):
                out[f"teacher/{level}_{key}"] = value
    return out


# --------------------------------------------------------------------------- training


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    seed_everything(args.seed)
    arm = arm_name(args)
    identity = {"study": args.study, "seed": args.seed, "arm": arm, "attempt_id": args.attempt_id}
    output_dir = run_directory(args.seed, args.study, arm, args.attempt_id)
    if (output_dir / "run.json").exists():
        raise FileExistsError(f"{output_dir / 'run.json'} exists; choose another --attempt_id.")
    checkpoint_path = scratch_binary_directory("checkpoints", identity) / "scratch_ijepa.pt"
    if args.save_checkpoint and checkpoint_path.exists():
        raise FileExistsError(f"{checkpoint_path} exists; choose another --attempt_id.")
    print(f"[results] Run JSON: {output_dir / 'run.json'}", flush=True)

    dataset, dataset_record = load_dataset(args)
    train_ids = split_ids(dataset, SSL_TRAIN_SPLIT)
    mean, std = NORMALIZATION[args.dataset]
    if args.dataset == "spur_cifar10":
        colors = training_overlay(dataset, train_ids, args.overlay)
        training_set = training_set_record(dataset, train_ids, None if args.overlay == "clean" else colors)
        if args.overlay == "spurious":
            training_set = require_biased(training_set, dataset.train_spurious_correlation - 0.01)
        else:
            training_set |= {"biased": False, "control_arm": args.overlay}
        images = OverlayImages(dataset.render, train_ids, colors)
    else:
        colors = None
        training_set = require_biased(training_set_record(dataset, train_ids), MINIMUM_ALIGNED["waterbirds"])
        crop = transforms.Compose([
            transforms.RandomResizedCrop(args.image_size, scale=tuple(args.crop_scale)),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean, std)])
        images = AugmentedImages(dataset, train_ids, crop)
    if args.max_train_images:
        train_ids = train_ids[: args.max_train_images]
        images.ids = images.ids[: args.max_train_images]
        if colors is not None:
            images.colors = images.colors[: args.max_train_images]
    print(f"[INFO] SSL training set: {training_set['images']} {SSL_TRAIN_SPLIT} images, aligned share "
          f"{training_set['aligned_share']}, biased {training_set['biased']}", flush=True)

    target, context, predictor = build_scratch_world(args.arch, args.image_size, args.patch_size, args.seed)
    model = ScratchIJEPA(target, context, predictor).to(args.device)
    mask_options = {"num_targets": args.num_targets, "placement": args.target_placement,
                    "target_scale": tuple(args.target_scale), "context_scale": tuple(args.context_scale),
                    "min_context": args.min_context}
    loader = DataLoader(images, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(args.seed), num_workers=args.num_workers,
                        pin_memory=args.device.startswith("cuda"), persistent_workers=args.num_workers > 0)
    steps_per_epoch = len(loader)
    total_steps, warmup_steps = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    crop_generator = torch.Generator().manual_seed(args.seed + CROP_SEED_OFFSET)
    mask_generator = torch.Generator().manual_seed(args.seed + 2)
    optimizer = torch.optim.AdamW(parameter_groups(model, args.weight_decay), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.device.startswith("cuda"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    recipe = {key: value for key, value in vars(args).items()
              if key not in ("entity", "use_wandb", "wandb_name", "attempt_id", "study", "log_every", "num_workers",
                             "device", "save_checkpoint", "data_folder")}
    recipe |= {"dataset_config": dataset_record, "train_ids_sha256": digest_array(train_ids),
               "loss": "plain I-JEPA smooth-L1 (cross_context_loss, alpha 0)", "init": "I-JEPA init, random weights",
               "lr_schedule": "linear warmup, cosine to 0 (per step)", "ema_schedule": "linear",
               "generators": {"loader": "seed", "crops": f"seed + {CROP_SEED_OFFSET}", "masks": "seed + 2"}}
    print(f"[INFO] {arm}: {trainable / 1e6:.1f}M trainable parameters; {len(images)} images; {args.epochs} epochs x "
          f"{steps_per_epoch} steps of {args.batch_size}; grid {model.grid}x{model.grid}", flush=True)

    run = None
    if args.use_wandb:
        import wandb

        run = wandb.init(project=args.wandb_name, entity=args.entity, name=f"{arm}_S{args.seed}",
                         config=recipe | {"arm": arm, "training_set": training_set},
                         tags=[args.study, args.dataset, "ijepa_scratch", f"targets_{args.num_targets}",
                               args.target_placement, "label_free"])
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    hashers = {name: hashlib.sha256() for name in ("order", "views", "masks")}
    trace, probes, window = [], [], {}
    mask_totals = {"context_share": 0.0, "target_union_share": 0.0, "target_block_share": 0.0, "batches": 0}
    step, started = 0, time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        for pixels, positions in loader:
            if args.dataset == "spur_cifar10":
                views = sample_views(len(pixels), pixels.shape[-2], pixels.shape[-1], tuple(args.crop_scale), crop_generator)
                hashers["views"].update(digest_array(views).encode())
                inputs = apply_views(pixels, views, args.image_size, mean, std)
            else:
                inputs = pixels
            masks = batch_masks(len(pixels), model.grid, mask_generator, **mask_options)
            hashers["order"].update(digest_array(positions).encode())
            hashers["masks"].update(digest_array(masks["targets"], masks["context"]).encode())
            if mask_totals["batches"] < 200:
                for key, value in mask_summary(masks).items():
                    mask_totals[key] += value
                mask_totals["batches"] += 1
            inputs = inputs.to(args.device, non_blocking=True)
            factor = warmup_cosine(step, total_steps, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * factor
            with autocast(args.device):
                target_tokens = model.target_tokens(inputs)
                loss, _ = cross_context_loss(model, inputs, masks, target_tokens)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            momentum = momentum_at(step, total_steps, *args.ema)
            model.update_target(momentum)
            step += 1
            window["loss"] = window.get("loss", 0.0) + float(loss)
            window["n"] = window.get("n", 0) + 1
            if step % args.log_every == 0:
                mean_loss = window["loss"] / window["n"]
                window = {}
                trace.append({"step": step, "epoch": epoch, "loss": round(mean_loss, 5)})
                print(f"[step {step}/{total_steps}] epoch {epoch} loss {mean_loss:.4f} lr x{factor:.3f} "
                      f"ema {momentum:.5f} | {time.time() - started:.0f} s", flush=True)
                if run is not None:
                    run.log({"train/loss": mean_loss, "train/lr_factor": factor, "train/ema": momentum, "epoch": epoch},
                            step=step)
        if epoch % args.probe_every == 0 or epoch == args.epochs:
            splits = ("val", "test") if epoch == args.epochs and args.final_test else ("val",)
            result = probe(model, dataset, args, train_ids, splits)
            probes.append({"epoch": epoch, "step": step, **result})
            logged = flat_probe_log(result)
            print(f"[probe] epoch {epoch}: val WGA balanced {logged['probe/val_wga_balanced']:.2f} "
                  f"(acc {logged['probe/val_acc_balanced']:.2f}), biased {logged['probe/val_wga_biased']:.2f}; "
                  f"teacher effective rank {result['teacher_rank']['image']['effective_rank']}", flush=True)
            if run is not None:
                run.log(logged | {"epoch": epoch}, step=step)

    checkpoint = None
    if args.save_checkpoint:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"schema": SCHEMA, "arm": arm, "arch": args.arch, "image_size": args.image_size,
                    "patch_size": args.patch_size, "seed": args.seed, "steps": step,
                    "recipe_sha256": digest_json(recipe), "state": model.trained_state()}, checkpoint_path)
        checkpoint = {"path": str(checkpoint_path), "bytes": checkpoint_path.stat().st_size,
                      "sha256": sha256_file(checkpoint_path), "stage": "final", "retention": "retained"}
        print(f"[results] Saved checkpoint {checkpoint_path} ({checkpoint['bytes'] / 1e6:.0f} MB)", flush=True)

    final = probes[-1]
    batches = max(1, mask_totals.pop("batches"))
    payload = {
        "schema": SCHEMA, "status": "complete", "arm": arm, "dataset": args.dataset,
        "recipe": recipe, "recipe_sha256": digest_json(recipe),
        "training_set": training_set, "labels_used_in_training": False,
        "masks": mask_options | {key: round(value / batches, 4) for key, value in mask_totals.items()},
        "steps": step, "epochs": args.epochs, "trainable_parameters": trainable,
        "sequence_sha256": {name: hasher.hexdigest() for name, hasher in hashers.items()},
        "checkpoint_selection": "fixed final epoch",
        "probe_protocol": "frozen EMA teacher, mean-pooled tokens, fit_logistic_probe defaults; balanced head = "
                          + ("14 per (class, pattern) group from train" if args.dataset == "spur_cifar10" else "ds_train")
                          + "; biased head = full train (diagnostic)",
        "headline": {"split": "test" if "test" in final else "val",
                     "worst_group_accuracy_balanced": final.get("test", final["val"])["balanced"]["worst_group_accuracy"],
                     "accuracy_balanced": final.get("test", final["val"])["balanced"]["accuracy"],
                     "worst_group": final.get("test", final["val"])["balanced"]["worst_group"],
                     "worst_group_n": final.get("test", final["val"])["balanced"]["worst_group_n"]},
        "val_wga_balanced": final["val"]["balanced"]["worst_group_accuracy"],
        "teacher_rank": final["teacher_rank"],
        "probes": probes, "trace": trace,
        "checkpoint": checkpoint["path"] if checkpoint else None, "checkpoint_record": checkpoint,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "seconds": round(time.time() - started, 1),
    }
    if args.device.startswith("cuda"):
        payload["gpu_peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    path = atomic_write_json(output_dir / "run.json", payload)
    if run is not None:
        run.summary.update(flat_probe_log(final) | {"val_wga_balanced": payload["val_wga_balanced"],
                                                     "headline_split": payload["headline"]["split"]})
        run.finish()
    print(f"[results] {payload['headline']['split']} WGA (balanced head) "
          f"{payload['headline']['worst_group_accuracy_balanced']:.2f}; wrote {path}", flush=True)
    return path


if __name__ == "__main__":
    main()
