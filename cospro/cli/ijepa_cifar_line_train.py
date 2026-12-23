"""Continue I-JEPA pretraining on CIFAR-10 images, clean or with the Spur-CIFAR10 line: one arm of a matched pair.

    python -m cospro.cli.ijepa_cifar_line_train --overlay clean    --data_folder ~/Datasets --use_wandb
    python -m cospro.cli.ijepa_cifar_line_train --overlay spurious --data_folder ~/Datasets --use_wandb
    python -m cospro.cli.ijepa_cifar_line_train --overlay random   --data_folder ~/Datasets --use_wandb

Both arms start from the official I-JEPA ViT-H/14 IN-1k checkpoint and continue it with the plain recipe of
``cospro.cli.ijepa_cross_context --arm plain`` (last 12 context-encoder blocks and the predictor train with
AdamW, the target encoder follows by EMA 0.996 -> 1, the official I-JEPA mask collator, RandomResizedCrop
0.3-1 with flips, float16 autocast). They read the 45,000 images of the Spur-CIFAR10 ``train`` split
(the first 45,000 CIFAR-10 training images) for a fixed number of steps and keep the final step.

``--overlay spurious`` draws the Spur-CIFAR10 pattern on each image before the crop: a vertical line in all
three channels and a horizontal line in the red channel (Nagarajan et al.), 1 pixel wide through the centre,
whose pattern is the class pattern on 95 % of the images (``spurious_seed`` 0).
``--overlay clean`` reads the same CIFAR-10 pixels without the line. ``--overlay random`` draws the same line
in a colour drawn per image independently of the class: the control that separates learning the
colour-class correlation from seeing lines at all. With the same ``--seed`` the arms
see the same images in the same order with the same crops, flips and masks
(``cospro.methods.cifar_line_pair``); run.json holds digests of the whole order, crop and mask sequence,
and ``cospro.cli.ijepa_cifar_line_compare`` refuses a pair whose recipe or digests differ.

``--num_targets`` and ``--target_placement`` change the I-JEPA target blocks (``cospro.methods.jepa_masking``).
Blocks are a property of the training step, so the official checkpoint, pretrained with four, loads unchanged.
The defaults draw the official masks and keep the recipe of earlier runs; other values enter the recipe, so
arms with different masks never count as matched.

Training is self-supervised: the loader yields the 32-pixel image and its position only; labels, line
colours and groups never reach the loss, and nothing is selected on a labelled metric. The class labels
serve only to record, offline, how often the training line colour equals the class colour. The first
``--signal_check_steps`` batches also render the same crops without the line, to record how often the
line is still in the model input after cropping.

Outputs: ``outputs/seeds/<study>/seed_<NN>/<model>_cifar_<overlay>/<attempt>/run.json`` and the changed
parameters at ``<scratch>/checkpoints/Spur_SpLiCE/<study>/seed_<NN>/<arm>/<attempt>/continued.pt``.
Neither file is ever overwritten.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cospro.cli.ijepa_continued_pretraining import autocast, pair, parameter_groups, seed_everything
from cospro.cli.ijepa_structural_gate import parameter_fingerprint
from cospro.config.settings import wandb_entity
from cospro.data.base import IMAGENET_MEAN, IMAGENET_STD
from cospro.data.spur_cifar10 import SpurCIFAR10Config, SpurCIFAR10Dataset
from cospro.methods.biased_training import require_biased, training_set_record
from cospro.methods.cifar_line_pair import (
    CROP_SEED_OFFSET, OVERLAYS, STUDY, OverlayImages, apply_views, arm_name, digest_array, digest_json, line_in_view,
    line_rows, sample_views, training_overlay,
)
from cospro.methods.context_invariance import ContinuedIJEPA, momentum_at
from cospro.methods.cross_context import cross_context_loss, jepa_masks
from cospro.methods.jepa_masking import PLACEMENTS, batch_masks, mask_summary
from cospro.methods.partial_finetune import warmup_cosine
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory, scratch_binary_directory, sha256_file

SCHEMA = "ijepa-cifar-line-train-v1"
TRAIN_SPLIT = "train"
#: Steps whose masks enter the recorded mean context and target shares.
MASK_SUMMARY_STEPS = 200
#: Fields of the image batches the training step consumes; anything else is a bug.
BATCH_FIELDS = ("image_uint8", "position")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overlay", required=True, choices=OVERLAYS)
    parser.add_argument("--model", default="ijepa_vith14_in1k", choices=IJEPA_MODEL_NAMES)
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty downloads it to scratch.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    # The plain recipe of ijepa_cross_context, with a fixed step budget instead of epochs.
    parser.add_argument("--steps", type=int, default=3000, help="Fixed final step (the Waterbirds plain run: 2980).")
    parser.add_argument("--warmup_steps", type=int, default=150, help="Linear warmup, then cosine decay to 0.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--trainable_blocks", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--predictor_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--ema", type=pair, default=(0.996, 1.0))
    parser.add_argument("--crop_scale", type=pair, default=(0.3, 1.0))
    parser.add_argument("--num_targets", type=int, default=4, help="Target blocks per image (official 4).")
    parser.add_argument("--target_placement", default="random", choices=PLACEMENTS,
                        help="random (official) or center_edge: one block on the centre, one on a border.")
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    # Records
    parser.add_argument("--signal_check_steps", type=int, default=50,
                        help="First steps whose model inputs are compared with the same crops without the line.")
    parser.add_argument("--receipt_steps", type=int, default=3, help="First steps whose order, crops and masks are listed.")
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--save_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default=STUDY)
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_name", default="CoSpRo")
    parser.add_argument("--entity", default=wandb_entity())
    parser.add_argument("--device", default="cuda",
                        help="cuda (default) refuses to start without a GPU; pass cpu explicitly for checks.")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.batch_size < 2 or not 0 <= args.warmup_steps < args.steps:
        parser.error("--steps must be positive, --batch_size at least 2 and --warmup_steps in [0, steps).")
    if args.num_targets < (2 if args.target_placement == "center_edge" else 1):
        parser.error("--num_targets must be at least 1 (2 with --target_placement center_edge).")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("--device cuda but no GPU is visible; this run never falls back to CPU.")
    return args


def official_masks(args) -> bool:
    return args.num_targets == 4 and args.target_placement == "random"


def draw_masks(args, batch: int, grid: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    if official_masks(args):
        return jepa_masks(batch, grid, generator)
    return batch_masks(batch, grid, generator, num_targets=args.num_targets, placement=args.target_placement)


def recipe(args, dataset_config: dict, train_ids: np.ndarray, init_fingerprint: str, size: int) -> dict:
    """Everything the two arms must share. The overlay is deliberately absent."""

    return {
        "model": args.model, "init_fingerprint": init_fingerprint, "seed": args.seed,
        "dataset": "spur_cifar10", "dataset_config": dataset_config, "train_split": TRAIN_SPLIT,
        "train_images": int(len(train_ids)), "train_ids_sha256": digest_array(train_ids),
        "steps": args.steps, "warmup_steps": args.warmup_steps, "batch_size": args.batch_size,
        "trainable_blocks": args.trainable_blocks, "lr": args.lr, "predictor_lr": args.predictor_lr,
        "weight_decay": args.weight_decay, "ema": list(args.ema), "crop_scale": list(args.crop_scale),
        "gradient_checkpointing": args.gradient_checkpointing, "image_size": size,
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "masks": "official I-JEPA collator (cospro.methods.cross_context.jepa_masks)" if official_masks(args) else
                 f"{args.num_targets} target blocks, {args.target_placement} placement (cospro.methods.jepa_masking)",
        "loss": "plain I-JEPA smooth-L1 (cospro.methods.cross_context.cross_context_loss, alpha 0)",
        "precision": "float16 autocast + GradScaler on CUDA",
        "generators": {"loader": "seed", "crops": f"seed + {CROP_SEED_OFFSET}", "masks": "seed"},
        "evaluated_encoder": "EMA target encoder at the final step",
    }


def train_step(model: ContinuedIJEPA, images: torch.Tensor, masks: dict[str, torch.Tensor]
               ) -> tuple[torch.Tensor, dict[str, float]]:
    """The plain I-JEPA loss of one batch: model inputs and random I-JEPA blocks, nothing else."""

    target_tokens = model.target_tokens(images)
    loss, _ = cross_context_loss(model, images, masks, target_tokens)
    return loss, {"loss": float(loss)}


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    seed_everything(args.seed)
    arm = arm_name(args.model, args.overlay)
    identity = {"study": args.study, "seed": args.seed, "arm": arm, "attempt_id": args.attempt_id}
    output_dir = run_directory(args.seed, args.study, arm, args.attempt_id)
    if (output_dir / "run.json").exists():
        raise FileExistsError(f"{output_dir / 'run.json'} exists; choose another --attempt_id.")
    checkpoint_path = scratch_binary_directory("checkpoints", identity) / "continued.pt"
    if args.save_checkpoint and checkpoint_path.exists():
        raise FileExistsError(f"{checkpoint_path} exists; choose another --attempt_id.")
    print(f"[results] Run JSON: {output_dir / 'run.json'}", flush=True)

    config = SpurCIFAR10Config(root_dir=str(args.data_folder))
    dataset = SpurCIFAR10Dataset.from_config(config)
    # train_split / eval_split of DatasetConfig name the probe's splits and play no part in this training.
    dataset_config = {key: value for key, value in dataclasses.asdict(config).items()
                      if key not in ("root_dir", "download", "train_split", "eval_split")}
    train_ids = np.asarray(dataset.get_subset(TRAIN_SPLIT).indices, dtype=np.int64)
    colors = training_overlay(dataset, train_ids, args.overlay)
    training_set = training_set_record(dataset, train_ids, None if colors is None else colors)
    if args.overlay == "spurious":
        training_set = require_biased(training_set, config.train_spurious_correlation - 0.01)
    else:
        training_set |= {"biased": False, "control_arm": args.overlay}
    overlay_record = {"overlay": args.overlay, "line_rows": list(line_rows(dataset.line_width)),
                      "line_cols": list(line_rows(dataset.line_width)), "pattern": "nagarajan_two_lines"}
    if colors is not None:
        # Offline description of the constructed dataset; the labels go nowhere else.
        labels = dataset.y_array[torch.as_tensor(train_ids)].numpy()
        overlay_record.update(colors_sha256=digest_array(colors),
                              color_equals_class=round(float((colors == labels).mean()), 4),
                              color_counts=np.bincount(colors, minlength=10).tolist())
    images = OverlayImages(dataset.render, train_ids, colors)

    spec = IJEPA_SPECS[args.model]
    world = build_ijepa_world_model(args.model, args.ckpt)
    init_fingerprint = digest_json([parameter_fingerprint(module) for module in world])
    model = ContinuedIJEPA(*world, trainable_blocks=args.trainable_blocks,
                           gradient_checkpointing=args.gradient_checkpointing).to(args.device)
    del world
    shared = recipe(args, dataset_config, train_ids, init_fingerprint, spec.image_size)
    recipe_sha256 = digest_json(shared)
    rows = line_rows(dataset.line_width)
    cols = line_rows(dataset.line_width)

    loader = DataLoader(images, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(args.seed), num_workers=args.num_workers,
                        pin_memory=args.device.startswith("cuda"), persistent_workers=False)
    crop_generator = torch.Generator().manual_seed(args.seed + CROP_SEED_OFFSET)
    mask_generator = torch.Generator().manual_seed(args.seed)
    optimizer = torch.optim.AdamW(parameter_groups(model, args))
    scaler = torch.amp.GradScaler("cuda", enabled=args.device.startswith("cuda"))
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"[INFO] {arm}: {trainable / 1e6:.1f}M trainable parameters; {len(images)} train images; "
          f"{args.steps} steps of {args.batch_size}; recipe {recipe_sha256[:16]}; no labels reach training",
          flush=True)

    run = None
    if args.use_wandb:
        import wandb

        run = wandb.init(project=args.wandb_name, entity=args.entity,
                         config={key: value for key, value in vars(args).items() if key != "entity"}
                         | {"arm": arm, "recipe_sha256": recipe_sha256},
                         name=f"{arm}_s{args.steps}_S{args.seed}"
                              + ("" if official_masks(args) else f"_t{args.num_targets}_{args.target_placement}"),
                         tags=[STUDY, args.study, "spur_cifar10", args.overlay, "label_free",
                               f"targets_{args.num_targets}", args.target_placement])
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    hashers = {name: hashlib.sha256() for name in ("order", "views", "masks")}
    receipts, trace = [], []
    mask_shares: dict[str, list[float]] = {}
    line = {"images": 0, "line_rows_in_crop": 0}
    signal = {"images": 0, "input_differs_from_clean": 0, "differs_without_line_rows": 0,
              "line_rows_without_difference": 0}
    window: dict[str, float] = {}
    step, epoch, started = 0, 0, time.time()
    model.train()
    while step < args.steps:
        epoch += 1
        for batch in loader:
            if step >= args.steps:
                break
            if len(batch) != len(BATCH_FIELDS):
                raise RuntimeError(f"training batch has {len(batch)} fields; expected {BATCH_FIELDS}")
            pixels, positions = batch
            views = sample_views(len(pixels), pixels.shape[-2], pixels.shape[-1], args.crop_scale, crop_generator)
            masks = draw_masks(args, len(pixels), model.grid, mask_generator)
            if step < MASK_SUMMARY_STEPS:
                for key, value in mask_summary(masks).items():
                    mask_shares.setdefault(key, []).append(value)
            hashers["order"].update(digest_array(positions).encode())
            hashers["views"].update(digest_array(views).encode())
            hashers["masks"].update(digest_array(masks["targets"], masks["context"]).encode())
            covers = line_in_view(views, rows, cols)
            line["images"] += len(pixels)
            line["line_rows_in_crop"] += int(covers.sum())
            inputs = apply_views(pixels, views, spec.image_size, IMAGENET_MEAN, IMAGENET_STD)
            if step < args.signal_check_steps:
                clean = inputs if colors is None else apply_views(
                    torch.stack([images.image(int(p), with_line=False) for p in positions]), views,
                    spec.image_size, IMAGENET_MEAN, IMAGENET_STD)
                differs = (inputs - clean).abs().flatten(1).amax(dim=1) > 1e-6
                signal["images"] += len(pixels)
                signal["input_differs_from_clean"] += int(differs.sum())
                signal["differs_without_line_rows"] += int((differs & ~covers).sum())
                signal["line_rows_without_difference"] += int((covers & ~differs).sum()) if colors is not None else 0
            if step < args.receipt_steps:
                receipts.append({"step": step, "positions": positions[:8].tolist(),
                                 "positions_sha256": digest_array(positions)[:16],
                                 "views_sha256": digest_array(views)[:16],
                                 "masks_sha256": digest_array(masks["targets"], masks["context"])[:16],
                                 "input_checksum": round(float(inputs.double().sum()), 3)})
            inputs = inputs.to(args.device, non_blocking=True)
            factor = warmup_cosine(step, args.steps, args.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
            with autocast(args.device):
                loss, values = train_step(model, inputs, masks)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}: {values}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            momentum = momentum_at(step, args.steps, *args.ema)
            model.update_target(momentum)
            step += 1
            for key, value in values.items():
                window[key] = window.get(key, 0.0) + value
            if step % args.log_every == 0 or step == args.steps:
                count = args.log_every if step % args.log_every == 0 else step % args.log_every
                means = {key: round(value / count, 5) for key, value in window.items()}
                window = {}
                trace.append({"step": step, "epoch": epoch, **means})
                print(f"[step {step}/{args.steps}] epoch {epoch} " + " ".join(f"{k} {v:.4f}" for k, v in means.items())
                      + f" lr x{factor:.3f} ema {momentum:.5f} | {time.time() - started:.0f} s", flush=True)
                if run is not None:
                    run.log({f"train/{key}": value for key, value in means.items()}
                            | {"train/lr_factor": factor, "train/ema": momentum, "epoch": epoch}, step=step)

    if colors is not None and signal["images"] and not signal["input_differs_from_clean"]:
        raise RuntimeError("the spurious arm's model inputs never contained the line in the checked steps")
    checkpoint = None
    if args.save_checkpoint:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"schema": SCHEMA, "model": args.model, "arm": arm, "overlay": args.overlay,
                    "study": args.study, "seed": args.seed, "attempt_id": args.attempt_id, "steps": step,
                    "trainable_blocks": args.trainable_blocks, "recipe_sha256": recipe_sha256,
                    "state": model.trained_state()}, checkpoint_path)
        checkpoint = {"kind": "continued_parameters", "stage": "final", "steps": step, "path": str(checkpoint_path),
                      "bytes": checkpoint_path.stat().st_size, "sha256": sha256_file(checkpoint_path),
                      "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "retention": "retained"}
        print(f"[results] Saved checkpoint {checkpoint_path} ({checkpoint['bytes'] / 1e9:.2f} GB, "
              f"sha256 {checkpoint['sha256'][:16]})", flush=True)

    payload = {
        "schema": SCHEMA,
        "status": "complete",
        "arm": arm,
        "overlay": overlay_record,
        "recipe": shared,
        "recipe_sha256": recipe_sha256,
        "config": {key: value for key, value in vars(args).items() if key != "entity"},
        "steps": step,
        "epochs_started": epoch,
        "trainable_parameters": trainable,
        "sequence_sha256": {name: hasher.hexdigest() for name, hasher in hashers.items()},
        "receipts": receipts,
        "masks": {"num_targets": args.num_targets, "placement": args.target_placement}
                 | {key: round(float(np.mean(values)), 4) for key, values in mask_shares.items()},
        "line_in_model_input": line | {"share": round(line["line_rows_in_crop"] / max(1, line["images"]), 4)},
        "signal_check": signal | {"steps": min(args.signal_check_steps, step)},
        "training_batch_fields": list(BATCH_FIELDS),
        "labels_used_in_training": False,
        "training_set": training_set,
        "checkpoint_selection": "fixed final step",
        "trace": trace,
        "checkpoint": checkpoint["path"] if checkpoint else None,
        "checkpoint_record": checkpoint,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "seconds": round(time.time() - started, 1),
    }
    if args.device.startswith("cuda"):
        payload["gpu_peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    path = atomic_write_json(output_dir / "run.json", payload)
    if run is not None:
        run.summary.update({"final/loss": trace[-1]["loss"] if trace else None, "recipe_sha256": recipe_sha256,
                            "line_in_model_input": payload["line_in_model_input"]["share"]})
        run.finish()
    print(f"[results] line rows inside the crop for {payload['line_in_model_input']['share']:.1%} of training images; "
          f"signal check {signal}", flush=True)
    print(f"[results] Wrote {path}", flush=True)
    return path


if __name__ == "__main__":
    main()
