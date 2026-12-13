"""Continue I-JEPA pretraining with the cross-context objective (``cospro.methods.cross_context``).

    python -m cospro.cli.ijepa_cross_context --arm plain --dataset waterbirds --data_folder ~/Datasets
    python -m cospro.cli.ijepa_cross_context --arm edit  --dataset waterbirds --data_folder ~/Datasets
    python -m cospro.cli.ijepa_cross_context --arm cross --cross_alpha 0.5 --dataset waterbirds ...

Arms with the same ``--seed`` are matched: the same data order, crops, I-JEPA masks and, for ``edit`` and
``cross``, the same selected blocks, rectangles, donors and fallbacks. ``edit`` vs ``plain`` measures the
augmentation; ``cross`` vs ``edit`` measures the cross-context loss.

Training is self-supervised end to end. The loader yields images and their sample positions only (for
donor receipts); labels, groups and metadata never reach the training step, and the run has no labeled
evaluation, model selection or early stopping. The official ``train`` split is read as it is, without
rebalancing. The training continues from the official checkpoint with the settings of
``cospro.cli.ijepa_continued_pretraining`` (last 12 context-encoder blocks and the predictor train, EMA
target encoder) and keeps the fixed final epoch. Label-free token spread on a fixed sample of training
images is recorded before and after training.

Outputs: ``outputs/seeds/<study>/seed_<NN>/<arm>/<attempt>/run.json`` and the changed parameters at
``<scratch>/checkpoints/Spur_SpLiCE/<study>/seed_<NN>/<arm>/<attempt>/continued.pt``, the format
``cospro.cli.ijepa_mean_probe`` reads. Neither file is ever overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from cospro.cli.ijepa_continued_pretraining import autocast, pair, parameter_groups, seed_everything
from cospro.config.settings import wandb_entity
from cospro.data.registry import canonical_dataset_name, dataset_class
from cospro.methods.context_invariance import ContinuedIJEPA, momentum_at, representation_stats
from cospro.methods.cross_context import (
    EDIT_ASPECT, EDIT_SCALE, EDIT_TRIES, MIN_EDIT_SHARE, MIN_RING, apply_edit, cross_context_loss, jepa_masks,
    plan_edits,
)
from cospro.methods.partial_finetune import warmup_cosine
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory, scratch_binary_directory

SCHEMA = "ijepa-cross-context-v1"
ARMS = ("plain", "edit", "cross")
#: Offsets of the per-purpose generators from --seed. Masks use the seed itself.
EDIT_SEED_OFFSET, STATS_SEED = 1, 0


class ImagesOnly(Dataset):
    """The images of a split and their positions in it; labels and metadata are never read."""

    def __init__(self, subset, transform) -> None:
        self.dataset, self.indices, self.transform = subset.dataset, subset.indices, transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        return self.transform(self.dataset.get_input(int(self.indices[position]))), position


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--cross_alpha", type=float, default=0.5,
                        help="cross arm: weight of the original-view target on the selected block.")
    parser.add_argument("--dataset", default="waterbirds", help="Any registered dataset; its train split is read.")
    parser.add_argument("--model", default="ijepa_vith14_in1k", choices=IJEPA_MODEL_NAMES)
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty downloads it to scratch.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    # Edit geometry (patch coordinates and randomness only)
    parser.add_argument("--edit_scale", type=pair, default=EDIT_SCALE, help="Area range of the edit rectangle.")
    parser.add_argument("--edit_aspect", type=pair, default=EDIT_ASPECT, help="Aspect range of the rectangle.")
    parser.add_argument("--edit_tries", type=int, default=EDIT_TRIES,
                        help="Rectangles tried before the largest clipped one is used.")
    parser.add_argument("--min_edit_share", type=float, default=MIN_EDIT_SHARE,
                        help="Gate: least share of image patches the edit must replace.")
    parser.add_argument("--min_ring", type=int, default=MIN_RING,
                        help="Gate: least ring patches around the selected block visible to the student.")
    # Optimization: the settings of the earlier continued-pretraining runs
    parser.add_argument("--trainable_blocks", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--predictor_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=float, default=1.0)
    parser.add_argument("--ema", type=pair, default=(0.996, 1.0))
    parser.add_argument("--crop_scale", type=pair, default=(0.3, 1.0))
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_steps", type=int, default=0,
                        help="Stop after this many steps (smoke tests); 0 trains every epoch.")
    parser.add_argument("--stats_images", type=int, default=256,
                        help="Training images whose token spread is recorded before and after training.")
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--receipt_steps", type=int, default=3, help="First steps whose masks and edits are hashed.")
    parser.add_argument("--save_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default="ijepa_cross_context")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_name", default="CoSpRo")
    parser.add_argument("--entity", default=wandb_entity())
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 2 or args.max_steps < 0:
        parser.error("--epochs must be positive, --batch_size at least 2 and --max_steps non-negative.")
    if not 0 <= args.cross_alpha <= 1:
        parser.error("--cross_alpha must lie in [0, 1].")
    args.dataset = canonical_dataset_name(args.dataset)
    return args


def arm_name(args) -> str:
    suffix = f"_a{args.cross_alpha:g}" if args.arm == "cross" else ""
    return f"{args.model}_{args.dataset}_{args.arm}{suffix}"


def digest(*tensors: torch.Tensor) -> str:
    hasher = hashlib.sha256()
    for tensor in tensors:
        hasher.update(tensor.detach().to(torch.int64).cpu().numpy().tobytes())
    return hasher.hexdigest()[:16]


def train_step(model: ContinuedIJEPA, images: torch.Tensor, positions: torch.Tensor, mask_generator: torch.Generator,
               edit_generator: torch.Generator, args, receipts: list | None = None
               ) -> tuple[torch.Tensor, dict[str, float]]:
    """Loss and logs of one batch of images. ``positions`` only identify donors in the receipts."""

    batch = len(images)
    masks = jepa_masks(batch, model.grid, mask_generator)
    logs: dict[str, float] = {}
    plan = None
    original_tokens = None
    student = images
    if args.arm in ("edit", "cross"):
        plan = plan_edits(masks, model.grid, edit_generator, scale=args.edit_scale, aspect=args.edit_aspect,
                          tries=args.edit_tries, min_edit_share=args.min_edit_share, min_ring=args.min_ring)
        student = apply_edit(images, plan, model.patch_size)
        logs.update(plan.summary())
        logs["edit_visible_share"] = float((plan.edited & masks["context"]).float().sum(dim=1).mean()
                                           / plan.edited.shape[1])
        logs["eligible_target_patches"] = float(
            sum(int(masks["targets"][plan.selected[row], row].sum()) for row in range(batch) if plan.eligible[row]))
    target_tokens = model.target_tokens(student)
    if args.arm == "cross" and args.cross_alpha > 0:
        original_tokens = model.target_tokens(images)
    loss, parts = cross_context_loss(model, student, masks, target_tokens, original_tokens, plan,
                                     args.cross_alpha if args.arm == "cross" else 0.0)
    logs.update(parts)
    logs["loss"] = float(loss)
    if receipts is not None and len(receipts) < args.receipt_steps:
        entry = {"positions": digest(positions), "masks": digest(masks["targets"], masks["context"])}
        if plan is not None:
            entry.update(edits=digest(plan.selected, plan.edited, plan.donors, plan.eligible),
                         donors=positions[plan.donors.to(positions.device)].tolist(),
                         fallbacks=plan.reasons)
        receipts.append(entry)
    return loss, logs


@torch.no_grad()
def token_spread(model: ContinuedIJEPA, images: torch.Tensor, args) -> dict:
    tokens = []
    for batch in images.split(32):
        with autocast(args.device):
            tokens.append(model.target.patch_tokens(batch.to(args.device)).float().cpu())
    return representation_stats(torch.cat(tokens))


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    seed_everything(args.seed)
    arm = arm_name(args)
    identity = {"study": args.study, "seed": args.seed, "arm": arm, "attempt_id": args.attempt_id}
    output_dir = run_directory(args.seed, args.study, arm, args.attempt_id)
    if (output_dir / "run.json").exists():
        raise FileExistsError(f"{output_dir / 'run.json'} exists; choose another --attempt_id.")
    checkpoint_path = scratch_binary_directory("checkpoints", identity) / "continued.pt"
    if args.save_checkpoint and checkpoint_path.exists():
        raise FileExistsError(f"{checkpoint_path} exists; choose another --attempt_id.")
    print(f"[results] Run JSON: {output_dir / 'run.json'}", flush=True)

    adapter_class = dataset_class(args.dataset)
    dataset = adapter_class(str(args.data_folder))
    spec = IJEPA_SPECS[args.model]
    normalize = transforms.Normalize(mean=adapter_class.mean, std=adapter_class.std)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(spec.image_size, scale=args.crop_scale),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    plain_transform = transforms.Compose([
        transforms.Resize((spec.image_size, spec.image_size)), transforms.ToTensor(), normalize])
    split = dataset.get_subset("train")
    images = ImagesOnly(split, train_transform)
    stats_set = ImagesOnly(split, plain_transform)
    order = torch.randperm(len(stats_set), generator=torch.Generator().manual_seed(STATS_SEED))
    stats_images = torch.stack([stats_set[int(i)][0] for i in order[:args.stats_images]])

    # One generator per purpose: loader order and crops, I-JEPA masks, edits.
    loader = DataLoader(images, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(args.seed), num_workers=args.num_workers,
                        pin_memory=args.device.startswith("cuda"))
    mask_generator = torch.Generator().manual_seed(args.seed)
    edit_generator = torch.Generator().manual_seed(args.seed + EDIT_SEED_OFFSET)
    model = ContinuedIJEPA(*build_ijepa_world_model(args.model, args.ckpt), trainable_blocks=args.trainable_blocks,
                           gradient_checkpointing=args.gradient_checkpointing).to(args.device)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"[INFO] {arm}: {trainable / 1e6:.1f}M trainable parameters; {len(images)} {args.dataset} train images; "
          "no labels or labeled evaluation in this run", flush=True)
    optimizer = torch.optim.AdamW(parameter_groups(model, args))
    scaler = torch.amp.GradScaler("cuda", enabled=args.device.startswith("cuda"))
    total_steps = args.epochs * len(loader)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = min(int(round(args.warmup_epochs * len(loader))), max(1, total_steps // 2))
    spread_start = token_spread(model, stats_images, args)

    run = None
    if args.use_wandb:
        import wandb

        run = wandb.init(project=args.wandb_name, entity=args.entity,
                         config={key: value for key, value in vars(args).items() if key != "entity"} | {"arm": arm},
                         name=f"{arm}_e{args.epochs}_S{args.seed}",
                         tags=["ijepa_cross_context", args.study, args.dataset, "label_free"])

    history, receipts = [], []
    step, started = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums: dict[str, float] = {}
        batches = 0
        for batch_images, positions in loader:
            if args.max_steps and step >= args.max_steps:
                break
            batch_images = batch_images.to(args.device, non_blocking=True)
            factor = warmup_cosine(step, total_steps, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
            with autocast(args.device):
                loss, values = train_step(model, batch_images, positions, mask_generator, edit_generator, args,
                                          receipts)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}: {values}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            momentum = momentum_at(step, total_steps, *args.ema)
            model.update_target(momentum)
            step += 1
            batches += 1
            for key, value in values.items():
                sums[key] = sums.get(key, 0.0) + value
            if run is not None and step % args.log_every == 0:
                run.log({f"train/{key}": value for key, value in values.items()}
                        | {"train/lr_factor": factor, "train/ema": momentum}, step=step)
        if not batches:
            break
        stats = {key: round(value / batches, 5) for key, value in sums.items()}
        stats["cross_patches"] = round(sums.get("cross_patches", 0.0), 1)  # total over the epoch
        history.append({"epoch": epoch, "steps": batches, "train": stats})
        print(f"[epoch {epoch}/{args.epochs}] " + " ".join(f"{key} {value:.4g}" for key, value in stats.items())
              + f" | {time.time() - started:.0f} s", flush=True)
        if run is not None:
            run.log({f"epoch/{key}": value for key, value in stats.items()} | {"epoch": epoch}, step=step)

    spread_end = token_spread(model, stats_images, args)
    checkpoint = None
    if args.save_checkpoint:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": args.model, "arm": arm, "attempt_id": args.attempt_id, "dataset": args.dataset,
                    "trainable_blocks": args.trainable_blocks, "epochs": args.epochs, "steps": step,
                    "cross_alpha": args.cross_alpha if args.arm == "cross" else 0.0,
                    "state": model.trained_state()}, checkpoint_path)
        checkpoint = {"kind": "continued_parameters", "stage": "final", "epoch": len(history), "steps": step,
                      "path": str(checkpoint_path), "bytes": checkpoint_path.stat().st_size,
                      "sha256": file_sha256(checkpoint_path), "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                            time.gmtime()),
                      "retention": "retained"}
        print(f"[results] Saved checkpoint {checkpoint_path} ({checkpoint['bytes'] / 1e9:.2f} GB, "
              f"sha256 {checkpoint['sha256'][:16]})", flush=True)

    payload = {
        "schema": SCHEMA,
        "arm": arm,
        "config": {key: value for key, value in vars(args).items() if key != "entity"},
        "dataset": args.dataset,
        "train_images": len(images),
        "steps": step,
        "trainable_parameters": trainable,
        "history": history,
        "token_spread": {"start": spread_start, "end": spread_end},
        "receipts": {"first_steps": receipts, "edit_seed_offset": EDIT_SEED_OFFSET, "stats_seed": STATS_SEED},
        "checkpoint": checkpoint["path"] if checkpoint else None,
        "checkpoint_record": checkpoint,
        "labels_used": False,
        "seconds": round(time.time() - started, 1),
    }
    path = atomic_write_json(output_dir / "run.json", payload)
    if run is not None:
        run.summary.update({f"final/{key}": value for key, value in (history[-1]["train"] if history else {}).items()})
        run.summary.update({f"spread/{key}": value for key, value in spread_end.items()})
        run.finish()
    print(f"[results] Token spread start {spread_start} end {spread_end}", flush=True)
    print(f"[results] Wrote {path}", flush=True)
    return path


if __name__ == "__main__":
    main()
