"""Continue I-JEPA pretraining from the official checkpoint on unlabelled Waterbirds images, with R1.

    python -m cospro.cli.ijepa_continued_pretraining --model ijepa_vith14_in1k --data_folder ~/Datasets \\
        --inv_weight 1.0 --final_test --use_wandb

R1 (context invariance, ``cospro.methods.context_invariance``) adds to the I-JEPA loss a term that keeps
every token outside a random image region unchanged when the region is taken away. ``--inv_mode swap``
replaces it with another image's region; ``--inv_mode drop`` removes its tokens through the attention mask,
so no pasted seam exists to detect. ``--inv_weight 0`` is the control: continued
pretraining with the I-JEPA loss alone, which separates the regularizer from adaptation to the dataset.
The control still measures the invariance loss without gradient, so both arms log the same curves.

Training reads the images of ``--train_split`` (default ``train``) and none of their labels. Before
training (``--eval_start``), every ``--eval_every`` epochs and after the last epoch, the EMA target
encoder is evaluated as in round 2 of the I-JEPA diagnostics: logistic probes trained on ``cb_train``
(biased) and ``ds_train`` (group-balanced) read the mean of all patch tokens, the bird or background
region of the whole image and the bird or background presented alone (CUB masks, evaluation only), plus
the label-free top-10 % border-contrast readout. The headline is the worst-group accuracy of the
biased probe on all patch tokens. Each evaluation also records how spread out the target tokens are
(standard deviation and effective rank of tokens and of image vectors) to detect a partial collapse.

Outputs: ``outputs/seeds/<study>/seed_<NN>/<arm>/<attempt>/run.json`` with the arm
``<model>_r1_w<inv_weight>[_drop][_<teacher>]`` and, unless ``--no-save_checkpoint``, the changed parameters of
the target encoder, context encoder and predictor at
``<scratch>/checkpoints/Spur_SpLiCE/<study>/seed_<NN>/<arm>/<attempt>/continued.pt``. Run the full round-2
diagnostics on it with ``cospro.cli.ijepa_diagnostics_round2 --continued <continued.pt>``.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from cospro.cli.ijepa_diagnostics_round2 import (
    GROUP_NAMES, Probes, encode, isolation_block, load_bird_shares, probe_entry, probe_rows,
)
from cospro.config.settings import wandb_entity
from cospro.data.registry import dataset_class
from cospro.evaluation.protocol import resolve_evaluation_split
from cospro.methods.context_invariance import (
    DEFAULT_MARGIN, MODES, TEACHERS, ContinuedIJEPA, momentum_at, representation_stats, sample_masks,
)
from cospro.methods.partial_finetune import warmup_cosine
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory, scratch_binary_directory

SCHEMA = "ijepa-continued-pretraining-v1"
DATASET = "waterbirds"
TRAIN_SPLITS = ("train", "cb_train")
READOUT = "foreground/border_contrast/0.1"


def pair(text: str) -> tuple[float, float]:
    low, high = (float(value) for value in text.split(","))
    return low, high


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="ijepa_vith14_in1k", choices=IJEPA_MODEL_NAMES)
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty downloads it to scratch.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--cub_root", type=Path, default=None,
                        help="Folder holding CUB 'segmentations/'; default <data_folder>/cub_segmentations.")
    parser.add_argument("--train_split", default="train", choices=TRAIN_SPLITS,
                        help="Images continued pretraining reads; their labels stay unused.")
    parser.add_argument("--final_test", action="store_true", help="Evaluate on test instead of val.")
    # R1
    parser.add_argument("--inv_weight", type=float, default=1.0, help="Weight of the invariance loss; 0 = control.")
    parser.add_argument("--inv_teacher", default="target", choices=TEACHERS,
                        help="Tokens of the original image the swapped image must match.")
    parser.add_argument("--inv_mode", default="swap", choices=MODES,
                        help="swap: paste another image's region; drop: remove the region's tokens (no seam).")
    parser.add_argument("--inv_scale", type=pair, default=(0.2, 0.5),
                        help="Area range of the swapped or dropped block region, as a share of the image.")
    parser.add_argument("--inv_margin", type=int, default=None,
                        help="Patches around the region that the invariance loss leaves free "
                             "(default: 1 for swap, 0 for drop).")
    parser.add_argument("--stats_images", type=int, default=256,
                        help="Evaluation images whose target tokens give the spread statistics.")
    # Optimization
    parser.add_argument("--trainable_blocks", type=int, default=12,
                        help="Last context-encoder blocks that train (of 32); round 1 found mixing in blocks 22-30.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5, help="Peak AdamW learning rate of the encoder blocks.")
    parser.add_argument("--predictor_lr", type=float, default=1e-4, help="Peak AdamW learning rate of the predictor.")
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=float, default=1.0)
    parser.add_argument("--ema", type=pair, default=(0.996, 1.0), help="EMA momentum at the start and the end.")
    parser.add_argument("--crop_scale", type=pair, default=(0.3, 1.0), help="RandomResizedCrop scale, as I-JEPA.")
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    # Evaluation
    parser.add_argument("--eval_every", type=int, default=5, help="Epochs between evaluations; the last always runs.")
    parser.add_argument("--eval_start", action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate the official checkpoint before training.")
    parser.add_argument("--l2", type=float, default=1e-3, help="L2 of the logistic probes.")
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--log_every", type=int, default=20, help="Training steps between W&B loss logs.")
    parser.add_argument("--save_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default="ijepa_r1")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_name", default="CoSpRo")
    parser.add_argument("--entity", default=wandb_entity())
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 2 or args.eval_every < 1:
        parser.error("--epochs and --eval_every must be positive and --batch_size at least 2.")
    if args.inv_weight < 0:
        parser.error("--inv_weight must be non-negative.")
    if args.inv_margin is None:
        args.inv_margin = DEFAULT_MARGIN[args.inv_mode]
    return args


def arm_name(args) -> str:
    mode = "" if args.inv_mode == "swap" else f"_{args.inv_mode}"
    teacher = "" if args.inv_teacher == "target" else f"_{args.inv_teacher}"
    return f"{args.model}_r1_w{args.inv_weight:g}{mode}{teacher}"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def autocast(device: str):
    return torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda"))


class Evaluator:
    """Round-2 isolation probes and the border-contrast readout on the current target encoder."""

    def __init__(self, dataset, train, evaluation, shares: tuple[torch.Tensor, torch.Tensor], args) -> None:
        self.dataset, self.train, self.evaluation = dataset, train, evaluation
        self.share_train, self.share_eval = shares
        self.options = Namespace(batch_size=args.eval_batch_size, num_workers=args.num_workers, device=args.device,
                                 skip_context=True, fraction_list=[0.1])
        self.l2 = args.l2
        count = min(args.stats_images, len(evaluation))
        self.stats_images = torch.stack([evaluation[index][0] for index in range(count)]) if count else None

    @torch.no_grad()
    def spread(self, model: ContinuedIJEPA) -> dict:
        """Spread of the target encoder's tokens on a fixed set of evaluation images."""

        if self.stats_images is None:
            return {}
        tokens = []
        for batch in self.stats_images.split(self.options.batch_size):
            with autocast(self.options.device):
                tokens.append(model.target.patch_tokens(batch.to(self.options.device)).float().cpu())
        return representation_stats(torch.cat(tokens))

    def __call__(self, model: ContinuedIJEPA) -> dict:
        model.eval()
        models = (model.target, model.context, model.predictor)
        train = encode(models, self.train, self.share_train, self.options)  # encode runs without gradients
        evaluation = encode(models, self.evaluation, self.share_eval, self.options)
        spread = self.spread(model)
        model.train()
        evaluation["a"] = evaluation["metadata"][:, 0]
        groups = evaluation["metadata"][:, 0] + 2 * evaluation["metadata"][:, 1]
        probes = Probes(self.l2, groups, GROUP_NAMES[DATASET])
        rows = probe_rows(self.dataset, self.train, train)
        isolation = isolation_block(train, evaluation, rows, probes, self.options)["target"]
        readout = probe_entry(train, evaluation, READOUT, rows, probes)
        return {"isolation": isolation, "border_contrast_top10": readout, "representation": spread,
                "headline": headline(isolation, readout) | spread}


def headline(isolation: dict, readout: dict) -> dict:
    """The numbers the report tracks, flat for W&B."""

    def wga(entry: dict, split: str) -> float:
        return entry[split]["worst_group_accuracy"]

    full = isolation["full/all"]
    return {
        "worst_group_accuracy": wga(full, "cb_train"),
        "worst_group_accuracy_balanced": wga(full, "ds_train"),
        "accuracy": full["cb_train"]["accuracy"],
        "accuracy_balanced": full["ds_train"]["accuracy"],
        "bird_region_wga": wga(isolation["full/bird_region"], "cb_train"),
        "bird_alone_wga": wga(isolation["bird_input"], "cb_train"),
        "border_contrast_wga": wga(readout, "cb_train"),
        "border_contrast_wga_balanced": wga(readout, "ds_train"),
        "class_from_background": isolation["full/background_region"]["class_decodable"],
        "class_from_background_alone": isolation["background_input"]["class_decodable"],
        "background_from_bird": isolation["full/bird_region"]["background_decodable"],
        "background_from_bird_alone": isolation["bird_input"]["background_decodable"],
    }


def parameter_groups(model: ContinuedIJEPA, args) -> list[dict]:
    """AdamW groups: matrices with decay, biases and norms without; the predictor at its own rate."""

    groups = []
    for modules, lr in ((model.trainable_modules(model.context), args.lr), ([model.predictor], args.predictor_lr)):
        parameters = [parameter for module in modules for parameter in module.parameters() if parameter.requires_grad]
        groups.append({"params": [p for p in parameters if p.ndim >= 2], "lr": lr, "weight_decay": args.weight_decay})
        groups.append({"params": [p for p in parameters if p.ndim < 2], "lr": lr, "weight_decay": 0.0})
    groups = [group for group in groups if group["params"]]
    for group in groups:
        group["base_lr"] = group["lr"]
    return groups


def train_epoch(model: ContinuedIJEPA, loader, optimizer, scaler, schedule, generator, step: int, total_steps: int,
                run, args) -> tuple[dict, int]:
    model.train()
    sums = {"loss": 0.0, "ijepa_loss": 0.0, "inv_loss": 0.0, "inv_share": 0.0}
    batches = 0
    for images, _, _ in loader:  # labels and metadata stay unused
        images = images.to(args.device, non_blocking=True)
        factor = schedule(step)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        masks = sample_masks(len(images), model.grid, generator, args.inv_scale)
        partner = torch.roll(torch.arange(len(images)), 1)
        with autocast(args.device):
            target_tokens = model.target_tokens(images)
            ijepa = model.ijepa_loss(images, masks, target_tokens)
            if args.inv_weight > 0:
                inv, share = model.r1_loss(images, masks["region"], partner, args.inv_margin, args.inv_teacher,
                                           target_tokens, mode=args.inv_mode)
                loss = ijepa + args.inv_weight * inv
            else:
                with torch.no_grad():
                    inv, share = model.r1_loss(images, masks["region"], partner, args.inv_margin, args.inv_teacher,
                                               target_tokens, mode=args.inv_mode)
                loss = ijepa
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: I-JEPA {float(ijepa)}, invariance {float(inv)}")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        momentum = momentum_at(step, total_steps, *args.ema)
        model.update_target(momentum)
        step += 1
        values = {"loss": float(loss), "ijepa_loss": float(ijepa), "inv_loss": float(inv), "inv_share": share}
        for key, value in values.items():
            sums[key] += value
        batches += 1
        if run is not None and step % args.log_every == 0:
            run.log({f"train/{key}": value for key, value in values.items()}
                    | {"train/lr_factor": factor, "train/ema": momentum}, step=step)
    return {key: round(value / max(1, batches), 5) for key, value in sums.items()}, step


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    seed_everything(args.seed)
    arm = arm_name(args)
    output_dir = run_directory(args.seed, args.study, arm, args.attempt_id)
    identity = {"study": args.study, "seed": args.seed, "arm": arm, "attempt_id": args.attempt_id}
    print(f"[results] Run JSON: {output_dir / 'run.json'}", flush=True)

    adapter_class = dataset_class(DATASET)
    dataset = adapter_class(str(args.data_folder))
    normalize = transforms.Normalize(mean=adapter_class.mean, std=adapter_class.std)
    spec = IJEPA_SPECS[args.model]
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(spec.image_size, scale=args.crop_scale),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((spec.image_size, spec.image_size)),
        transforms.ToTensor(),
        normalize,
    ])
    images = dataset.get_subset(args.train_split, transform=train_transform)
    eval_split = resolve_evaluation_split(None, args.final_test)
    probe_train = dataset.get_subset("train", transform=eval_transform)
    evaluation = dataset.get_subset(eval_split, transform=eval_transform)
    grid = spec.image_size // spec.patch_size
    shares = load_bird_shares(args.cub_root, args.data_folder, dataset, [probe_train, evaluation], spec.image_size, grid)
    evaluator = Evaluator(dataset, probe_train, evaluation, tuple(shares), args)

    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(images, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(args.seed), num_workers=args.num_workers,
                        pin_memory=args.device.startswith("cuda"))
    model = ContinuedIJEPA(*build_ijepa_world_model(args.model, args.ckpt), trainable_blocks=args.trainable_blocks,
                           gradient_checkpointing=args.gradient_checkpointing).to(args.device)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"[INFO] {arm}: {trainable / 1e6:.1f}M trainable parameters; {len(images)} {args.train_split} images; "
          f"evaluation on {len(evaluation)} {eval_split} images", flush=True)
    optimizer = torch.optim.AdamW(parameter_groups(model, args))
    scaler = torch.amp.GradScaler("cuda", enabled=args.device.startswith("cuda"))
    total_steps = args.epochs * len(loader)
    warmup_steps = int(round(args.warmup_epochs * len(loader)))
    schedule = lambda step: warmup_cosine(step, total_steps, warmup_steps)  # noqa: E731

    run = None
    if args.use_wandb:
        import wandb

        run = wandb.init(project=args.wandb_name, entity=args.entity,
                         config={key: value for key, value in vars(args).items() if key != "entity"} | {"arm": arm},
                         name=f"{arm}_tb{args.trainable_blocks}_e{args.epochs}_lr{args.lr:g}_S{args.seed}",
                         tags=["ijepa_r1", "continued_pretraining", eval_split])

    history: list[dict] = []
    evaluations: list[dict] = []
    started = time.time()

    def evaluate(epoch: int, step: int) -> None:
        began = time.time()
        result = evaluator(model)
        result.update(epoch=epoch, step=step, seconds=round(time.time() - began))
        evaluations.append(result)
        top = result["headline"]
        print(f"[eval epoch {epoch}] {eval_split} WGA biased {top['worst_group_accuracy']} balanced "
              f"{top['worst_group_accuracy_balanced']} | bird alone {top['bird_alone_wga']} | border contrast "
              f"{top['border_contrast_wga']} | class from background {top['class_from_background']} "
              f"(alone {top['class_from_background_alone']}) | {result['seconds']} s", flush=True)
        if run is not None:
            run.log({f"{eval_split}/{key}": value for key, value in top.items()} | {"epoch": epoch}, step=step)

    step = 0
    if args.eval_start:
        evaluate(0, step)
    for epoch in range(1, args.epochs + 1):
        stats, step = train_epoch(model, loader, optimizer, scaler, schedule, generator, step, total_steps, run, args)
        history.append({"epoch": epoch, "train": stats})
        print(f"[epoch {epoch}/{args.epochs}] loss {stats['loss']:.4f} I-JEPA {stats['ijepa_loss']:.4f} "
              f"invariance {stats['inv_loss']:.4f} ({100 * stats['inv_share']:.0f}% of patches) "
              f"| {time.time() - started:.0f} s", flush=True)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            evaluate(epoch, step)

    checkpoint_path = None
    if args.save_checkpoint:
        checkpoint_path = scratch_binary_directory("checkpoints", identity) / "continued.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": args.model, "arm": arm, "attempt_id": args.attempt_id,
                    "trainable_blocks": args.trainable_blocks, "inv_weight": args.inv_weight,
                    "inv_teacher": args.inv_teacher, "inv_mode": args.inv_mode, "epochs": args.epochs,
                    "state": model.trained_state()},
                   checkpoint_path)
        print(f"[INFO] Saved continued parameters to {checkpoint_path}", flush=True)

    final = evaluations[-1]
    start = evaluations[0] if args.eval_start else None
    payload = {
        "schema": SCHEMA,
        "config": {key: value for key, value in vars(args).items() if key not in ("entity", "cub_root")},
        "arm": arm,
        "eval_split": eval_split,
        "train_images": len(images),
        "trainable_parameters": trainable,
        "history": history,
        "evaluations": evaluations,
        "start": start["headline"] if start else None,
        "final": final["headline"],
        "worst_group_accuracy": {"biased_probe": final["headline"]["worst_group_accuracy"],
                                 "balanced_probe": final["headline"]["worst_group_accuracy_balanced"]},
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "seconds": round(time.time() - started, 1),
    }
    path = atomic_write_json(output_dir / "run.json", payload)
    if run is not None:
        run.summary.update({f"final/{key}": value for key, value in final["headline"].items()})
        run.summary.update({"worst_group_accuracy": final["headline"]["worst_group_accuracy"],
                            "worst_group_accuracy_balanced": final["headline"]["worst_group_accuracy_balanced"]})
        if start:
            run.summary.update({f"start/{key}": value for key, value in start["headline"].items()})
        run.finish()
    for key, value in final["headline"].items():
        before = f" (start {start['headline'][key]})" if start else ""
        print(f"[results] {key}: {value}{before}", flush=True)
    print(f"[results] Wrote {path}", flush=True)
    return path


if __name__ == "__main__":
    main()
