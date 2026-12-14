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

Structural pilot options (``plain`` arm only, off by default; see ``cospro.cli.ijepa_structural_pilot``):

``--block_aux centered``    idea 2, the block-relative auxiliary (``cospro.methods.block_relative``) on the
                            same predictions and targets, weight ``--block_aux_weight``.
``--block_aux uncentered``  its control: ordinary block supervision whose weight is calibrated on
                            unlabeled batches to the centred term's gradient scale.
``--drift_basis <pt>``      idea 3, the projected drift penalty in the frozen basis of the idea-3 gate
                            (``--drift_basis_kind selected``) or in a Haar-random basis of the same rank
                            (``random``, the matched control). The JEPA loss stays on clean images.

Both need ``--structural_gate`` pointing at a passed gate of the same idea. Their randomness comes from
generators of their own, so data order, crops and masks stay those of ``plain`` with the same seed.

Outputs: ``outputs/seeds/<study>/seed_<NN>/<arm>/<attempt>/run.json`` and the changed parameters at
``<scratch>/checkpoints/Spur_SpLiCE/<study>/seed_<NN>/<arm>/<attempt>/continued.pt``, the format
``cospro.cli.ijepa_mean_probe`` reads. Neither file is ever overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import time
from dataclasses import dataclass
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
from cospro.methods.block_relative import MODES as BLOCK_AUX_MODES
from cospro.methods.block_relative import calibrate_control_weight
from cospro.methods.drift_subspace import (
    RANDOM_BASIS_SEED, Panel, haar_basis, layer_normed, pair_geometry, panel_deltas, paste, placements,
    projected_drift_penalty,
)
from cospro.methods.object_aware import derangement
from cospro.methods.partial_finetune import warmup_cosine
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory, scratch_binary_directory

SCHEMA = "ijepa-cross-context-v1"
ARMS = ("plain", "edit", "cross")
#: Offsets of the per-purpose generators from --seed. Masks use the seed itself.
EDIT_SEED_OFFSET, STATS_SEED = 1, 0
#: Generators of the structural options, apart from the masks (seed), edits (+1) and loader (seed).
DRIFT_SEED_OFFSET, CALIBRATION_SEED_OFFSET = 3, 4
#: A gate that did not pass may run training only as a smoke test of at most this many steps, unsaved.
SMOKE_MAX_STEPS = 200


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
    # Structural pilot (plain arm only; off by default)
    parser.add_argument("--block_aux", default="none", choices=BLOCK_AUX_MODES,
                        help="Idea 2: block-relative auxiliary (centered) or its uncentred control.")
    parser.add_argument("--block_aux_weight", type=float, default=0.0,
                        help="Fixed weight of the centred term; the uncentred control matches its gradient scale.")
    parser.add_argument("--calibration_batches", type=int, default=8,
                        help="Unlabeled training batches that calibrate the uncentred control's weight.")
    parser.add_argument("--drift_basis", default="", help="Idea 3: drift_basis.pt written by the idea-3 gate.")
    parser.add_argument("--drift_basis_kind", default="selected", choices=("selected", "random"))
    parser.add_argument("--drift_weight", type=float, default=0.0, help="Fixed weight of the projected drift term.")
    parser.add_argument("--drift_batch", type=int, default=8, help="Images of each batch in the drift branch.")
    parser.add_argument("--drift_eval_every", type=int, default=300, help="Steps between held-out drift checks.")
    parser.add_argument("--drift_eval_images", type=int, default=32, help="Held-out verify pairs per drift check.")
    parser.add_argument("--structural_gate", default="", help="gate.json of the idea this run belongs to.")
    parser.add_argument("--gate_override", default="", choices=("", "smoke", "full"),
                        help="smoke: an unsaved bounded smoke test; full: the full run of MODE=full after a valid "
                             "negative or inconclusive gate. Neither accepts an invalid gate.")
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
    if args.block_aux != "none" and args.drift_basis:
        parser.error("one structural idea per run: --block_aux or --drift_basis.")
    if (args.block_aux != "none" or args.drift_basis) and args.arm != "plain":
        parser.error("the structural options train the plain arm on unedited JEPA inputs.")
    if args.block_aux != "none" and args.block_aux_weight <= 0:
        parser.error("--block_aux needs a positive --block_aux_weight.")
    if args.drift_basis and (args.drift_weight <= 0 or args.drift_batch < 1):
        parser.error("--drift_basis needs a positive --drift_weight and --drift_batch.")
    args.dataset = canonical_dataset_name(args.dataset)
    return args


def structural_idea(args) -> int | None:
    if getattr(args, "block_aux", "none") != "none":
        return 2
    if getattr(args, "drift_basis", ""):
        return 3
    return None


def arm_name(args) -> str:
    suffix = f"_a{args.cross_alpha:g}" if args.arm == "cross" else ""
    idea = structural_idea(args)
    if idea == 2:
        suffix += f"_br{'c' if args.block_aux == 'centered' else 'u'}{args.block_aux_weight:g}"
    elif idea == 3:
        suffix += f"_dp{'s' if args.drift_basis_kind == 'selected' else 'r'}{args.drift_weight:g}"
    return f"{args.model}_{args.dataset}_{args.arm}{suffix}"


@dataclass
class DriftState:
    """The frozen basis of the idea-3 auxiliary and the generator of its edits."""

    basis: torch.Tensor          # [dim, rank] the penalty projects on
    selected: torch.Tensor       # [dim, rank] the gate's basis, for logging when training the control
    generator: torch.Generator
    geometry: dict
    candidates: torch.Tensor


def drift_step(model: ContinuedIJEPA, images: torch.Tensor, drift: DriftState, args
               ) -> tuple[torch.Tensor, dict[str, float], str]:
    """Idea 3 auxiliary: far edits of the first ``drift_batch`` images, penalized in the fixed basis.

    Clean full-image online tokens are computed without gradient; the edited tokens carry it. Every draw
    comes from ``drift.generator``, so the selected and random-basis runs see identical edits.
    """

    count = min(args.drift_batch, len(images))
    donors = derangement(len(images), drift.generator)[:count]
    rows, chosen, far, skipped = [], [], [], 0
    for row in range(count):
        geometry, _ = pair_geometry(model.grid, drift.generator, drift.geometry["block_scale"],
                                    drift.geometry["edit_shape"], drift.geometry["far_gap"], drift.candidates)
        if geometry is None:
            skipped += 1
            continue
        rows.append(row)
        chosen.append(geometry["chosen"])
        far.append(geometry["far"])
    if not rows:
        return images.new_zeros((), dtype=torch.float32), {"drift_images": 0.0, "drift_skipped": float(skipped)}, ""
    index = torch.tensor(rows)
    positions, region = torch.stack(chosen), torch.stack(far)
    device_index = index.to(images.device)
    hosts = images[device_index]
    edited = paste(hosts, images[donors[index].to(images.device)], region.to(images.device), model.patch_size)
    with torch.no_grad():
        clean = layer_normed(model.context_tokens(hosts))
    student = layer_normed(model.context_tokens(edited))
    penalty, logs = projected_drift_penalty(student, clean, positions, drift.basis)
    logs.update(drift_images=float(len(rows)), drift_skipped=float(skipped))
    return penalty, logs, digest(index, donors[index], positions, region)


def digest(*tensors: torch.Tensor) -> str:
    hasher = hashlib.sha256()
    for tensor in tensors:
        hasher.update(tensor.detach().to(torch.int64).cpu().numpy().tobytes())
    return hasher.hexdigest()[:16]


def train_step(model: ContinuedIJEPA, images: torch.Tensor, positions: torch.Tensor, mask_generator: torch.Generator,
               edit_generator: torch.Generator, args, receipts: list | None = None, drift: DriftState | None = None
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
    block_aux = getattr(args, "block_aux", "none")
    loss, parts = cross_context_loss(model, student, masks, target_tokens, original_tokens, plan,
                                     args.cross_alpha if args.arm == "cross" else 0.0, block_aux=block_aux,
                                     block_aux_weight=effective_block_weight(args) if block_aux != "none" else 0.0)
    logs.update(parts)
    drift_receipt = None
    if drift is not None:
        penalty, drift_logs, drift_receipt = drift_step(model, images, drift, args)
        logs.update(drift_logs)
        logs["main_loss"] = float(loss)
        logs["drift_weight"] = args.drift_weight
        logs["drift_weighted"] = float(args.drift_weight * penalty)
        loss = loss + args.drift_weight * penalty
    logs["loss"] = float(loss)
    if receipts is not None and len(receipts) < args.receipt_steps:
        entry = {"positions": digest(positions), "masks": digest(masks["targets"], masks["context"])}
        if plan is not None:
            entry.update(edits=digest(plan.selected, plan.edited, plan.donors, plan.eligible),
                         donors=positions[plan.donors.to(positions.device)].tolist(),
                         fallbacks=plan.reasons)
        if drift_receipt is not None:
            entry["drift_edits"] = drift_receipt
        receipts.append(entry)
    return loss, logs


def effective_block_weight(args) -> float:
    """The weight the block-relative term enters with: fixed, or the calibrated control weight."""

    if args.block_aux == "uncentered":
        calibrated = getattr(args, "block_aux_control_weight", None)
        if calibrated is None:
            raise RuntimeError("the uncentred control needs its calibrated weight (calibrate_control_weight)")
        return calibrated
    return args.block_aux_weight


def check_structural_gate(args, idea: int) -> dict:
    """Checkpoint guard of a structural run: which gate of the same idea allows it.

    A passed gate allows any run. A valid failed (negative or inconclusive) gate allows only an unsaved
    smoke test of at most ``SMOKE_MAX_STEPS`` steps (``--gate_override smoke``) or the full run of
    MODE=full (``--gate_override full``), and the record says so. An invalid or missing gate, or a gate
    of the other idea, allows nothing.
    """

    from cospro.cli.ijepa_structural_gate import gate_status

    path = Path(args.structural_gate) if args.structural_gate else None
    status, reason = gate_status(path, idea) if path else ("invalid", "no --structural_gate given")
    smoke = (args.gate_override == "smoke" and not args.save_checkpoint and 0 < args.max_steps <= SMOKE_MAX_STEPS)
    full = args.gate_override == "full" and args.save_checkpoint and not args.max_steps
    allowed = status == "passed" or (status == "failed" and (smoke or full))
    if not allowed:
        raise RuntimeError(f"idea {idea}: {reason}; training refused (an invalid gate allows nothing; a failed "
                           f"gate allows --gate_override smoke with --no-save_checkpoint and 1..{SMOKE_MAX_STEPS} "
                           "--max_steps, or --gate_override full for the complete saved run).")
    passed = status == "passed"
    record = json.loads(path.read_text(encoding="utf-8"))
    info = {"idea": idea, "gate": str(path), "gate_sha256": file_sha256(path), "gate_status": status,
            "passed": passed, "reason": reason, "override": None if passed else args.gate_override}
    if idea == 3:
        basis_record = ((record.get("result") or {}).get("basis") or {})
        if not basis_record or Path(basis_record.get("path", "")).resolve() != Path(args.drift_basis).resolve():
            raise RuntimeError(f"--drift_basis {args.drift_basis} is not the basis of gate {path}")
        actual = file_sha256(Path(args.drift_basis))
        if actual != basis_record.get("sha256"):
            raise RuntimeError(f"{args.drift_basis}: SHA-256 {actual[:16]} differs from the gate's record")
        info["basis_sha256"] = actual
    return info


def load_drift_state(args, init_fingerprint: str, grid: int, embed_dim: int) -> tuple[DriftState, dict, dict]:
    """The frozen basis, checked against the model training starts from and its held-out panel."""

    saved = torch.load(args.drift_basis, map_location="cpu", weights_only=True)
    expected = saved["fingerprints"].get("official_init_context")
    if expected != init_fingerprint:
        raise RuntimeError("the drift basis was fitted on another initialization than this run's context encoder")
    selected = saved["basis"].float()
    if selected.shape[0] != embed_dim or saved["geometry"]["grid"] != grid:
        raise RuntimeError(f"basis {tuple(selected.shape)} / grid {saved['geometry']['grid']} does not fit the model")
    random_seed = RANDOM_BASIS_SEED
    basis = selected if args.drift_basis_kind == "selected" else haar_basis(*selected.shape, random_seed)
    geometry = {"block_scale": tuple(saved["geometry"]["block_scale"]),
                "edit_shape": tuple(saved["geometry"]["edit_shape"]), "far_gap": int(saved["geometry"]["far_gap"])}
    state = DriftState(basis.to(args.device), selected.to(args.device),
                       torch.Generator().manual_seed(args.seed + DRIFT_SEED_OFFSET), geometry,
                       placements(grid, *geometry["edit_shape"]))
    panel = saved["verify_panel"]
    info = {"basis": args.drift_basis, "kind": args.drift_basis_kind, "rank": int(basis.shape[1]),
            "dim": int(basis.shape[0]), "random_seed": random_seed if args.drift_basis_kind == "random" else None,
            "normalization": saved["normalization"], "feature_branch": saved["feature_branch"],
            "fit_model": saved["fit_model"], "init_fingerprint": init_fingerprint, "geometry": saved["geometry"],
            "seed_offset": DRIFT_SEED_OFFSET}
    return state, panel, info


@torch.no_grad()
def drift_evaluation(model: ContinuedIJEPA, eval_set: dict, drift: DriftState, args) -> dict:
    """Held-out near and far drift of the current online encoder in the training and the selected basis."""

    from cospro.methods.structural_gates import subspace_statistics

    def tokens(images):
        with autocast(args.device):
            return model.context_tokens(images)

    deltas = panel_deltas(tokens, eval_set["hosts"], eval_set["donors"], eval_set["panel"], model.patch_size,
                          16, args.device)
    result = {"train_basis": subspace_statistics(deltas, drift.basis.cpu(), with_ci=False)}
    if args.drift_basis_kind != "selected":
        result["selected_basis"] = subspace_statistics(deltas, drift.selected.cpu(), with_ci=False)
    return result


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
    idea = structural_idea(args)
    structural = check_structural_gate(args, idea) if idea else None
    world = build_ijepa_world_model(args.model, args.ckpt)
    init_fingerprint = None
    if idea == 3:
        from cospro.cli.ijepa_structural_gate import parameter_fingerprint

        init_fingerprint = parameter_fingerprint(world[1])
    model = ContinuedIJEPA(*world, trainable_blocks=args.trainable_blocks,
                           gradient_checkpointing=args.gradient_checkpointing).to(args.device)
    del world
    drift, drift_eval_set, drift_history = None, None, []
    if idea == 3:
        drift, panel, structural["drift"] = load_drift_state(args, init_fingerprint, model.grid,
                                                             model.context.spec.embed_dim)
        count = min(args.drift_eval_images, len(panel["hosts"]))
        eval_panel = Panel("verify", panel["hosts"][:count], panel["donors"][:count], panel["chosen"][:count],
                           panel["near"][:count], panel["far"][:count])
        drift_eval_set = {"panel": eval_panel,
                          "hosts": torch.stack([stats_set[int(i)][0] for i in eval_panel.hosts]),
                          "donors": torch.stack([stats_set[int(i)][0] for i in eval_panel.donors])}
    if idea == 2:
        structural["block_aux"] = {"mode": args.block_aux, "weight": args.block_aux_weight,
                                   "min_valid": 2, "precision": "fp32"}
        if args.block_aux == "uncentered":
            # Calibration draws its own batches and masks and restores the global RNG afterwards.
            cpu_state = torch.get_rng_state()
            cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            calibration_loader = DataLoader(images, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                            generator=torch.Generator().manual_seed(args.seed + CALIBRATION_SEED_OFFSET),
                                            num_workers=args.num_workers)
            calibration_masks = torch.Generator().manual_seed(args.seed + CALIBRATION_SEED_OFFSET)
            calibration = calibrate_control_weight(
                model, itertools.islice((batch for batch, _ in calibration_loader), args.calibration_batches),
                lambda size: jepa_masks(size, model.grid, calibration_masks), args.block_aux_weight, args.device)
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
            args.block_aux_control_weight = calibration["control_weight"]
            structural["block_aux"]["calibration"] = calibration
            print(f"[INFO] uncentred control weight {calibration['control_weight']:.4g} "
                  f"(gradient ratio {calibration['grad_ratio']:.4g}, loss ratio {calibration['loss_ratio']:.4g})",
                  flush=True)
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
                         tags=["ijepa_cross_context", args.study, args.dataset, "label_free"]
                         + ([f"structural_idea{idea}"] if idea else []))
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    def check_drift(at_step: int) -> None:
        entry = {"step": at_step, **drift_evaluation(model, drift_eval_set, drift, args)}
        drift_history.append(entry)
        numbers = {f"drift_eval/{key}": value for key, value in entry["train_basis"].items()
                   if isinstance(value, float)}
        print(f"[drift step {at_step}] " + " ".join(f"{key.split('/')[1]} {value:.4g}"
                                                    for key, value in numbers.items()), flush=True)
        if run is not None:
            run.log(numbers, step=at_step)

    if drift is not None:
        check_drift(0)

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
                                          receipts, drift)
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
            if drift is not None and step % args.drift_eval_every == 0:
                check_drift(step)
        if not batches:
            break
        stats = {key: round(value / batches, 5) for key, value in sums.items()}
        stats["cross_patches"] = round(sums.get("cross_patches", 0.0), 1)  # total over the epoch
        history.append({"epoch": epoch, "steps": batches, "train": stats})
        print(f"[epoch {epoch}/{args.epochs}] " + " ".join(f"{key} {value:.4g}" for key, value in stats.items())
              + f" | {time.time() - started:.0f} s", flush=True)
        if run is not None:
            run.log({f"epoch/{key}": value for key, value in stats.items()} | {"epoch": epoch}, step=step)

    if drift is not None and (not drift_history or drift_history[-1]["step"] != step):
        check_drift(step)
    spread_end = token_spread(model, stats_images, args)
    checkpoint = None
    if args.save_checkpoint:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": args.model, "arm": arm, "attempt_id": args.attempt_id, "dataset": args.dataset,
                    "trainable_blocks": args.trainable_blocks, "epochs": args.epochs, "steps": step,
                    "cross_alpha": args.cross_alpha if args.arm == "cross" else 0.0,
                    **({"structural": {key: value for key, value in structural.items() if key != "drift"}
                        | {"arm": arm}} if structural else {}),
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
    if structural:
        payload["structural"] = structural | {"drift_eval": drift_history}
        payload["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
        if args.device.startswith("cuda"):
            payload["gpu_peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
            print(f"[results] GPU peak memory {payload['gpu_peak_memory_gb']} GB", flush=True)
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
