"""Continue I-JEPA pretraining from the official checkpoint on unlabelled Waterbirds images, with R1.

    python -m cospro.cli.ijepa_continued_pretraining --model ijepa_vith14_in1k --data_folder ~/Datasets \\
        --inv_weight 1.0 --final_test --use_wandb

R1 (context invariance, ``cospro.methods.context_invariance``) adds to the I-JEPA loss a term that keeps
every token outside a random image region unchanged when the region is taken away. ``--inv_mode swap``
replaces it with another image's region; ``--inv_mode drop`` removes its tokens through the attention mask,
so no pasted seam exists to detect. ``--inv_weight 0`` is the control: continued
pretraining with the I-JEPA loss alone, which separates the regularizer from adaptation to the dataset.
The control still measures the invariance loss without gradient, so both arms log the same curves.

The terms of ``cospro.methods.object_aware`` combine freely with R1 and with each other:

``--inv_direction reverse``  R1 reversed: the full-image tokens outside R match the teacher's tokens of
                             the image without R, so they get closer only by ignoring R.
``--spread_weight``          keeps the token spread at least at the official checkpoint's (against the
                             partial collapse of forward R1).
``--r2_score``               R2: weight the I-JEPA targets by a label-free object score.
``--r3_prob``                R3: replace the estimated background with another image's on this share of
                             the batch, so the background stops predicting the object.

``scripts/submit_ijepa_regularizers.sh`` submits the comparison of these arms.

``--num_targets`` and ``--target_placement`` change the I-JEPA target blocks (``cospro.methods.jepa_masking``);
other values than the official four random blocks add ``_t<num_targets>`` (and ``_ce``) to the arm name.
``scripts/submit_ijepa_target_blocks.sh`` submits the comparison with the four-block runs.

Training reads the images of ``--train_split`` (default ``train``) and none of their labels. Before
training (``--eval_start``), every ``--eval_every`` epochs and after the last epoch, the EMA target
encoder is evaluated as in round 2 of the I-JEPA diagnostics: logistic probes trained on ``cb_train``
(biased) and ``ds_train`` (group-balanced) read the mean of all patch tokens, the bird or background
region of the whole image and the bird or background presented alone (CUB masks, evaluation only), plus
the label-free top-10 % and top-20 % border-contrast readouts. The headline is the worst-group accuracy of the
biased probe on all patch tokens. Each evaluation also records how spread out the target tokens are
(standard deviation and effective rank of tokens and of image vectors) to detect a partial collapse.

Probe protocol. The legacy probe subsets keep the first rows of every group and the metadata is sorted
by species, so the legacy biased probe sees 47 of 154 land-bird species. Each evaluation therefore also
fits the mean pool and the top-10 % readout on all training images (``*_full_train``) and on
``--probe_draws`` uniform draws with the legacy quotas (``*_random_cb``); ``cospro.cli.ijepa_reprobe``
holds the full comparison. Evaluation runs on validation unless ``--final_test`` is given.

Pairing. Loader order and crops, I-JEPA masks, R3 donors and the spread reference each draw from their
own generator, so arms with the same seed see the same images, crops and masks; ``receipts`` in run.json
records the first batch's checksum and mask hash to check it.

Outputs: ``outputs/seeds/<study>/seed_<NN>/<arm>/<attempt>/run.json`` with the arm
``<model>_r1_w<inv_weight>[_drop][_<teacher>]`` and, unless ``--no-save_checkpoint``, the changed parameters of
the target encoder, context encoder and predictor at
``<scratch>/checkpoints/Spur_SpLiCE/<study>/seed_<NN>/<arm>/<attempt>/continued.pt``. Run the full round-2
diagnostics on it with ``cospro.cli.ijepa_diagnostics_round2 --continued <continued.pt>``.
"""

from __future__ import annotations

import argparse
import hashlib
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
from cospro.evaluation.probe_protocol import fit_and_score, group_ids, probe_protocols, summarize
from cospro.evaluation.protocol import resolve_evaluation_split
from cospro.methods.context_invariance import (
    DEFAULT_MARGIN, MODES, TEACHERS, ContinuedIJEPA, momentum_at, representation_stats, sample_masks,
)
from cospro.methods.jepa_masking import PLACEMENTS
from cospro.methods.object_aware import (
    REPLACE_MODES, SCORE_TAGS, SCORES, derangement, foreground_mask, object_scores, object_weights, recombine, spread_loss,
    spread_reference,
)
from cospro.methods.partial_finetune import warmup_cosine
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory, scratch_binary_directory

SCHEMA = "ijepa-continued-pretraining-v1"
DATASET = "waterbirds"
TRAIN_SPLITS = ("train", "cb_train")
READOUT = "foreground/border_contrast/0.1"
READOUT_FRACTIONS = (0.1, 0.2)
#: Seed of the fixed random sample of evaluation images whose token spread is recorded.
STATS_SEED = 0
#: Offsets of the per-purpose generators from --seed: masks keep the seed itself, as in the first runs.
MIX_SEED_OFFSET, REFERENCE_SEED_OFFSET = 1, 2
DIRECTIONS = ("forward", "reverse")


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
    # I-JEPA target blocks
    parser.add_argument("--num_targets", type=int, default=4, help="Target blocks per image (official 4).")
    parser.add_argument("--target_placement", default="random", choices=PLACEMENTS,
                        help="random (official) or center_edge: one block on the centre, one on a border.")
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
    parser.add_argument("--inv_direction", default="forward", choices=DIRECTIONS,
                        help="forward: tokens without R match the full image (collapses); reverse: full-image "
                             "tokens match the tokens without R (always by token removal).")
    parser.add_argument("--spread_weight", type=float, default=0.0,
                        help="Weight of the term that keeps the token spread at the official checkpoint's.")
    # R2 and R3
    parser.add_argument("--r2_score", default="none", choices=("none",) + SCORES,
                        help="R2: weight I-JEPA target patches by this label-free object score.")
    parser.add_argument("--r2_temperature", type=float, default=1.0,
                        help="R2 weight exp(temperature * standardized score), mean 1 per image; 0 gives uniform weights.")
    parser.add_argument("--r3_prob", type=float, default=0.0,
                        help="R3: share of images whose estimated background is replaced by another image's.")
    parser.add_argument("--r3_score", default="border_contrast", choices=SCORES,
                        help="R3: object score that decides which patches are background.")
    parser.add_argument("--r3_fraction", type=float, default=0.15,
                        help="R3: share of patches with the highest score taken as the object (the bird is ~13 %%).")
    parser.add_argument("--r3_margin", type=int, default=1, help="R3: patches the object region grows by.")
    parser.add_argument("--r3_replace", default="shared", choices=REPLACE_MODES,
                        help="R3: shared swaps patches that are background in both images; all swaps every "
                             "patch outside the image's own object region.")
    parser.add_argument("--probe_draws", type=int, default=3,
                        help="Uniform draws with the legacy biased quotas fitted at every evaluation.")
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
    if args.epochs < 1 or args.batch_size < 2 or args.eval_every < 1 or args.probe_draws < 1:
        parser.error("--epochs and --eval_every must be positive and --batch_size at least 2.")
    if args.num_targets < (2 if args.target_placement == "center_edge" else 1):
        parser.error("--num_targets must be at least 1 (2 with --target_placement center_edge).")
    if args.inv_weight < 0 or args.spread_weight < 0:
        parser.error("--inv_weight and --spread_weight must be non-negative.")
    if not 0 <= args.r3_prob <= 1 or not 0 < args.r3_fraction < 1:
        parser.error("--r3_prob must lie in [0, 1] and --r3_fraction in (0, 1).")
    if args.inv_direction == "reverse":
        args.inv_mode = "drop"  # the reversed form always removes R through the attention mask
    if args.inv_margin is None:
        args.inv_margin = DEFAULT_MARGIN[args.inv_mode]
    return args


def object_aware(args) -> bool:
    """Whether the run uses any term beyond forward R1, which switches to compositional arm names."""

    return (args.inv_direction == "reverse" or args.spread_weight > 0 or args.r2_score != "none"
            or args.r3_prob > 0)


def blocks_tag(args) -> str:
    """Arm-name suffix of the target blocks; empty for the official four random blocks."""

    if args.num_targets == 4 and args.target_placement == "random":
        return ""
    return f"_t{args.num_targets}" + ("_ce" if args.target_placement == "center_edge" else "")


def arm_name(args) -> str:
    teacher = "" if args.inv_teacher == "target" else f"_{args.inv_teacher}"
    if not object_aware(args):
        mode = "" if args.inv_mode == "swap" else f"_{args.inv_mode}"
        return f"{args.model}_r1_w{args.inv_weight:g}{mode}{teacher}{blocks_tag(args)}"
    parts = []
    if args.inv_weight > 0:
        direction = "rev" if args.inv_direction == "reverse" else ""
        mode = "" if args.inv_direction == "reverse" or args.inv_mode == "drop" else "swap"
        parts.append(f"r1{direction}{mode}{args.inv_weight:g}{teacher}")
    if args.spread_weight > 0:
        parts.append(f"spread{args.spread_weight:g}")
    if args.r2_score != "none":
        parts.append(f"r2{SCORE_TAGS[args.r2_score]}{args.r2_temperature:g}")
    if args.r3_prob > 0:
        replace = "" if args.r3_replace == "shared" else f"{args.r3_replace}"
        parts.append(f"r3{SCORE_TAGS[args.r3_score]}{args.r3_prob:g}{replace}")
    return "_".join([args.model, *parts]) + blocks_tag(args)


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
                                 skip_context=True, fraction_list=list(READOUT_FRACTIONS))
        self.l2 = args.l2
        count = min(args.stats_images, len(evaluation))
        # A fixed random sample: the split is sorted by species, so its first images cover few species.
        order = torch.randperm(len(evaluation), generator=torch.Generator().manual_seed(STATS_SEED))[:count]
        self.stats_images = torch.stack([evaluation[int(index)][0] for index in order]) if count else None
        metadata = dataset.metadata_array[torch.as_tensor(train.indices)]
        self.train_groups = group_ids(metadata[:, 1], metadata[:, 0])
        position = {int(index): row for row, index in enumerate(train.indices)}
        legacy = {name: torch.tensor(sorted(position[int(i)] for i in dataset.get_subset(split).indices))
                  for name, split in (("cb", "cb_train"), ("ds", "ds_train"))}
        protocols = probe_protocols(self.train_groups, legacy, args.probe_draws)
        self.protocols = {name: protocols[name] for name in ("full_train", "random_cb")}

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
        readouts = {f"border_contrast_top{round(100 * fraction)}":
                    probe_entry(train, evaluation, f"foreground/border_contrast/{fraction:g}", rows, probes)
                    for fraction in READOUT_FRACTIONS}
        protocols = self.protocol_block(train, evaluation, groups)
        return {"isolation": isolation, "border_contrast_top10": readouts["border_contrast_top10"],
                "readouts": readouts, "protocols": protocols, "representation": spread,
                "headline": headline(isolation, readouts) | protocol_headline(protocols) | spread}

    def protocol_block(self, train: dict, evaluation: dict, groups: torch.Tensor) -> dict:
        """The mean pool and top-10 % readout fitted on all training images and on random legacy-quota draws."""

        block = {}
        for readout, key in (("mean", "target/full/all"), ("bc10", READOUT)):
            block[readout] = {
                protocol: summarize([fit_and_score(train[key], train["y"], rows, evaluation[key], evaluation["y"],
                                                   groups, self.l2) for rows in row_sets])
                for protocol, row_sets in self.protocols.items()}
        return block


def protocol_headline(protocols: dict) -> dict:
    """WGA of the corrected protocols, flat for W&B."""

    flat = {}
    for readout, prefix in (("mean", "wga"), ("bc10", "border_contrast_wga")):
        for protocol in ("full_train", "random_cb"):
            entry = protocols[readout][protocol]["worst_group_accuracy"]
            flat[f"{prefix}_{protocol}"] = entry["mean"]
            if protocol == "random_cb":
                flat[f"{prefix}_{protocol}_std"] = entry["std"]
    return flat


def headline(isolation: dict, readouts: dict) -> dict:
    """The numbers the report tracks, flat for W&B."""

    def wga(entry: dict, split: str) -> float:
        return entry[split]["worst_group_accuracy"]

    full = isolation["full/all"]
    readout = readouts["border_contrast_top10"]
    return {
        "worst_group_accuracy": wga(full, "cb_train"),
        "worst_group_accuracy_balanced": wga(full, "ds_train"),
        "accuracy": full["cb_train"]["accuracy"],
        "accuracy_balanced": full["ds_train"]["accuracy"],
        "bird_region_wga": wga(isolation["full/bird_region"], "cb_train"),
        "bird_alone_wga": wga(isolation["bird_input"], "cb_train"),
        "border_contrast_wga": wga(readout, "cb_train"),
        "border_contrast_wga_balanced": wga(readout, "ds_train"),
        "border_contrast20_wga": wga(readouts["border_contrast_top20"], "cb_train"),
        "border_contrast20_wga_balanced": wga(readouts["border_contrast_top20"], "ds_train"),
        "class_from_background": isolation["full/background_region"]["class_decodable"],
        "class_from_background_alone": isolation["background_input"]["class_decodable"],
        "background_from_bird": isolation["full/bird_region"]["background_decodable"],
        "background_from_bird_alone": isolation["bird_input"]["background_decodable"],
    }


@torch.no_grad()
def official_spread(model: ContinuedIJEPA, loader, args, batches: int = 4) -> dict[str, torch.Tensor]:
    """Spread of the official context encoder's full-image tokens on a few training batches (no labels).

    ``loader`` must be a loader of its own: iterating the training loader here would shift its shuffling
    and crops against the arms without the spread term.
    """

    token_batches = []
    for index, (images, _, _) in enumerate(loader):
        if index == batches:
            break
        with autocast(args.device):
            token_batches.append(model.context_tokens(images.to(args.device)).float())
    return spread_reference(token_batches)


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


def mask_hash(masks: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(masks):
        digest.update(masks[key].to(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()[:16]


def train_step_losses(model: ContinuedIJEPA, images: torch.Tensor, generator: torch.Generator, reference, args,
                      mix_generator: torch.Generator | None = None, receipt: dict | None = None
                      ) -> tuple[torch.Tensor, dict[str, float]]:
    """The total loss of one batch and the values to log. Runs under autocast.

    ``generator`` draws the I-JEPA masks and the R1 region, ``mix_generator`` (default: ``generator``) the
    R3 donors. An empty ``receipt`` dict receives the batch checksum, mask hash and donors.
    """

    batch = len(images)
    masks = sample_masks(batch, model.grid, generator, args.inv_scale, num_targets=args.num_targets,
                         placement=args.target_placement)
    if receipt is not None and not receipt:
        receipt.update(batch_checksum=round(float(images.double().sum()), 3), mask_sha256=mask_hash(masks))
    mix_generator = generator if mix_generator is None else mix_generator
    partner = torch.roll(torch.arange(batch), 1)
    logs: dict[str, float] = {"context_share": float(masks["context"].float().mean())}
    target_tokens = model.target_tokens(images)
    if args.r3_prob > 0:
        scores = object_scores(target_tokens, model.grid, args.r3_score)
        foreground = foreground_mask(scores, args.r3_fraction, model.grid, args.r3_margin)
        use = torch.rand(batch, generator=mix_generator) < args.r3_prob
        donors = derangement(batch, mix_generator)
        images, replaced = recombine(images, foreground, use, donors, model.patch_size, args.r3_replace)
        if receipt is not None and "donors" not in receipt:
            receipt.update(donors=donors.tolist(), recombined=use.tolist())
        target_tokens = model.target_tokens(images)
        logs["r3_replaced"] = float(replaced.float().mean())
    weights = None
    if args.r2_score != "none":
        weights = object_weights(object_scores(target_tokens, model.grid, args.r2_score), args.r2_temperature)
        logs["r2_max_weight"] = float(weights.max(dim=1).values.mean())
    ijepa = model.ijepa_loss(images, masks, target_tokens, weights)
    loss = ijepa
    student = None
    if args.inv_direction == "reverse":
        if args.inv_weight > 0:
            inv, share, student = model.reverse_invariance_loss(images, masks["region"], args.inv_margin,
                                                                args.inv_teacher)
            loss = loss + args.inv_weight * inv
            logs.update(inv_loss=float(inv), inv_share=share)
    elif args.inv_weight > 0:
        inv, share = model.r1_loss(images, masks["region"], partner, args.inv_margin, args.inv_teacher,
                                   target_tokens, mode=args.inv_mode)
        loss = loss + args.inv_weight * inv
        logs.update(inv_loss=float(inv), inv_share=share)
    elif not object_aware(args):
        # The R1 control logs the invariance loss without gradient, as in the first runs.
        with torch.no_grad():
            inv, share = model.r1_loss(images, masks["region"], partner, args.inv_margin, args.inv_teacher,
                                       target_tokens, mode=args.inv_mode)
        logs.update(inv_loss=float(inv), inv_share=share)
    if args.spread_weight > 0:
        if student is None:
            student = model.context_tokens(images)
        spread, parts = spread_loss(student, reference)
        loss = loss + args.spread_weight * spread
        logs.update(spread_loss=float(spread), **parts)
    logs.update(loss=float(loss), ijepa_loss=float(ijepa))
    return loss, logs


def train_epoch(model: ContinuedIJEPA, loader, optimizer, scaler, schedule, generator, step: int, total_steps: int,
                run, args, reference=None, mix_generator=None, receipt: dict | None = None) -> tuple[dict, int]:
    model.train()
    sums: dict[str, float] = {}
    batches = 0
    for images, _, _ in loader:  # labels and metadata stay unused
        images = images.to(args.device, non_blocking=True)
        factor = schedule(step)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        with autocast(args.device):
            loss, values = train_step_losses(model, images, generator, reference, args, mix_generator, receipt)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: {values}")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        momentum = momentum_at(step, total_steps, *args.ema)
        model.update_target(momentum)
        step += 1
        for key, value in values.items():
            sums[key] = sums.get(key, 0.0) + value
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

    # One generator per purpose, so an arm that draws more (R3, the spread reference) leaves the loader
    # order, crops and masks of the other arms with the same seed unchanged.
    generator = torch.Generator().manual_seed(args.seed)
    mix_generator = torch.Generator().manual_seed(args.seed + MIX_SEED_OFFSET)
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
    reference = None
    if args.spread_weight > 0:
        reference_loader = DataLoader(images, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                      generator=torch.Generator().manual_seed(args.seed + REFERENCE_SEED_OFFSET),
                                      num_workers=args.num_workers)
        reference = official_spread(model, reference_loader, args)
        print(f"[INFO] Official token spread: mean per-dimension std {float(reference['std'].mean()):.4f}, "
              f"mean squared off-diagonal correlation {float(reference['off_diagonal']):.5f}", flush=True)

    run = None
    if args.use_wandb:
        import wandb

        run = wandb.init(project=args.wandb_name, entity=args.entity,
                         config={key: value for key, value in vars(args).items() if key != "entity"} | {"arm": arm},
                         name=f"{arm}_tb{args.trainable_blocks}_e{args.epochs}_lr{args.lr:g}_S{args.seed}",
                         tags=sorted({"ijepa_r1", args.study, "continued_pretraining", eval_split}))

    history: list[dict] = []
    receipt: dict = {}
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
        stats, step = train_epoch(model, loader, optimizer, scaler, schedule, generator, step, total_steps, run, args,
                                  reference, mix_generator, receipt if epoch == 1 else None)
        history.append({"epoch": epoch, "train": stats})
        terms = " ".join(f"{key} {value:.4f}" for key, value in stats.items() if key not in ("loss", "ijepa_loss"))
        print(f"[epoch {epoch}/{args.epochs}] loss {stats['loss']:.4f} I-JEPA {stats['ijepa_loss']:.4f} {terms} "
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
                    "inv_direction": args.inv_direction, "spread_weight": args.spread_weight,
                    "r2_score": args.r2_score, "r3_prob": args.r3_prob, "r3_replace": args.r3_replace,
                    "num_targets": args.num_targets, "target_placement": args.target_placement,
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
        "receipts": {"first_step": receipt, "mix_seed_offset": MIX_SEED_OFFSET,
                     "reference_seed_offset": REFERENCE_SEED_OFFSET, "stats_seed": STATS_SEED},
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
