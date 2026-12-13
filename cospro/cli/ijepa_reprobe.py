"""Re-probe saved I-JEPA checkpoints on Waterbirds under the corrected probe protocol.

The legacy probe subsets keep the first rows of every (class, background) group, and the Waterbirds
metadata is sorted by species: the legacy biased probe sees 47 of 154 land-bird species, the balanced one
37 (``cospro.evaluation.probe_protocol``). This command encodes the training and evaluation images once
with the target encoder of a checkpoint and fits a logistic probe for every readout under every protocol:

``full_train``       all 4,795 training images, no group metadata (the main no-group-label result)
``legacy_cb``        the legacy first-in-file biased subset (1057/56/56/1057), for replication only
``random_cb``        the same quotas drawn uniformly within each group, ``--draws`` fixed seeds
``legacy_ds``        the legacy group-balanced subset (56 per group)
``random_ds``        the same quotas drawn at random (group-informed diagnostic)
``small_biased``     as many rows as ``ds`` with the biased proportions (106/6/6/106): a size-matched
                     biased control for the balanced probe

Readouts (each a 1280-vector per image; top-k readouts pool the same number of patches):

``mean``             the mean of all 256 patch tokens, the standard I-JEPA readout
``bc10``, ``bc20``   the top 10 / 20 % of patches by border contrast (label-free object score)
``centre10/20``      the same number of patches nearest the image centre (spatial-prior control)
``random10``         the same number of patches chosen at random, ``--random_pools`` fixed draws
``soft_bc``          the mean weighted by exp(border contrast), mean weight 1 per image
``whitened``         PCA-whitened mean pool (shrinkage 0.1) fitted without the probe's standardization
``whitened_std``     the same with standardization, which undoes the shrinkage (the earlier readout)

Draws are shared by every checkpoint, so differences between checkpoints are paired. Every protocol
reports WGA, group mean and accuracy as mean and standard deviation over draws, and accuracy per group
split by whether the image's species occurred in the probe's rows.

    python -m cospro.cli.ijepa_reprobe --data_folder ~/Datasets                         # official checkpoint
    python -m cospro.cli.ijepa_reprobe --data_folder ~/Datasets --run_json <run.json>   # continued checkpoint

Results evaluate on validation unless ``--final_test`` is given; keep test for a locked comparison.
Output: ``outputs/seeds/ijepa_reprobe/seed_<NN>/<arm>/<attempt>/reprobe.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from cospro.data.registry import dataset_class
from cospro.evaluation.jepa_diagnostics import (
    border_contrast, centre_prior, pca_whiten, top_fraction, weighted_pool,
)
from cospro.evaluation.probe_protocol import fit_and_score, group_ids, probe_protocols, summarize
from cospro.evaluation.protocol import resolve_evaluation_split
from cospro.methods.context_invariance import apply_continued_state
from cospro.methods.object_aware import object_weights
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory

SCHEMA = "ijepa-reprobe-v1"
DATASET = "waterbirds"
FRACTIONS = (0.1, 0.2)
READOUTS = ("mean", "bc10", "bc20", "centre10", "centre20", "random10", "soft_bc", "whitened", "whitened_std")
GROUP_NAMES = ("landbird on land", "landbird on water", "waterbird on land", "waterbird on water")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_json", type=Path, default=None,
                        help="run.json of a continued-pretraining run; its checkpoint is re-probed. "
                             "Omit for the official checkpoint.")
    parser.add_argument("--model", default="ijepa_vith14_in1k", choices=IJEPA_MODEL_NAMES)
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty downloads it to scratch.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--final_test", action="store_true", help="Evaluate on test instead of validation.")
    parser.add_argument("--draws", type=int, default=5, help="Fixed random draws per randomized protocol.")
    parser.add_argument("--random_pools", type=int, default=3, help="Fixed draws of the random-patch readout.")
    parser.add_argument("--readouts", default=",".join(READOUTS), help="Comma-separated subset of the readouts.")
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--shrinkage", type=float, default=0.1, help="Eigenvalue floor of the whitening, x mean.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--study", default="ijepa_reprobe")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    args.readout_list = [name for name in args.readouts.split(",") if name]
    unknown = sorted(set(args.readout_list) - set(READOUTS))
    if unknown:
        parser.error(f"Unknown readouts {unknown}; choices: {READOUTS}")
    if args.draws < 1 or args.random_pools < 1:
        parser.error("--draws and --random_pools must be positive.")
    return args


def random_scores(count: int, patches: int, draw: int) -> torch.Tensor:
    """Fixed random patch scores [count, patches] for one draw, the same for every checkpoint."""

    return torch.rand(count, patches, generator=torch.Generator().manual_seed(7919 + draw))


@torch.no_grad()
def encode(encoder, subset, args, pools: int) -> dict[str, torch.Tensor]:
    """Every readout of every image of ``subset``; labels and background under ``y`` and ``a``."""

    grid = encoder.spec.image_size // encoder.spec.patch_size
    patches = grid * grid
    randoms = [random_scores(len(subset), patches, draw) for draw in range(pools)]
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    out: dict[str, list[torch.Tensor]] = {}
    start, began = 0, time.time()

    def add(key: str, value: torch.Tensor) -> None:
        out.setdefault(key, []).append(value.float().cpu())

    for images, labels, metadata in loader:
        images = images.to(args.device)
        rows = slice(start, start + len(images))
        start += len(images)
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.device.startswith("cuda")):
            tokens = encoder.patch_tokens(images).float()
        border = border_contrast(tokens, grid)
        centre = centre_prior(grid, len(images)).to(tokens.device)
        add("mean", tokens.mean(dim=1))
        add("soft_bc", weighted_pool(tokens, object_weights(border, 1.0)))
        for fraction in FRACTIONS:
            percent = round(100 * fraction)
            add(f"bc{percent}", weighted_pool(tokens, top_fraction(border, fraction).float()))
            add(f"centre{percent}", weighted_pool(tokens, top_fraction(centre, fraction).float()))
        for draw, scores in enumerate(randoms):
            choice = top_fraction(scores[rows].to(tokens.device), FRACTIONS[0]).float()
            add(f"random10/{draw}", weighted_pool(tokens, choice))
        add("y", labels)
        add("a", metadata[:, 0])
        if (start // len(images)) % 20 == 0:
            print(f"[INFO] {start}/{len(subset)} images, {time.time() - began:.0f} s", flush=True)
    result = {key: torch.cat(value) for key, value in out.items()}
    result["y"], result["a"] = result["y"].long(), result["a"].long()
    return result


def load_encoder(args) -> tuple:
    """The target encoder to probe, the arm name and the training seed of the checkpoint."""

    models = build_ijepa_world_model(args.model, args.ckpt)
    if args.run_json is None:
        return models[0], f"{args.model}_official", 0, None
    record = json.loads(args.run_json.read_text(encoding="utf-8"))
    checkpoint = record.get("checkpoint")
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(f"{args.run_json}: checkpoint {checkpoint!r} is missing.")
    if record["config"]["model"] != args.model:
        raise ValueError(f"{args.run_json} trained {record['config']['model']}, not {args.model}.")
    apply_continued_state(models, checkpoint)
    return models[0], record["arm"], int(record["config"]["seed"]), checkpoint


def readout_features(train: dict, evaluation: dict, readout: str, pools: int, shrinkage: float
                     ) -> list[tuple[torch.Tensor, torch.Tensor, bool]]:
    """(train, evaluation, standardize) feature pairs of one readout; several for the random pools."""

    if readout == "random10":
        return [(train[f"random10/{draw}"], evaluation[f"random10/{draw}"], True) for draw in range(pools)]
    if readout in ("whitened", "whitened_std"):
        # Whitening statistics come from all training images, without labels.
        white_train, white_eval = pca_whiten(train["mean"], evaluation["mean"], shrinkage=shrinkage)
        return [(white_train, white_eval, readout == "whitened_std")]
    return [(train[readout], evaluation[readout], True)]


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))))
    encoder, arm, train_seed, checkpoint = load_encoder(args)
    encoder = encoder.to(args.device).eval()
    output_dir = run_directory(train_seed, args.study, arm, args.attempt_id)
    print(f"[results] Re-probe JSON: {output_dir / 'reprobe.json'}", flush=True)

    adapter_class = dataset_class(DATASET)
    dataset = adapter_class(str(args.data_folder))
    spec = IJEPA_SPECS[args.model]
    transform = transforms.Compose([
        transforms.Resize((spec.image_size, spec.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=adapter_class.mean, std=adapter_class.std),
    ])
    eval_split = resolve_evaluation_split(None, args.final_test)
    train_subset = dataset.get_subset("train", transform=transform)
    eval_subset = dataset.get_subset(eval_split, transform=transform)
    names = dataset._input_array  # noqa: SLF001 - WILDS keeps file names here
    train_species = [str(names[i]).split("/")[0] for i in train_subset.indices]
    eval_species = [str(names[i]).split("/")[0] for i in eval_subset.indices]
    position = {int(index): row for row, index in enumerate(train_subset.indices)}
    legacy = {name: torch.tensor(sorted(position[int(i)] for i in dataset.get_subset(split).indices))
              for name, split in (("cb", "cb_train"), ("ds", "ds_train"))}

    started = time.time()
    train = encode(encoder, train_subset, args, args.random_pools)
    evaluation = encode(encoder, eval_subset, args, args.random_pools)
    print(f"[INFO] Encoded {len(train_subset)} train and {len(eval_subset)} {eval_split} images in "
          f"{time.time() - started:.0f} s", flush=True)
    train_groups = group_ids(train["y"], train["a"])
    eval_groups = group_ids(evaluation["y"], evaluation["a"])
    protocols = probe_protocols(train_groups, legacy, args.draws)

    results: dict[str, dict] = {}
    for readout in args.readout_list:
        results[readout] = {}
        features = readout_features(train, evaluation, readout, args.random_pools, args.shrinkage)
        for protocol, row_sets in protocols.items():
            fits = [fit_and_score(train_x, train["y"], rows, eval_x, evaluation["y"], eval_groups, args.l2,
                                  standardize, train_species, eval_species)
                    for train_x, eval_x, standardize in features for rows in row_sets]
            results[readout][protocol] = summarize(fits)
        line = " | ".join(f"{protocol} {entry['worst_group_accuracy']['mean']:.1f}"
                          f"±{entry['worst_group_accuracy']['std']:.1f}"
                          for protocol, entry in results[readout].items())
        print(f"[results] {readout:12s} WGA: {line} | {time.time() - started:.0f} s", flush=True)

    payload = {
        "schema": SCHEMA,
        "arm": arm,
        "train_seed": train_seed,
        "checkpoint": checkpoint,
        "eval_split": eval_split,
        "group_names": list(GROUP_NAMES),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "protocol_sizes": {name: [len(rows) for rows in row_sets] for name, row_sets in protocols.items()},
        "protocol_group_counts": {name: torch.bincount(train_groups[row_sets[0]], minlength=4).tolist()
                                  for name, row_sets in protocols.items()},
        "results": results,
        "seconds": round(time.time() - started, 1),
    }
    path = atomic_write_json(output_dir / "reprobe.json", payload)
    print(f"[results] Wrote {path}", flush=True)
    return path


if __name__ == "__main__":
    main()
