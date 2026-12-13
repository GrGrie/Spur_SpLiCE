"""Frozen mean-pool probe of an I-JEPA checkpoint: one linear head on the full official training split.

    python -m cospro.cli.ijepa_mean_probe --run_json <run.json> --data_folder ~/Datasets      # validation
    python -m cospro.cli.ijepa_mean_probe --dataset waterbirds --data_folder ~/Datasets       # official weights
    python -m cospro.cli.ijepa_mean_probe --run_json <run.json> --final_test                  # locked test pass

The target encoder stays frozen and each image becomes the mean of its last-layer patch tokens. A
logistic head (L2 ``--l2``, features standardized with training statistics) is fitted on the class labels
of every image of the official ``train`` split: no rebalancing, no ``cb_train`` or ``ds_train``, no group
information. Group IDs serve only to score the fixed predictions on the evaluation split, which is
validation unless ``--final_test`` is given. The report holds accuracy, every group's accuracy with its
count, worst-group accuracy and the per-image predictions for paired comparisons.

Output: ``outputs/seeds/<study>/seed_<NN>/<arm>/<attempt>/probe.json`` (never overwritten).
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

from cospro.data.registry import canonical_dataset_name, dataset_class
from cospro.evaluation.logistic_probe import fit_logistic_probe
from cospro.evaluation.protocol import resolve_evaluation_split
from cospro.methods.context_invariance import apply_continued_state
from cospro.methods.partial_finetune import logistic_logits
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory

SCHEMA = "ijepa-mean-probe-v1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_json", type=Path, default=None,
                        help="run.json of a training run; its checkpoint is probed. Omit for the official weights.")
    parser.add_argument("--dataset", default=None, help="Default: the training run's dataset, else waterbirds.")
    parser.add_argument("--model", default="ijepa_vith14_in1k", choices=IJEPA_MODEL_NAMES)
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty downloads it to scratch.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--final_test", action="store_true", help="Score on test; run once, after the recipe is locked.")
    parser.add_argument("--l2", type=float, default=1e-3, help="Fixed L2 of the head; not tuned on any group metric.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--study", default="ijepa_mean_probe")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def group_names(dataset) -> list[str]:
    """Readable names of the grouper's groups, decoded from the grouping fields and their value maps."""

    grouper = dataset.grouper
    # The grouper orders its fields as the dataset's metadata columns, with factors 1, |field 1|, ...
    fields = [dataset.metadata_fields[index] for index in grouper.groupby_field_indices]
    cardinality = [int(value) for value in grouper.cardinality.tolist()]
    value_maps = dataset.metadata_map or {}
    names = []
    for group in range(grouper.n_groups):
        parts, rest = [], group
        for field, size in zip(fields, cardinality):
            value = rest % size
            rest //= size
            values = value_maps.get(field)
            parts.append(f"{field}={str(values[value]).strip() if values else value}")
        names.append(", ".join(parts))
    return names


@torch.no_grad()
def mean_pool(encoder, subset, args) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean-pooled target tokens, labels and metadata of every image of ``subset``."""

    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    features, labels, metadata = [], [], []
    began = time.time()
    for images, batch_labels, batch_metadata in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.device.startswith("cuda")):
            tokens = encoder.patch_tokens(images.to(args.device))
        features.append(tokens.float().mean(dim=1).cpu())
        labels.append(batch_labels)
        metadata.append(batch_metadata)
        if len(features) % 20 == 0:
            print(f"[INFO] {sum(map(len, features))}/{len(subset)} images, {time.time() - began:.0f} s", flush=True)
    return torch.cat(features), torch.cat(labels).long(), torch.cat(metadata).long()


def score(predictions: torch.Tensor, labels: torch.Tensor, groups: torch.Tensor, names: list[str]) -> dict:
    """Accuracy, each group's accuracy with its count, worst-group and group-mean accuracy."""

    correct = (predictions == labels).double()
    per_group = {}
    for group, name in enumerate(names):
        members = groups == group
        count = int(members.sum())
        per_group[name] = {"n": count, "accuracy": round(100 * float(correct[members].mean()), 2) if count else None}
    present = [entry["accuracy"] for entry in per_group.values() if entry["accuracy"] is not None]
    return {"accuracy": round(100 * float(correct.mean()), 2), "worst_group_accuracy": min(present),
            "group_mean_accuracy": round(sum(present) / len(present), 2), "groups": per_group}


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    record = json.loads(args.run_json.read_text(encoding="utf-8")) if args.run_json else None
    model_name = record["config"]["model"] if record else args.model
    dataset_name = canonical_dataset_name(args.dataset or (record or {}).get("dataset") or "waterbirds")
    arm = record["arm"] if record else f"{model_name}_{dataset_name}_official"
    seed = int(record["config"]["seed"]) if record else 0
    output_dir = run_directory(seed, args.study, arm, args.attempt_id)
    if (output_dir / "probe.json").exists():
        raise FileExistsError(f"{output_dir / 'probe.json'} exists; choose another --attempt_id.")
    print(f"[results] Probe JSON: {output_dir / 'probe.json'}", flush=True)

    models = build_ijepa_world_model(model_name, args.ckpt)
    checkpoint = None
    if record:
        checkpoint = record.get("checkpoint")
        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError(f"{args.run_json}: checkpoint {checkpoint!r} is missing.")
        apply_continued_state(models, checkpoint)
    encoder = models[0].to(args.device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)

    adapter_class = dataset_class(dataset_name)
    dataset = adapter_class(str(args.data_folder))
    spec = IJEPA_SPECS[model_name]
    transform = transforms.Compose([
        transforms.Resize((spec.image_size, spec.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=adapter_class.mean, std=adapter_class.std),
    ])
    eval_split = resolve_evaluation_split(None, args.final_test)
    started = time.time()
    train_x, train_y, _ = mean_pool(encoder, dataset.get_subset("train", transform=transform), args)
    eval_x, eval_y, eval_metadata = mean_pool(encoder, dataset.get_subset(eval_split, transform=transform), args)

    parameters: dict = {}
    _, fit = fit_logistic_probe(train_x, train_y, train_x[:2], train_y[:2], num_classes=adapter_class.num_classes,
                                l2=args.l2, parameters=parameters, verbose=False)
    predictions = logistic_logits(parameters, eval_x).argmax(dim=1)
    groups, _ = dataset.grouper.metadata_to_group(eval_metadata)  # used only to score fixed predictions
    result = score(predictions, eval_y, groups.long(), group_names(dataset))

    payload = {
        "schema": SCHEMA,
        "arm": arm,
        "train_seed": seed,
        "source_run": str(args.run_json) if args.run_json else None,
        "checkpoint": checkpoint,
        "dataset": dataset_name,
        "eval_split": eval_split,
        "probe": {"readout": "mean_of_patch_tokens", "fit_split": "train", "fit_images": len(train_y),
                  "class_counts": torch.bincount(train_y).tolist(), "l2": args.l2, "solver": fit},
        "result": result,
        "predictions": predictions.tolist(),
        "seconds": round(time.time() - started, 1),
    }
    path = atomic_write_json(output_dir / "probe.json", payload)
    groups_text = " | ".join(f"{name} {entry['accuracy']} (n={entry['n']})" for name, entry in result["groups"].items())
    print(f"[results] {arm} {eval_split}: accuracy {result['accuracy']} WGA {result['worst_group_accuracy']} "
          f"group mean {result['group_mean_accuracy']}", flush=True)
    print(f"[results] groups: {groups_text}", flush=True)
    print(f"[results] Wrote {path}", flush=True)
    return path


if __name__ == "__main__":
    main()
