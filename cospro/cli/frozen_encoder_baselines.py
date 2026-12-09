"""Frozen-encoder baselines on Waterbirds: the I-JEPA probe protocol applied to other pretrained encoders.

Every encoder stays frozen. Each Waterbirds image is resized to 224 x 224 and normalized with the encoder's
own statistics, and the last layer is pooled into one vector:

* ``mean``: the mean of the patch tokens (ViTs) or of the last feature map (ResNet), as for I-JEPA;
* ``cls``: the class token, for ViTs that have one.

A logistic probe for the bird type is fitted on two training sets, ``train`` (all 4,795 training images,
95 % background correlation, 3:1 land birds) and ``ds_train`` (56 images per group), and scored on the
evaluation split. The probe, its L2 and the splits are those of ``cospro.cli.ijepa_region_probes``, so the
``mean`` results of I-JEPA reproduce its ``full -> full`` rows.

The encoders differ in what supervised their pretraining (``ENCODERS``): the self-supervised ones (I-JEPA,
MAE, DINO, DINOv2) form the comparison for I-JEPA; the label-supervised ones (ResNet-50 on ImageNet-1k, ViT-H
on SWAG hashtags) tie this probe to published numbers (Mehta et al. 2022; Izmailov et al. 2022).

    python -m cospro.cli.frozen_encoder_baselines --data_folder ~/Datasets --final_test
    python -m cospro.cli.frozen_encoder_baselines --data_folder ~/Datasets --final_test --encoders mae_vith14_in1k

Pretrained weights come from timm (Hugging Face Hub), torchvision or the official I-JEPA release.
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import DataLoader

from cospro.cli.ijepa_diagnostics_round2 import probe_rows
from cospro.cli.ijepa_spurious_diagnostics import GROUP_NAMES, Probes, autocast
from cospro.data.base import IMAGENET_MEAN, IMAGENET_STD, dataset_transforms
from cospro.data.registry import dataset_class
from cospro.evaluation.protocol import resolve_evaluation_split
from cospro.models.ijepa import build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory

SCHEMA = "frozen-encoder-baselines-v1"
TRAIN_SETS = {"unbalanced": "train", "balanced": "ds_train"}


@dataclass(frozen=True)
class EncoderSpec:
    """One pretrained encoder: where its weights come from and what supervised its pretraining."""

    source: str  # "ijepa", "timm" or "torchvision"
    weights: str
    method: str
    pretraining_data: str
    labels: str  # "none" for self-supervised pretraining, else the kind of label
    options: tuple[tuple[str, object], ...] = ()


ENCODERS: dict[str, EncoderSpec] = {
    # Self-supervised: the comparison for I-JEPA.
    "ijepa_vith14_in1k": EncoderSpec("ijepa", "ijepa_vith14_in1k", "I-JEPA", "ImageNet-1k", "none"),
    "ijepa_vith14_in22k": EncoderSpec("ijepa", "ijepa_vith14_in22k", "I-JEPA", "ImageNet-22k", "none"),
    "mae_vith14_in1k": EncoderSpec("timm", "vit_huge_patch14_224.mae", "MAE", "ImageNet-1k", "none"),
    "mae_vitl16_in1k": EncoderSpec("timm", "vit_large_patch16_224.mae", "MAE", "ImageNet-1k", "none"),
    "dino_vitb16_in1k": EncoderSpec("timm", "vit_base_patch16_224.dino", "DINO", "ImageNet-1k", "none"),
    "dinov2_vitl14_lvd142m": EncoderSpec("timm", "vit_large_patch14_dinov2.lvd142m", "DINOv2", "LVD-142M",
                                         "none", (("img_size", 224),)),
    # Label-supervised: anchors to published Waterbirds numbers.
    "resnet50_in1k_supervised": EncoderSpec("timm", "resnet50.tv_in1k", "supervised", "ImageNet-1k",
                                            "ImageNet-1k classes"),
    "vith14_swag_supervised": EncoderSpec("torchvision", "IMAGENET1K_SWAG_LINEAR_V1", "SWAG", "IG-3.6B",
                                          "Instagram hashtags"),
}
ENCODER_NAMES = tuple(ENCODERS)


@dataclass
class LoadedEncoder:
    """A frozen encoder as the probe needs it: pooled features per batch and its input statistics."""

    features: Callable[[torch.Tensor], dict[str, torch.Tensor]]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    module: torch.nn.Module


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoders", nargs="+", default=list(ENCODER_NAMES), choices=ENCODER_NAMES)
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--final_test", action="store_true", help="Evaluate on test instead of val.")
    parser.add_argument("--l2", type=float, default=1e-3, help="L2 of the logistic probes.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default="frozen_encoder_baselines")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def vit_pools(tokens: torch.Tensor, prefix: int) -> dict[str, torch.Tensor]:
    """Mean of the patch tokens and, with a prefix, the class token."""

    pools = {"mean": tokens[:, prefix:].mean(dim=1)}
    if prefix > 0:
        pools["cls"] = tokens[:, 0]
    return pools


def load_encoder(name: str, device: str) -> LoadedEncoder:
    spec = ENCODERS[name]
    if spec.source == "ijepa":
        encoder = build_ijepa_world_model(spec.weights, "")[0].to(device).eval()
        return LoadedEncoder(lambda images: vit_pools(encoder.patch_tokens(images), 0), IMAGENET_MEAN,
                             IMAGENET_STD, encoder)
    if spec.source == "timm":
        import timm

        model = timm.create_model(spec.weights, pretrained=True, num_classes=0, **dict(spec.options))
        model = model.to(device).eval()
        config = timm.data.resolve_data_config({}, model=model)
        prefix = getattr(model, "num_prefix_tokens", 0)

        def timm_features(images: torch.Tensor) -> dict[str, torch.Tensor]:
            output = model.forward_features(images)
            if output.dim() == 4:  # CNN feature map [batch, channels, height, width]
                return {"mean": output.mean(dim=(2, 3))}
            return vit_pools(output, prefix)

        return LoadedEncoder(timm_features, tuple(config["mean"]), tuple(config["std"]), model)
    if spec.source == "torchvision":
        from torchvision.models import ViT_H_14_Weights, vit_h_14

        model = vit_h_14(weights=ViT_H_14_Weights[spec.weights]).to(device).eval()

        def torchvision_features(images: torch.Tensor) -> dict[str, torch.Tensor]:
            x = model._process_input(images)
            x = torch.cat([model.class_token.expand(len(x), -1, -1), x], dim=1)
            return vit_pools(model.encoder(x), 1)

        return LoadedEncoder(torchvision_features, IMAGENET_MEAN, IMAGENET_STD, model)
    raise ValueError(f"Unknown encoder source {spec.source!r}")


@torch.no_grad()
def encode(encoder: LoadedEncoder, subset, args) -> dict[str, torch.Tensor]:
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    out: dict[str, list[torch.Tensor]] = {}
    start, began = 0, time.time()
    for step, (images, labels, metadata) in enumerate(loader):
        start += len(images)
        with autocast(args.device):
            pools = encoder.features(images.to(args.device))
        for pool, values in pools.items():
            out.setdefault(pool, []).append(values.float().cpu())
        out.setdefault("y", []).append(labels)
        out.setdefault("metadata", []).append(metadata)
        if step % 20 == 0:
            print(f"[INFO] {start}/{len(subset)} images, {time.time() - began:.0f} s", flush=True)
    result = {key: torch.cat(value) for key, value in out.items()}
    result["y"], result["metadata"] = result["y"].long(), result["metadata"].long()
    return result


def run_encoder(name: str, args, eval_split: str) -> Path:
    started = time.time()
    spec = ENCODERS[name]
    output_dir = run_directory(args.seed, args.study, f"{name}_waterbirds", args.attempt_id)
    print(f"[results] {name}: {output_dir / 'baselines.json'}", flush=True)
    encoder = load_encoder(name, args.device)

    adapter_class = dataset_class("waterbirds")
    dataset = adapter_class(str(args.data_folder))
    transform = dataset_transforms(adapter_class.image_size, encoder.mean, encoder.std)[2]
    train = dataset.get_subset("train", transform=transform)
    evaluation = dataset.get_subset(eval_split, transform=transform)
    print(f"[INFO] {name}: encoding {len(train)} training and {len(evaluation)} {eval_split} images", flush=True)
    train_features = encode(encoder, train, args)
    eval_features = encode(encoder, evaluation, args)
    mean, std = encoder.mean, encoder.std
    del encoder
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    groups = eval_features["metadata"][:, 0] + 2 * eval_features["metadata"][:, 1]
    fitter = Probes(args.l2, groups, GROUP_NAMES["waterbirds"])
    rows = probe_rows(dataset, train, train_features)
    rows["train"] = torch.arange(len(train))
    rows["y"]["train"] = train_features["y"]
    pools = [pool for pool in ("mean", "cls") if pool in train_features]
    probes = {pool: {set_name: fitter.score(fitter.fit(train_features[pool][rows[split]], rows["y"][split]),
                                            eval_features[pool], eval_features["y"])
                     for set_name, split in TRAIN_SETS.items()}
              for pool in pools}

    result = {
        "schema": SCHEMA,
        "encoder": name,
        "weights": f"{spec.source}:{spec.weights}",
        "method": spec.method,
        "pretraining_data": spec.pretraining_data,
        "pretraining_labels": spec.labels,
        "self_supervised": spec.labels == "none",
        "feature_dim": int(train_features["mean"].shape[1]),
        "input": {"size": adapter_class.image_size, "mean": list(mean), "std": list(std)},
        "eval_split": eval_split,
        "l2": args.l2,
        "train_sets": {set_name: {"split": split, "images": len(rows[split])}
                       for set_name, split in TRAIN_SETS.items()},
        "group_names": list(GROUP_NAMES["waterbirds"]),
        "meaning": ("probes[pool][train set]: bird-type logistic probe on frozen last-layer features, fitted on "
                    "the training set and scored on the evaluation split. unbalanced = train (4,795 images, "
                    "95 % correlation); balanced = ds_train (56 per group). mean = mean of patch tokens or of "
                    "the feature map; cls = class token."),
        "probes": probes,
    }
    result["seconds"] = round(time.time() - started)
    path = atomic_write_json(output_dir / "baselines.json", result)
    for pool, sets in probes.items():
        for set_name, entry in sets.items():
            print(f"{name:26s} {pool:4s} {set_name:10s} WGA {entry['worst_group_accuracy']:5.1f} "
                  f"acc {entry['accuracy']:5.1f}", flush=True)
    return path


def main(argv: list[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    eval_split = resolve_evaluation_split(None, args.final_test)
    paths = [run_encoder(name, args, eval_split) for name in args.encoders]
    print("[results] Frozen-encoder baselines:\n" + "\n".join(str(path) for path in paths))
    return paths


if __name__ == "__main__":
    main()
