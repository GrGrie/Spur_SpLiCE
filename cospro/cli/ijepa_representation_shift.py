"""How the Spur-CIFAR10 line changes an encoder's representation of CIFAR-10 images.

Every test image is encoded clean (plain CIFAR-10) and with a line of each of the ten colours; the
validation images are encoded clean and with their own line colour to fit two logistic probes: one that
reads the class from clean features and one that reads the line colour from lined features. Features are
the mean of the last-layer patch tokens, as in the frozen probe and in fine-tuning, at 224 pixels.

Per line colour the run reports

``cosine``             cosine similarity of an image's clean and lined features;
``relative_shift``     length of the shift over the length of the clean features;
``shift_over_pair``    length of the shift over the mean distance between two random clean images;
``in_color_probe``     share of the shift's squared length in the directions the colour probe reads
                       (a random subspace of that size holds ``random_subspace``);
``in_class_probe``     the same for the directions the clean class probe reads;
``common_direction``   share of the shift that the colour's mean shift explains: 1 when the line adds one
                       fixed vector, 0 when its effect depends only on the image;
``class_probe``        how the line changes the clean class probe's predictions: the share that change,
                       and for images of another class, the change in log-probability of the class the
                       colour stands for in training and the share now predicted as that class.

``geometry`` compares the clean test set with the test set as Spur-CIFAR10 shows it (each image with its
own line colour, 10 % of them the class colour): linear CKA, overlap of the 10 nearest neighbours, how
often neighbours share the class or the line colour, effective rank and probe accuracies.

``--finetuned`` loads ``finetuned.pt`` of ``cospro.cli.finetune_ijepa``; its own head, trained on the biased
data, is then reported next to the clean class probe.

    python -m cospro.cli.ijepa_representation_shift --data_folder ~/Datasets
    python -m cospro.cli.ijepa_representation_shift --data_folder ~/Datasets --finetuned <finetuned.pt>

Output: ``outputs/seeds/<study>/seed_<NN>/<arm>/<attempt>/shift.json``; the arm is the model name, with
``_finetuned`` for a fine-tuned encoder.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from cospro.data.base import IMAGENET_MEAN, IMAGENET_STD, dataset_transforms
from cospro.data.spur_cifar10 import CIFAR10_CLASSES, SpurCIFAR10Dataset, SpurCIFAR10Config
from cospro.evaluation.logistic_probe import fit_logistic_probe
from cospro.evaluation.representation_shift import (
    cosine_rows, effective_rank, explained_by_attribute, linear_cka, nearest_neighbours, neighbour_agreement,
    neighbour_overlap, probe_subspace, random_pair_distance, share_in_subspace,
)
from cospro.methods.partial_finetune import IJEPABackbone, PartialFineTune, logistic_logits
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_encoder
from cospro.tracking.artifacts import atomic_write_json, run_directory

SCHEMA = "ijepa-representation-shift-v1"
ASSIGNED = "assigned"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="ijepa_vith14_in1k", choices=IJEPA_MODEL_NAMES)
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty downloads it to scratch.")
    parser.add_argument("--finetuned", type=Path, default=None, help="finetuned.pt of cospro.cli.finetune_ijepa.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--neighbours", type=int, default=10)
    parser.add_argument("--pairs", type=int, default=50_000, help="Random image pairs for the typical distance.")
    parser.add_argument("--l2", type=float, default=1e-3, help="L2 of the logistic probes.")
    parser.add_argument("--limit", type=int, default=0, help="Use only the first N val and test images (checks).")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default="ijepa_representation_shift")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


class Rendered(Dataset):
    """Images ``indices`` of Spur-CIFAR10, clean (``None``), with one line colour, or with their own colour."""

    def __init__(self, dataset: SpurCIFAR10Dataset, indices: torch.Tensor, transform, color: int | str | None):
        self.dataset, self.indices, self.transform, self.color = dataset, indices, transform, color

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> torch.Tensor:
        idx = int(self.indices[position])
        color = int(self.dataset.metadata_array[idx, 0]) if self.color == ASSIGNED else self.color
        return self.transform(self.dataset.render(idx, color))


def build_encoder(args) -> tuple[PartialFineTune, str]:
    encoder, _ = build_ijepa_encoder(args.model, args.ckpt)
    if args.finetuned is None:
        return PartialFineTune(IJEPABackbone(encoder), len(CIFAR10_CLASSES), trainable_blocks=0), args.model
    state = torch.load(args.finetuned, map_location="cpu")
    if state["model"] != args.model:
        raise ValueError(f"{args.finetuned} fine-tuned {state['model']}, not {args.model}.")
    model = PartialFineTune(IJEPABackbone(encoder), len(CIFAR10_CLASSES), trainable_blocks=state["trainable_blocks"])
    missing, unexpected = model.load_state_dict({k: v.float() for k, v in state["state_dict"].items()}, strict=False)
    if unexpected or any(name in missing for name in state["state_dict"]):
        raise ValueError(f"Checkpoint does not match the model: unexpected {unexpected}.")
    return model, f"{args.model}_finetuned"


@torch.no_grad()
def encode(model: PartialFineTune, subset: Rendered, args) -> torch.Tensor:
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False,
                        pin_memory=args.device.startswith("cuda"))
    return torch.cat([model.features(images.to(args.device, non_blocking=True)).cpu() for images in loader])


def fit_probe(train_x, train_y, eval_x, eval_y, args) -> dict:
    parameters: dict = {}
    _, convergence = fit_logistic_probe(train_x, train_y, eval_x, eval_y, num_classes=len(CIFAR10_CLASSES),
                                        l2=args.l2, parameters=parameters)
    if not convergence["converged"]:
        print("[WARN] A logistic probe did not converge.", flush=True)
    return parameters


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return round(100 * float((logits.argmax(dim=1) == labels).double().mean()), 2)


def head_effect(clean_logits: torch.Tensor, line_logits: torch.Tensor, labels: torch.Tensor, color: int) -> dict:
    """How a line of ``color`` changes a head's predictions; the pull is measured on other classes' images."""

    changed = clean_logits.argmax(dim=1) != line_logits.argmax(dim=1)
    others = labels != color
    clean_log_p = torch.log_softmax(clean_logits.double(), dim=1)[others, color]
    line_log_p = torch.log_softmax(line_logits.double(), dim=1)[others, color]
    return {
        "accuracy_clean": accuracy(clean_logits, labels),
        "accuracy_line": accuracy(line_logits, labels),
        "predictions_changed": round(100 * float(changed.double().mean()), 2),
        "color_class_log_prob_change": round(float((line_log_p - clean_log_p).mean()), 4),
        "now_color_class": round(100 * float(((line_logits[others].argmax(dim=1) == color)
                                              & (clean_logits[others].argmax(dim=1) != color)).double().mean()), 2),
    }


def shift_report(clean, lined, colors, pair_distance, bases, heads, labels, color: int | None) -> dict:
    """Every per-colour measure for paired ``clean`` and ``lined`` features; ``color`` None for own colours."""

    shift = lined.double() - clean.double()
    report = {
        "cosine": round(float(cosine_rows(clean, lined).mean()), 4),
        "relative_shift": round(float((shift.norm(dim=1) / clean.double().norm(dim=1)).mean()), 4),
        "shift_over_pair": round(float(shift.norm(dim=1).mean()) / pair_distance, 4),
        "in_color_probe": round(share_in_subspace(shift, bases["color_probe"]), 4),
        "in_class_probe": round(share_in_subspace(shift, bases["class_probe"]), 4),
        "common_direction": round(explained_by_attribute(shift, colors), 4),
    }
    if color is not None:
        report.update({name: head_effect(head(clean), head(lined), labels, color) for name, head in heads.items()})
    return report


def geometry(clean, lined, labels, colors, heads_and_probes: dict, k: int, device: str) -> dict:
    clean_nn = nearest_neighbours(clean.to(device), k)
    lined_nn = nearest_neighbours(lined.to(device), k)
    return {
        "linear_cka": round(linear_cka(clean, lined), 4),
        "neighbour_overlap": round(neighbour_overlap(clean_nn, lined_nn), 4),
        "neighbours_same_class": {"clean": round(neighbour_agreement(clean_nn, labels), 4),
                                  "line": round(neighbour_agreement(lined_nn, labels), 4)},
        "neighbours_same_line_color": {"clean": round(neighbour_agreement(clean_nn, colors), 4),
                                       "line": round(neighbour_agreement(lined_nn, colors), 4)},
        "effective_rank": {"clean": round(effective_rank(clean), 1), "line": round(effective_rank(lined), 1)},
        "accuracy": heads_and_probes,
    }


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    start = time.time()
    torch.manual_seed(args.seed)
    dataset = SpurCIFAR10Dataset.from_config(SpurCIFAR10Config(root_dir=str(args.data_folder)))
    _, _, transform = dataset_transforms(IJEPA_SPECS[args.model].image_size, IMAGENET_MEAN, IMAGENET_STD)
    model, arm = build_encoder(args)
    model = model.to(args.device).eval()
    output_dir = run_directory(args.seed, args.study, arm, args.attempt_id)
    print(f"[results] Shift JSON: {output_dir / 'shift.json'}", flush=True)

    split = {name: torch.as_tensor(dataset.get_subset(name).indices) for name in ("val", "test")}
    if args.limit:
        split = {name: indices[: args.limit] for name, indices in split.items()}
    labels = {name: dataset.y_array[indices] for name, indices in split.items()}
    colors = {name: dataset.metadata_array[indices, 0] for name, indices in split.items()}

    def features(name: str, color) -> torch.Tensor:
        t0 = time.time()
        result = encode(model, Rendered(dataset, split[name], transform, color), args)
        print(f"[INFO] encoded {name} with line {color}: {len(result)} images in {time.time() - t0:.0f} s", flush=True)
        return result

    val_clean, val_line = features("val", None), features("val", ASSIGNED)
    test_clean = features("test", None)
    class_probe = fit_probe(val_clean, labels["val"], test_clean, labels["test"], args)
    color_probe = fit_probe(val_line, colors["val"], test_clean, colors["test"], args)
    line_class_probe = fit_probe(val_line, labels["val"], test_clean, labels["test"], args)
    bases = {"class_probe": probe_subspace(class_probe), "color_probe": probe_subspace(color_probe)}
    heads = {"class_probe": lambda x: logistic_logits(class_probe, x)}
    if args.finetuned is not None:
        heads["finetuned_head"] = lambda x: model.head(x.float().to(args.device)).detach().float().cpu()
    pair_distance = random_pair_distance(test_clean, args.pairs, torch.Generator().manual_seed(args.seed))

    per_color, test_line = {}, torch.empty_like(test_clean)
    for color, name in enumerate(CIFAR10_CLASSES):
        lined = features("test", color)
        rows = colors["test"] == color
        test_line[rows] = lined[rows]
        per_color[f"{name}_color"] = shift_report(test_clean, lined, torch.full_like(colors["test"], color),
                                                  pair_distance, bases, heads, labels["test"], color)
        print(f"[INFO] {name}_color: {per_color[f'{name}_color']}", flush=True)

    accuracies = {
        "class_probe_fit_clean": {"clean": accuracy(heads["class_probe"](test_clean), labels["test"]),
                                  "line": accuracy(heads["class_probe"](test_line), labels["test"])},
        "class_probe_fit_line": {"clean": accuracy(logistic_logits(line_class_probe, test_clean), labels["test"]),
                                 "line": accuracy(logistic_logits(line_class_probe, test_line), labels["test"])},
        "color_probe": {"clean": accuracy(logistic_logits(color_probe, test_clean), colors["test"]),
                        "line": accuracy(logistic_logits(color_probe, test_line), colors["test"])},
    }
    if "finetuned_head" in heads:
        accuracies["finetuned_head"] = {"clean": accuracy(heads["finetuned_head"](test_clean), labels["test"]),
                                        "line": accuracy(heads["finetuned_head"](test_line), labels["test"])}
    feature_dim = test_clean.shape[1]
    payload = {
        "schema": SCHEMA,
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "arm": arm,
        "images": {name: len(indices) for name, indices in split.items()},
        "feature_dim": feature_dim,
        "mean_pair_distance": round(pair_distance, 4),
        "random_subspace": round((len(CIFAR10_CLASSES) - 1) / feature_dim, 4),
        "own_color": shift_report(test_clean, test_line, colors["test"], pair_distance, bases, heads,
                                  labels["test"], None),
        "per_color": per_color,
        "geometry": geometry(test_clean, test_line, labels["test"], colors["test"], accuracies,
                             args.neighbours, args.device),
        "seconds": round(time.time() - start, 1),
    }
    path = atomic_write_json(output_dir / "shift.json", payload)
    print(f"[INFO] own colour: {payload['own_color']}", flush=True)
    print(f"[INFO] geometry: {payload['geometry']}", flush=True)
    print(f"[results] Wrote {path}", flush=True)
    return path


if __name__ == "__main__":
    main()
