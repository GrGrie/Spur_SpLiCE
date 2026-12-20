"""Effective rank and other spectrum measures of I-JEPA teachers (EMA target encoders) on Spur-CIFAR10 images.

    python -m cospro.cli.ijepa_teacher_rank --run <continued run.json> [--run ...] \\
        [--scratch_run <scratch run.json> ...] --data_folder ~/Datasets

Teachers: the official frozen ViT-H/14 (``--reference``, default on), the continued arms of
``cospro.cli.ijepa_cifar_line_train`` (``--run``) and the from-scratch runs of
``cospro.cli.ijepa_scratch_train`` on Spur-CIFAR10 (``--scratch_run``). Each reads its own input format:
224 px with ImageNet statistics for ViT-H, the run's image size and CIFAR statistics for a scratch run.

Panels: ``--images`` images of ``--split`` (equal per class, seed 0), once clean and once with their dataset
pattern (the two-line Spur-CIFAR10 pattern, colour independent of the class on val and test). For every
teacher and panel: ``cospro.evaluation.rank_metrics.spectrum_metrics`` of the mean-pooled image vectors and
of the patch tokens of the first ``--token_images`` images. Continued arms trained before the two-line
dataset saw the one-line pattern; their clean panel is unaffected.

Outputs: ``outputs/reports/ijepa_teacher_rank/<attempt>/results.json`` and ``summary.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from cospro.cli import ijepa_cifar_line_compare as compare_cli
from cospro.data.base import IMAGENET_MEAN, IMAGENET_STD
from cospro.data.spur_cifar10 import CIFAR10_MEAN, CIFAR10_STD, SpurCIFAR10Config, SpurCIFAR10Dataset
from cospro.evaluation.rank_metrics import teacher_rank_report
from cospro.methods.cifar_line_pair import select_eval_ids
from cospro.models.ijepa import IJEPAEncoder, build_ijepa_world_model
from cospro.models.ijepa_scratch import scratch_spec
from cospro.tracking.artifacts import atomic_write_json, report, sha256_file

SCHEMA = "ijepa-teacher-rank-v1"
STUDY = "ijepa_teacher_rank"
PANELS = ("clean", "pattern")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, action="append", default=[], help="Continued-arm run.json; repeatable.")
    parser.add_argument("--scratch_run", type=Path, action="append", default=[], help="Scratch run.json; repeatable.")
    parser.add_argument("--reference", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--model", default="ijepa_vith14_in1k")
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--images", type=int, default=2000, help="Panel size (equal per class).")
    parser.add_argument("--token_images", type=int, default=256)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("--device cuda but no GPU is visible; this run never falls back to CPU.")
    if not (args.run or args.scratch_run or args.reference):
        parser.error("nothing to measure: give --run, --scratch_run or --reference.")
    return args


class PanelImages(Dataset):
    def __init__(self, dataset, ids: np.ndarray, patterns: np.ndarray | None, transform) -> None:
        self.dataset, self.ids, self.patterns, self.transform = dataset, ids, patterns, transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, row: int) -> torch.Tensor:
        pattern = None if self.patterns is None else int(self.patterns[row])
        return self.transform(self.dataset.render(int(self.ids[row]), pattern))


def load_scratch_teacher(path: Path) -> tuple[IJEPAEncoder, dict]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("dataset") != "spur_cifar10" or record.get("status") != "complete":
        raise ValueError(f"{path}: not a complete Spur-CIFAR10 scratch run")
    checkpoint = Path(record["checkpoint_record"]["path"])
    if sha256_file(checkpoint) != record["checkpoint_record"]["sha256"]:
        raise ValueError(f"{checkpoint}: SHA-256 differs from {path}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder = IJEPAEncoder(scratch_spec(saved["arch"], saved["image_size"], saved["patch_size"]))
    encoder.load_state_dict(saved["state"]["target_encoder"], strict=True)
    return encoder.eval(), {"run": str(path), "arm": record["arm"], "kind": "scratch"}


@torch.no_grad()
def measure(encoder: IJEPAEncoder, dataset, ids, patterns, mean, std, args) -> dict:
    size = encoder.spec.image_size
    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(mean, std)])
    encoder = encoder.to(args.device)
    out = {}
    for panel in PANELS:
        loader = DataLoader(PanelImages(dataset, ids, patterns if panel == "pattern" else None, transform),
                            batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
        pooled, tokens, seen = [], [], 0
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.device.startswith("cuda")):
                features = encoder.patch_tokens(batch.to(args.device)).float()
            pooled.append(features.mean(dim=1).cpu())
            if seen < args.token_images:
                tokens.append(features[: args.token_images - seen].cpu())
                seen += len(tokens[-1])
        out[panel] = teacher_rank_report(torch.cat(pooled), torch.cat(tokens), max_tokens=args.max_tokens)
    encoder.cpu()
    return out


def summary_markdown(results: dict) -> str:
    lines = ["# I-JEPA teacher spectrum on Spur-CIFAR10", "",
             f"{results['images']} {results['split']} images (equal per class); token spectrum from "
             f"{results['token_images']} images. Clean = CIFAR-10 pixels, pattern = the two-line Spur-CIFAR10 "
             "pattern of the split (independent of the class).", "",
             "| teacher | panel | dim | eff. rank (image) | RankMe (image) | alpha-ReQ | top-1 share | eff. rank (token) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, entry in results["teachers"].items():
        for panel in PANELS:
            image, token = entry["spectrum"][panel]["image"], entry["spectrum"][panel]["token"]
            lines.append(f"| {name} | {panel} | {image['dim']} | {image['effective_rank']} | {image['rankme']} | "
                         f"{image['alpha_req']} | {image['top1_share']} | {token['effective_rank']} |")
    lines += ["", "Effective rank: exp entropy of the normalized covariance eigenvalues (Roy and Vetterli). RankMe: "
              "exp entropy of the L1-normalized singular values (Garrido et al.). alpha-ReQ: power-law decay of "
              "the eigenvalues (higher = faster decay, fewer directions used)."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    started = time.time()
    out_dir = report(STUDY, args.attempt_id)
    if (out_dir / "results.json").exists():
        raise FileExistsError(f"{out_dir / 'results.json'} exists; choose another --attempt_id.")
    print(f"[results] Report directory: {out_dir}", flush=True)
    dataset = SpurCIFAR10Dataset.from_config(SpurCIFAR10Config(root_dir=str(args.data_folder)))
    ids = np.asarray(dataset.get_subset(args.split).indices, dtype=np.int64)
    labels = dataset.y_array[torch.as_tensor(ids)].numpy()
    ids = select_eval_ids(ids, labels, args.images // 10, seed=0)
    patterns = dataset.metadata_array[torch.as_tensor(ids), 0].numpy()

    teachers: dict[str, dict] = {}
    if args.reference or args.run:
        official, _, _ = build_ijepa_world_model(args.model, args.ckpt)
        if args.reference:
            teachers["official_frozen"] = {"kind": "official", "spectrum": measure(
                official.eval(), dataset, ids, patterns, IMAGENET_MEAN, IMAGENET_STD, args)}
        for path in args.run:
            overlay = (json.loads(path.read_text(encoding="utf-8")).get("overlay") or {}).get("overlay")
            arm = compare_cli.load_arm(path, overlay)
            encoder, changed = compare_cli.target_with_state(official, arm["state"])
            teachers[f"continued_{overlay}_{arm['record']['arm']}_{path.parent.name}"] = {
                "kind": "continued", "run": str(path), "changed_tensors": changed,
                "spectrum": measure(encoder, dataset, ids, patterns, IMAGENET_MEAN, IMAGENET_STD, args)}
            del encoder
    for path in args.scratch_run:
        encoder, info = load_scratch_teacher(path)
        teachers[f"scratch_{info['arm']}_{path.parent.name}"] = info | {
            "spectrum": measure(encoder, dataset, ids, patterns, CIFAR10_MEAN, CIFAR10_STD, args)}

    results = {"schema": SCHEMA, "split": args.split, "images": int(len(ids)), "token_images": args.token_images,
               "teachers": teachers, "attempt_id": args.attempt_id, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "seconds": round(time.time() - started, 1)}
    atomic_write_json(out_dir / "results.json", results)
    (out_dir / "summary.md").write_text(summary_markdown(results), encoding="utf-8")
    print(f"[results] Wrote {out_dir / 'results.json'} and summary.md", flush=True)
    return out_dir / "results.json"


if __name__ == "__main__":
    main()
