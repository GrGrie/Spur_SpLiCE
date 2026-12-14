"""Frozen gates of the structural I-JEPA pilot (ideas 2 and 3); diagnostics only, no training.

    python -m cospro.cli.ijepa_structural_gate --idea 2 --a_run <A run.json> --data_folder ~/Datasets
    python -m cospro.cli.ijepa_structural_gate --idea 3 --a_run <A run.json> --data_folder ~/Datasets

The panel is deterministic and drawn from the official ``train`` split only: hosts and donors of the fit
and verify splits come from four disjoint pools of one seeded permutation. Each pair has a chosen block,
a near and a far edit of equal area with the same donor and a repeated no-op
(``cospro.methods.drift_subspace``). Only images are read; labels, groups and metadata are never loaded.

Idea 2 reads frozen A's EMA target tokens. Idea 3 reads full-image online (context) encoder tokens of the
official initialization and of frozen A, fits the rank-8 basis on the fit split of ``--fit_model``,
verifies it on the disjoint verify split at both models against Haar-random bases and saves the frozen
basis with its normalization, panel receipts and model fingerprints. Frozen A is a diagnostic reference
here and never initializes training.

Output: ``outputs/seeds/<study>/seed_<NN>/<model>_<dataset>_idea<N>_gate/<attempt>/gate.json`` and, for
idea 3, ``<scratch>/features/Spur_SpLiCE/<study>/seed_<NN>/.../drift_basis.pt``. Missing or invalid evidence
(for example an absent A checkpoint) writes a failed gate with the reason. Nothing is overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import torch
from torchvision import transforms

from cospro.cli.ijepa_continued_pretraining import autocast, pair
from cospro.data.registry import canonical_dataset_name, dataset_class
from cospro.methods.context_invariance import apply_continued_state
from cospro.methods.drift_subspace import (
    BLOCK_SCALE, BOOTSTRAP, EDIT_SHAPE, FAR_GAP, IDEA2_RULE, IDEA3_RULE, RANK, REG, build_panels,
    generalized_top_basis, panel_deltas, second_moment,
)
from cospro.methods.structural_gates import idea2_gate, idea3_gate, subspace_statistics
from cospro.models.ijepa import IJEPA_MODEL_NAMES, IJEPA_SPECS, build_ijepa_world_model
from cospro.tracking.artifacts import atomic_write_json, run_directory, scratch_binary_directory, sha256_file

SCHEMA = "ijepa-structural-gate-v1"
FEATURE_BRANCH = {2: "ema_target_encoder_full_image_last_norm", 3: "online_context_encoder_full_image_last_norm"}
NORMALIZATION = "layer_norm_per_token_no_affine_fp32"
DEFAULT_A_RUN = ("outputs/seeds/ijepa_cross_context/seed_00/ijepa_vith14_in1k_waterbirds_plain/job25931387/"
                 "run.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--idea", type=int, required=True, choices=(2, 3))
    parser.add_argument("--a_run", type=Path, default=Path(DEFAULT_A_RUN),
                        help="run.json of the plain reference A; its checkpoint is read frozen.")
    parser.add_argument("--dataset", default="waterbirds")
    parser.add_argument("--model", default="ijepa_vith14_in1k", choices=IJEPA_MODEL_NAMES)
    parser.add_argument("--ckpt", default="", help="Official I-JEPA checkpoint; empty downloads it to scratch.")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--hosts_per_split", type=int, default=256)
    parser.add_argument("--panel_seed", type=int, default=0)
    parser.add_argument("--block_scale", type=pair, default=BLOCK_SCALE)
    parser.add_argument("--edit_shape", type=int, nargs=2, default=list(EDIT_SHAPE))
    parser.add_argument("--far_gap", type=int, default=FAR_GAP)
    parser.add_argument("--rank", type=int, default=RANK)
    parser.add_argument("--reg", type=float, default=REG)
    parser.add_argument("--fit_model", default="official_init", choices=("official_init", "frozen_a"))
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    parser.add_argument("--verify_a_sha", action=argparse.BooleanOptionalAction, default=True,
                        help="Recompute the SHA-256 of A's checkpoint against its run.json record.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0, help="Seed of the training runs this gate decides.")
    parser.add_argument("--study", default="ijepa_structural_gate")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    args.dataset = canonical_dataset_name(args.dataset)
    args.edit_shape = tuple(args.edit_shape)
    return args


def gate_arm(args) -> str:
    return f"{args.model}_{args.dataset}_idea{args.idea}_gate"


def parameter_fingerprint(module: torch.nn.Module) -> str:
    """SHA-256 over the names, dtypes, shapes and bytes of a module's state."""

    hasher = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        hasher.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}".encode())
        hasher.update(tensor.view(torch.uint8).numpy().tobytes())
    return hasher.hexdigest()


def check_a_run(args) -> dict:
    """Read and validate the A reference; raise ``ValueError`` with the reason when it is unusable."""

    if not args.a_run.is_file():
        raise ValueError(f"A run.json {args.a_run} is missing")
    record = json.loads(args.a_run.read_text(encoding="utf-8"))
    config = record.get("config", {})
    problems = []
    if not str(record.get("arm", "")).endswith("_plain") or config.get("arm") != "plain":
        problems.append(f"arm {record.get('arm')!r} is not the plain reference")
    if config.get("model") != args.model:
        problems.append(f"model {config.get('model')!r} != {args.model!r}")
    if canonical_dataset_name(record.get("dataset", "")) != args.dataset:
        problems.append(f"dataset {record.get('dataset')!r} != {args.dataset!r}")
    if config.get("block_aux", "none") != "none" or config.get("drift_basis"):
        problems.append("A carries a structural auxiliary")
    checkpoint = record.get("checkpoint")
    if not checkpoint or not Path(checkpoint).is_file():
        problems.append(f"checkpoint {checkpoint!r} is missing")
    if problems:
        raise ValueError("; ".join(problems))
    attest = record.get("checkpoint_record") or {}
    sha = None
    if args.verify_a_sha:
        sha = sha256_file(checkpoint)
        if attest.get("sha256") and attest["sha256"] != sha:
            raise ValueError(f"A checkpoint SHA-256 {sha[:16]} differs from its record {attest['sha256'][:16]}")
    return {"run_json": str(args.a_run), "arm": record["arm"], "checkpoint": checkpoint, "sha256": sha,
            "recorded_sha256": attest.get("sha256"), "bytes": Path(checkpoint).stat().st_size,
            "seed": config.get("seed"), "epochs": config.get("epochs"), "steps": record.get("steps")}


def load_images(split, positions: torch.Tensor, transform) -> torch.Tensor:
    """Images of the train split at ``positions``; only ``get_input`` is called."""

    dataset, indices = split.dataset, split.indices
    return torch.stack([transform(dataset.get_input(int(indices[int(position)]))) for position in positions])


def token_function(encoder, device: str):
    def run(images: torch.Tensor) -> torch.Tensor:
        with autocast(device):
            return encoder.patch_tokens(images.to(device))
    return run


def encoder_of(args, which: str, a_info: dict | None, part: str):
    """The frozen ``part`` encoder (``target`` or ``context``) of the official model or of frozen A."""

    target, context, predictor = build_ijepa_world_model(args.model, args.ckpt)
    if which == "frozen_a":
        apply_continued_state((target, context, predictor), a_info["checkpoint"])
    encoder = target if part == "target" else context
    del predictor
    fingerprint = parameter_fingerprint(encoder)
    encoder = encoder.to(args.device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder, fingerprint


def run_gate(args, payload: dict, output_dir: Path) -> dict:
    a_info = check_a_run(args)
    payload["a_reference"] = a_info
    adapter_class = dataset_class(args.dataset)
    dataset = adapter_class(str(args.data_folder))
    spec = IJEPA_SPECS[args.model]
    transform = transforms.Compose([
        transforms.Resize((spec.image_size, spec.image_size)), transforms.ToTensor(),
        transforms.Normalize(mean=adapter_class.mean, std=adapter_class.std)])
    split = dataset.get_subset("train")
    grid = spec.image_size // spec.patch_size
    panels = build_panels(len(split.indices), args.hosts_per_split, args.panel_seed, grid, args.block_scale,
                          args.edit_shape, args.far_gap)
    payload["panel"] = {name: panel.receipt() for name, panel in panels.items()}
    images = {name: (load_images(split, panel.hosts, transform), load_images(split, panel.donors, transform))
              for name, panel in panels.items()}

    def deltas(encoder, name):
        hosts, donors = images[name]
        if not len(panels[name]):
            raise ValueError(f"the {name} panel has no pairs: {panels[name].receipt()['skips'][:3]}")
        result = panel_deltas(token_function(encoder, args.device), hosts, donors, panels[name], spec.patch_size,
                              args.batch_size, args.device)
        broken = sum(not bool(torch.isfinite(delta).all()) for values in result.values() for delta in values)
        if broken:
            raise ValueError(f"{broken} non-finite feature deltas on the {name} panel")
        return result

    if args.idea == 2:
        encoder, fingerprint = encoder_of(args, "frozen_a", a_info, "target")
        payload["fingerprints"] = {"frozen_a_target": fingerprint}
        merged = {key: [] for key in ("near", "far", "noop")}
        for name in panels:
            for key, values in deltas(encoder, name).items():
                merged[key] += values
        return idea2_gate(merged, IDEA2_RULE, args.bootstrap, args.panel_seed)

    fingerprints, verify, fit_deltas = {}, {}, None
    for which in ("official_init", "frozen_a"):
        encoder, fingerprints[f"{which}_context"] = encoder_of(args, which, a_info, "context")
        verify[which] = deltas(encoder, "verify")
        if which == args.fit_model:
            fit_deltas = deltas(encoder, "fit")
        del encoder
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    payload["fingerprints"] = fingerprints
    basis, eigenvalues = generalized_top_basis(second_moment(fit_deltas["far"]), second_moment(fit_deltas["near"]),
                                               args.rank, args.reg)
    rule = dict(IDEA3_RULE, rank=args.rank)
    result = idea3_gate(verify, basis, rule, args.bootstrap, args.panel_seed)
    result["fit"] = {"model": args.fit_model, "split": "fit", "generalized_eigenvalues": eigenvalues.tolist(),
                     "selected_on_fit": subspace_statistics(fit_deltas, basis, with_ci=False)}
    identity = {"study": args.study, "seed": args.seed, "arm": gate_arm(args), "attempt_id": args.attempt_id}
    basis_path = scratch_binary_directory("features", identity) / "drift_basis.pt"
    if basis_path.exists():
        raise FileExistsError(f"{basis_path} exists; choose another --attempt_id.")
    basis_path.parent.mkdir(parents=True, exist_ok=True)
    verify_panel = panels["verify"]
    torch.save({"schema": SCHEMA, "basis": basis, "dim": basis.shape[0], "rank": basis.shape[1], "reg": args.reg,
                "generalized_eigenvalues": eigenvalues, "normalization": NORMALIZATION,
                "feature_branch": FEATURE_BRANCH[3], "positions": "chosen_block",
                "stop_gradient": "clean tokens detached; edited tokens carry gradient",
                "fit_model": args.fit_model, "fit_split": payload["panel"]["fit"],
                "verify_panel": {"hosts": verify_panel.hosts, "donors": verify_panel.donors,
                                 "chosen": verify_panel.chosen, "near": verify_panel.near, "far": verify_panel.far},
                "geometry": {"block_scale": list(args.block_scale), "edit_shape": list(args.edit_shape),
                             "far_gap": args.far_gap, "grid": grid, "patch_size": spec.patch_size},
                "panel_seed": args.panel_seed, "fingerprints": fingerprints, "a_reference": a_info,
                "gate_passed": bool(result["passed"]), "dataset": args.dataset, "model": args.model}, basis_path)
    result["basis"] = {"path": str(basis_path), "sha256": sha256_file(basis_path), "rank": basis.shape[1],
                       "dim": basis.shape[0], "normalization": NORMALIZATION, "feature_branch": FEATURE_BRANCH[3]}
    print(f"[results] Saved basis {basis_path}", flush=True)
    return result


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    output_dir = run_directory(args.seed, args.study, gate_arm(args), args.attempt_id)
    path = output_dir / "gate.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; choose another --attempt_id.")
    print(f"[results] Gate JSON: {path}", flush=True)
    started = time.time()
    payload = {"schema": SCHEMA, "idea": args.idea, "gate_flag": f"pass_idea{args.idea}",
               "config": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
               "feature_branch": FEATURE_BRANCH[args.idea], "normalization": NORMALIZATION,
               "labels_used": False, "metadata_used": False, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    try:
        result = run_gate(args, payload, output_dir)
        payload["result"] = result
        payload["status"] = "passed" if result["passed"] else "failed"
        payload["reasons"] = result["reasons"]
    except (ValueError, FileNotFoundError, KeyError, RuntimeError) as error:
        payload["result"] = None
        payload["status"] = "invalid"
        payload["reasons"] = [f"invalid_evidence: {error}"]
        payload["traceback"] = traceback.format_exc()
        print(payload["traceback"], flush=True)
    payload[f"pass_idea{args.idea}"] = payload["status"] == "passed"
    payload["seconds"] = round(time.time() - started, 1)
    atomic_write_json(path, payload)
    print(f"[results] idea {args.idea} gate {payload['status']}: {payload['reasons'] or 'all rules hold'}", flush=True)
    print(f"[results] Wrote {path}", flush=True)
    return path


def gate_status(path: Path, idea: int) -> tuple[str, str]:
    """``passed``, ``failed`` (a valid negative or inconclusive result) or ``invalid``, with the reason.

    ``invalid`` covers a missing or unreadable file, a gate of another idea and any record whose evidence
    did not complete (``status`` invalid, no result, or a flag that disagrees with the status).
    """

    if not path or not str(path).strip() or not Path(path).is_file():
        return "invalid", f"gate file {path!r} is missing"
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:
        return "invalid", f"{path} is unreadable: {error}"
    if record.get("schema") != SCHEMA or record.get("idea") != idea:
        return "invalid", f"{path} is not an idea-{idea} gate"
    status, flag = record.get("status"), record.get(f"pass_idea{idea}")
    if status == "passed" and flag is True and record.get("result"):
        return "passed", "passed"
    if status == "failed" and flag is False and record.get("result"):
        return "failed", f"idea-{idea} gate failed: {record.get('reasons')}"
    return "invalid", f"idea-{idea} gate {status}: {record.get('reasons')}"


def gate_passed(path: Path, idea: int) -> tuple[bool, str]:
    """Whether ``path`` is a passed gate of ``idea``; the second value is the reason when it is not."""

    status, reason = gate_status(path, idea)
    return status == "passed", reason


if __name__ == "__main__":
    main()
