"""Structural I-JEPA pilot: gate, bounded smoke test or gated training and probe for idea 2 or 3.

    python -m cospro.cli.ijepa_structural_pilot --idea 2 --mode gate  --a_run <A run.json>
    python -m cospro.cli.ijepa_structural_pilot --idea 3 --mode smoke --a_run <A run.json>
    python -m cospro.cli.ijepa_structural_pilot --idea 2 --mode pilot --a_run <A run.json> --use_wandb

``gate``   the frozen gate of the idea (``cospro.cli.ijepa_structural_gate``); diagnostics only.
``smoke``  a small-panel gate, then ``--smoke_steps`` training steps of the idea with no checkpoint, to
           measure GPU memory and check the pipeline. Writes into ``<study>_smoke`` studies; no probe.
``pilot``  the full gate; only if this idea's gate passed, continued pretraining from the official
           ViT-H/14 IN1K weights with A's settings and seed (``cospro.cli.ijepa_cross_context``, plain arm
           plus the idea's term), then the fixed mean-pool probe (``cospro.cli.ijepa_mean_probe``) of the
           newly saved checkpoint on validation. A failed, invalid or missing gate stops before training.

``--control`` trains the matched control instead of the treatment: the uncentred block term at matched
gradient scale (idea 2) or the Haar-random basis of the same rank (idea 3). Each idea reads only its own
gate flag. Frozen A is read by the gate and checked for matching settings; it never initializes training.

Output: ``outputs/seeds/<study>/seed_<NN>/<model>_<dataset>_idea<N>_<mode>[_control]/<attempt>/pilot.json``
with the Slurm job, git commit, commands and their hashes, gate decision, run.json and probe.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import torch

from cospro.cli.ijepa_structural_gate import DEFAULT_A_RUN, gate_passed
from cospro.data.registry import canonical_dataset_name
from cospro.models.ijepa import IJEPA_MODEL_NAMES
from cospro.tracking.artifacts import atomic_write_json, run_directory, sha256_file

SCHEMA = "ijepa-structural-pilot-v1"
MODES = ("gate", "smoke", "pilot")
#: Fixed pilot weights of the auxiliary terms; logged in every run.
DEFAULT_WEIGHT = {2: 0.1, 3: 1.0}
#: Settings the new run must share with A (the plain reference).
MATCHED_KEYS = ("model", "dataset", "seed", "epochs", "batch_size", "lr", "predictor_lr", "weight_decay",
                "warmup_epochs", "ema", "crop_scale", "trainable_blocks", "gradient_checkpointing", "ckpt")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--idea", type=int, required=True, choices=(2, 3))
    parser.add_argument("--mode", default="gate", choices=MODES)
    parser.add_argument("--control", action="store_true", help="Train the matched control instead of the treatment.")
    parser.add_argument("--weight", type=float, default=None, help="Auxiliary weight; default 0.1 (idea 2), 1.0 (3).")
    parser.add_argument("--a_run", type=Path, default=Path(DEFAULT_A_RUN))
    parser.add_argument("--dataset", default="waterbirds")
    parser.add_argument("--model", default="ijepa_vith14_in1k", choices=IJEPA_MODEL_NAMES)
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--data_folder", default=os.environ.get("DATA_FOLDER", ""))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hosts_per_split", type=int, default=256)
    parser.add_argument("--smoke_hosts", type=int, default=16)
    parser.add_argument("--smoke_steps", type=int, default=20)
    parser.add_argument("--drift_batch", type=int, default=8, help="Idea 3: images per batch in the drift branch.")
    parser.add_argument("--study", default="ijepa_structural_pilot")
    parser.add_argument("--gate_study", default="ijepa_structural_gate")
    parser.add_argument("--probe_study", default="ijepa_mean_probe")
    parser.add_argument("--attempt_id", default="local")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    args.dataset = canonical_dataset_name(args.dataset)
    if args.weight is None:
        args.weight = DEFAULT_WEIGHT[args.idea]
    if args.weight <= 0:
        parser.error("--weight must be positive")
    if args.mode == "smoke":
        args.study, args.gate_study = f"{args.study}_smoke", f"{args.gate_study}_smoke"
    return args


def common(args) -> list[str]:
    extra = ["--ckpt", args.ckpt] if args.ckpt else []
    return ["--dataset", args.dataset, "--model", args.model, "--data_folder", str(args.data_folder),
            "--device", args.device, *extra]


def gate_argv(args) -> list[str]:
    hosts = args.smoke_hosts if args.mode == "smoke" else args.hosts_per_split
    argv = ["--idea", str(args.idea), "--a_run", str(args.a_run), "--seed", str(args.seed), "--hosts_per_split",
            str(hosts), "--study", args.gate_study, "--attempt_id", args.attempt_id, *common(args)]
    if args.mode == "smoke":
        argv += ["--bootstrap", "200"]
    return argv


def train_argv(args, gate_path: Path, gate_record: dict) -> list[str]:
    argv = ["--arm", "plain", "--seed", str(args.seed), "--study", args.study, "--attempt_id", args.attempt_id,
            "--num_workers", str(args.num_workers), "--structural_gate", str(gate_path), *common(args)]
    if args.idea == 2:
        argv += ["--block_aux", "uncentered" if args.control else "centered", "--block_aux_weight", f"{args.weight:g}"]
    else:
        basis = ((gate_record.get("result") or {}).get("basis") or {}).get("path")
        if not basis:
            raise RuntimeError(f"gate {gate_path} holds no drift basis")
        argv += ["--drift_basis", basis, "--drift_basis_kind", "random" if args.control else "selected",
                 "--drift_weight", f"{args.weight:g}", "--drift_batch", str(args.drift_batch)]
    if args.mode == "smoke":
        argv += ["--max_steps", str(args.smoke_steps), "--epochs", "1", "--no-save_checkpoint", "--gate_override",
                 "smoke", "--stats_images", "16", "--drift_eval_every", "10", "--drift_eval_images", "8"]
    elif args.use_wandb:
        argv.append("--use_wandb")
    return argv


def check_matched_to_a(args, argv: list[str]) -> dict:
    """The new run's settings against A's run.json; raise on any difference."""

    from cospro.cli.ijepa_cross_context import parse_args as train_parse_args

    a_config = json.loads(args.a_run.read_text(encoding="utf-8"))["config"]
    new = vars(train_parse_args(argv))
    differences = {}
    for key in MATCHED_KEYS:
        if args.mode == "smoke" and key == "epochs":
            continue
        ours, theirs = new.get(key), a_config.get(key)
        if isinstance(ours, tuple):
            ours = list(ours)
        if ours != theirs:
            differences[key] = {"new": ours, "a": theirs}
    if differences:
        raise RuntimeError(f"settings differ from A: {differences}")
    return {key: new.get(key) if not isinstance(new.get(key), tuple) else list(new[key]) for key in MATCHED_KEYS}


def verified_run(run_json: Path | None) -> dict:
    """The new run's retained checkpoint, verified; raise instead of letting the probe fall back."""

    if not run_json or not str(run_json).strip() or not Path(run_json).is_file():
        raise RuntimeError(f"training produced no run.json ({run_json!r}); nothing is probed")
    record = json.loads(Path(run_json).read_text(encoding="utf-8"))
    checkpoint = record.get("checkpoint")
    attest = record.get("checkpoint_record") or {}
    if not checkpoint or not Path(checkpoint).is_file() or Path(checkpoint).stat().st_size == 0:
        raise RuntimeError(f"{run_json}: checkpoint {checkpoint!r} is missing or empty; nothing is probed")
    sha = sha256_file(checkpoint)
    if sha != attest.get("sha256"):
        raise RuntimeError(f"{run_json}: checkpoint SHA-256 {sha[:16]} differs from its record")
    return {"checkpoint": checkpoint, "sha256": sha, "bytes": Path(checkpoint).stat().st_size}


def run_gate(argv: list[str]) -> Path:
    from cospro.cli import ijepa_structural_gate

    return ijepa_structural_gate.main(argv)


def run_train(argv: list[str]) -> Path:
    from cospro.cli import ijepa_cross_context

    return ijepa_cross_context.main(argv)


def run_probe(argv: list[str]) -> Path:
    from cospro.cli import ijepa_mean_probe

    return ijepa_mean_probe.main(argv)


def argv_hash(argv: list[str]) -> str:
    return hashlib.sha256(json.dumps(argv).encode()).hexdigest()[:16]


def git_state() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                    text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def free_gpu() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    arm = f"{args.model}_{args.dataset}_idea{args.idea}_{args.mode}{'_control' if args.control else ''}"
    path = run_directory(args.seed, args.study, arm, args.attempt_id) / "pilot.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; choose another --attempt_id.")
    print(f"[results] Pilot record: {path}", flush=True)
    started = time.time()
    record = {"schema": SCHEMA, "idea": args.idea, "mode": args.mode, "control": args.control,
              "weight": args.weight, "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "git": git_state(),
              "config": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
              "labels_used_in_training": False}

    def save(decision: str, reason: str | None = None) -> Path:
        record.update(decision=decision, reason=reason, seconds=round(time.time() - started, 1))
        atomic_write_json(path, record)
        print(f"[results] idea {args.idea} {args.mode}: {decision}" + (f" ({reason})" if reason else ""), flush=True)
        return path

    command = gate_argv(args)
    gate_path = run_gate(command)
    free_gpu()
    passed, reason = gate_passed(gate_path, args.idea)
    gate_record = json.loads(Path(gate_path).read_text(encoding="utf-8")) if Path(gate_path).is_file() else {}
    record["gate"] = {"argv": command, "argv_sha256": argv_hash(command), "path": str(gate_path),
                      "sha256": sha256_file(gate_path) if gate_record else None, "status": gate_record.get("status"),
                      "flag": f"pass_idea{args.idea}", "passed": passed, "reason": reason}
    if args.mode == "gate":
        return save("gate_only", reason if not passed else None)
    if args.mode == "pilot" and not passed:
        return save("skipped", f"gate: {reason}")
    if args.idea == 3 and not ((gate_record.get("result") or {}).get("basis") or {}).get("path"):
        return save("skipped", f"no basis to train with; gate: {reason}")

    command = train_argv(args, Path(gate_path), gate_record)
    try:
        record["matched_to_a"] = check_matched_to_a(args, command)
    except (RuntimeError, OSError, KeyError, ValueError) as error:
        return save("skipped", f"invalid A reference for matching: {error}")
    record["train"] = {"argv": command, "argv_sha256": argv_hash(command)}
    save("training")
    try:
        return train_and_probe(args, command, record, save)
    except Exception as error:
        save("failed", f"{type(error).__name__}: {error}")
        raise


def train_and_probe(args, command: list[str], record: dict, save) -> Path:
    """Train with ``command``; in pilot mode verify the new checkpoint and probe it on validation."""

    run_json = run_train(command)
    free_gpu()
    record["train"]["run_json"] = str(run_json) if run_json else None
    if args.mode == "smoke":
        result = json.loads(Path(run_json).read_text(encoding="utf-8"))
        record["train"]["gpu_peak_memory_gb"] = result.get("gpu_peak_memory_gb")
        record["train"]["last_epoch"] = result["history"][-1]["train"] if result.get("history") else None
        record["train"]["drift_eval"] = (result.get("structural") or {}).get("drift_eval")
        return save("smoke_done")

    record["train"]["checkpoint"] = verified_run(run_json)
    command = ["--run_json", str(run_json), "--study", args.probe_study, "--attempt_id", args.attempt_id,
               "--data_folder", str(args.data_folder), "--num_workers", str(args.num_workers), "--device", args.device]
    if args.ckpt:
        command += ["--ckpt", args.ckpt]
    record["probe"] = {"argv": command, "argv_sha256": argv_hash(command)}
    save("probing")
    probe_json = run_probe(command)
    probe = json.loads(Path(probe_json).read_text(encoding="utf-8"))
    if probe.get("checkpoint") != record["train"]["checkpoint"]["checkpoint"]:
        raise RuntimeError(f"{probe_json} probed {probe.get('checkpoint')!r}, not the new checkpoint")
    record["probe"].update(path=str(probe_json), split=probe["eval_split"],
                           worst_group_accuracy=probe["result"]["worst_group_accuracy"],
                           accuracy=probe["result"]["accuracy"])
    return save("trained_and_probed")


if __name__ == "__main__":
    main()
