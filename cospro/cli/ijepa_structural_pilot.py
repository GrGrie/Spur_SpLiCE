"""Structural I-JEPA pilot: gate, smoke test, conditional pilot or full run for idea 2 or 3.

    python -m cospro.cli.ijepa_structural_pilot --idea 2 --mode gate  --a_run <A run.json>
    python -m cospro.cli.ijepa_structural_pilot --idea 3 --mode smoke --a_run <A run.json>
    python -m cospro.cli.ijepa_structural_pilot --idea 2 --mode pilot --a_run <A run.json> --use_wandb
    python -m cospro.cli.ijepa_structural_pilot --idea 2 --mode full  --a_run <A run.json> --use_wandb

``gate``   the frozen gate of the idea (``cospro.cli.ijepa_structural_gate``); diagnostics only.
``smoke``  a small-panel gate, then ``--smoke_steps`` training steps of the idea with no checkpoint, to
           measure GPU memory and check the pipeline. Writes into ``<study>_smoke`` studies; no probe.
``pilot``  conditional: the full gate; only if this idea's gate passed, 20-epoch continued pretraining
           from the official ViT-H/14 IN1K weights with A's settings and seed
           (``cospro.cli.ijepa_cross_context``, plain arm plus the idea's term), then the fixed mean-pool
           probe (``cospro.cli.ijepa_mean_probe``) of the newly saved checkpoint on validation. A valid
           negative or inconclusive gate is recorded and ends the job without training.
``full``   unconditional: the full gate, a disposable ``--smoke_steps`` GPU smoke run of the same command
           without checkpoint, then the 20-epoch run restarted from the official initialization (new
           model, new optimizer, RNG reseeded by the trainer) and the probe of that run's exact saved
           checkpoint. A valid negative or inconclusive gate is recorded and the run continues.

Two kinds of outcome are kept apart. A valid scientific result, positive, negative or inconclusive, is
recorded and the mode decides what follows. Broken evidence aborts the job with a non-zero exit and its
category in ``pilot.json``: ``invalid_diagnostic`` (gate crashed, wrong idea, non-finite features, no
basis), ``a_mismatch`` (A's checkpoint, settings or reference probe differ), ``smoke_failed``,
``nonfinite_loss``, ``training_error``, ``missing_checkpoint`` and ``probe_mismatch`` (the probe read
anything but the new checkpoint on validation). Nothing falls back to probing the official weights.

``--control`` trains the matched control instead of the treatment: the uncentred block term at matched
gradient scale (idea 2) or the Haar-random basis of the same rank (idea 3). Each idea reads only its own
gate. Frozen A is read by the gate and checked for matching settings; it never initializes training.

Output: ``outputs/seeds/<study>/seed_<NN>/<model>_<dataset>_idea<N>_<mode>[_control]/<attempt>/`` with
``pilot.json`` (Slurm job, git commit, commands and hashes, gate status, run.json, probe.json) and
``summary.md`` (diagnostic result and WGA outcome against A's probe, reported separately).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import torch

from cospro.cli.ijepa_structural_gate import DEFAULT_A_RUN, gate_status
from cospro.data.registry import canonical_dataset_name
from cospro.models.ijepa import IJEPA_MODEL_NAMES
from cospro.tracking.artifacts import atomic_write_json, run_directory, sha256_file

SCHEMA = "ijepa-structural-pilot-v2"
MODES = ("gate", "smoke", "pilot", "full")
#: Fixed pilot weights of the auxiliary terms; logged in every run.
DEFAULT_WEIGHT = {2: 0.1, 3: 1.0}
#: The mean-pool probe of A that the WGA outcome is compared with.
A_PROBE_JOB = "job25935725"
#: Settings the new run must share with A (the plain reference).
MATCHED_KEYS = ("model", "dataset", "seed", "epochs", "batch_size", "lr", "predictor_lr", "weight_decay",
                "warmup_epochs", "ema", "crop_scale", "trainable_blocks", "gradient_checkpointing", "ckpt")
ABORTS = ("invalid_diagnostic", "a_mismatch", "smoke_failed", "nonfinite_loss", "training_error",
          "missing_checkpoint", "probe_mismatch")


class PilotAbort(RuntimeError):
    """Broken evidence: the job stops with a non-zero exit and ``category`` in its record."""

    def __init__(self, category: str, message: str) -> None:
        if category not in ABORTS:
            raise ValueError(f"unknown abort category {category!r}")
        super().__init__(f"{category}: {message}")
        self.category = category


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--idea", type=int, required=True, choices=(2, 3))
    parser.add_argument("--mode", default="gate", choices=MODES)
    parser.add_argument("--control", action="store_true", help="Train the matched control instead of the treatment.")
    parser.add_argument("--weight", type=float, default=None, help="Auxiliary weight; default 0.1 (idea 2), 1.0 (3).")
    parser.add_argument("--a_run", type=Path, default=Path(DEFAULT_A_RUN))
    parser.add_argument("--a_probe", type=Path, default=None,
                        help=f"A's probe.json; default the mean-pool probe {A_PROBE_JOB} of A.")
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
    if args.weight <= 0 or args.smoke_steps < 1:
        parser.error("--weight and --smoke_steps must be positive")
    if args.a_probe is None:
        args.a_probe = Path(f"outputs/seeds/ijepa_mean_probe/seed_{args.seed:02d}/{args.model}_{args.dataset}_plain/"
                            f"{A_PROBE_JOB}/probe.json")
    args.smoke_study = f"{args.study}_smoke"
    if args.mode == "smoke":
        args.study, args.gate_study = args.smoke_study, f"{args.gate_study}_smoke"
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


def train_argv(args, gate_path: Path, gate_record: dict, stage: str = "main") -> list[str]:
    """The training command of ``stage``: ``smoke`` (bounded, unsaved) or ``main`` (20 epochs, saved)."""

    study = args.smoke_study if stage == "smoke" else args.study
    argv = ["--arm", "plain", "--seed", str(args.seed), "--study", study, "--attempt_id", args.attempt_id,
            "--num_workers", str(args.num_workers), "--structural_gate", str(gate_path), *common(args)]
    if args.idea == 2:
        argv += ["--block_aux", "uncentered" if args.control else "centered", "--block_aux_weight", f"{args.weight:g}"]
    else:
        basis = ((gate_record.get("result") or {}).get("basis") or {}).get("path")
        if not basis:
            raise PilotAbort("invalid_diagnostic", f"gate {gate_path} holds no drift basis")
        argv += ["--drift_basis", basis, "--drift_basis_kind", "random" if args.control else "selected",
                 "--drift_weight", f"{args.weight:g}", "--drift_batch", str(args.drift_batch)]
    if stage == "smoke":
        argv += ["--max_steps", str(args.smoke_steps), "--epochs", "1", "--no-save_checkpoint", "--gate_override",
                 "smoke", "--stats_images", "16", "--drift_eval_every", "10", "--drift_eval_images", "8"]
        return argv
    if args.mode == "full" and gate_record.get("status") == "failed":
        argv += ["--gate_override", "full"]
    if args.use_wandb:
        argv.append("--use_wandb")
    return argv


def check_matched_to_a(args, argv: list[str]) -> dict:
    """The new run's settings against A's run.json; raise ``PilotAbort`` on any difference."""

    from cospro.cli.ijepa_cross_context import parse_args as train_parse_args

    try:
        a_config = json.loads(args.a_run.read_text(encoding="utf-8"))["config"]
    except (OSError, KeyError, ValueError) as error:
        raise PilotAbort("a_mismatch", f"cannot read A's settings from {args.a_run}: {error}") from error
    new = vars(train_parse_args(argv))
    differences = {}
    for key in MATCHED_KEYS:
        if "--max_steps" in argv and key == "epochs":
            continue
        ours, theirs = new.get(key), a_config.get(key)
        if isinstance(ours, tuple):
            ours = list(ours)
        if ours != theirs:
            differences[key] = {"new": ours, "a": theirs}
    if differences:
        raise PilotAbort("a_mismatch", f"settings differ from A: {differences}")
    return {key: list(new[key]) if isinstance(new.get(key), tuple) else new.get(key) for key in MATCHED_KEYS}


def check_a_probe(args) -> dict:
    """A's reference probe must be the fixed protocol on validation of A's own checkpoint."""

    try:
        probe = json.loads(args.a_probe.read_text(encoding="utf-8"))
        a_run = json.loads(args.a_run.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PilotAbort("a_mismatch", f"A probe {args.a_probe} or run {args.a_run} unreadable: {error}") from error
    from cospro.cli.ijepa_mean_probe import SCHEMA as PROBE_SCHEMA

    problems = []
    if probe.get("schema") != PROBE_SCHEMA:
        problems.append(f"schema {probe.get('schema')!r}")
    if probe.get("checkpoint") != a_run.get("checkpoint"):
        problems.append(f"checkpoint {probe.get('checkpoint')!r} is not A's {a_run.get('checkpoint')!r}")
    if probe.get("arm") != a_run.get("arm"):
        problems.append(f"arm {probe.get('arm')!r} != {a_run.get('arm')!r}")
    if probe.get("eval_split") != "val":
        problems.append(f"split {probe.get('eval_split')!r}")
    protocol = probe.get("probe") or {}
    if protocol.get("readout") != "mean_of_patch_tokens" or protocol.get("fit_split") != "train":
        problems.append(f"protocol {protocol.get('readout')!r} on {protocol.get('fit_split')!r}")
    if problems:
        raise PilotAbort("a_mismatch", f"A probe {args.a_probe}: " + "; ".join(problems))
    return {"path": str(args.a_probe), "sha256": sha256_file(args.a_probe), "l2": protocol.get("l2"),
            "worst_group_accuracy": probe["result"]["worst_group_accuracy"]}


def finite_history(record: dict) -> bool:
    numbers = [value for epoch in record.get("history", []) for value in epoch.get("train", {}).values()]
    numbers += [value for entry in (record.get("structural") or {}).get("drift_eval", [])
                for block in entry.values() if isinstance(block, dict) for value in block.values()]
    return all(math.isfinite(value) for value in numbers if isinstance(value, (int, float)))


def check_smoke(run_json, steps: int) -> dict:
    """A smoke run counts only if it ran every step with finite values and saved nothing."""

    if not run_json or not Path(run_json).is_file():
        raise PilotAbort("smoke_failed", f"smoke run wrote no run.json ({run_json!r})")
    record = json.loads(Path(run_json).read_text(encoding="utf-8"))
    if record.get("steps") != steps:
        raise PilotAbort("smoke_failed", f"smoke ran {record.get('steps')} of {steps} steps")
    if record.get("checkpoint") is not None:
        raise PilotAbort("smoke_failed", f"smoke saved a checkpoint {record.get('checkpoint')!r}")
    if not finite_history(record):
        raise PilotAbort("nonfinite_loss", f"smoke run {run_json} logged non-finite values")
    return {"run_json": str(run_json), "steps": record["steps"], "gpu_peak_memory_gb": record.get("gpu_peak_memory_gb"),
            "last_epoch": record["history"][-1]["train"] if record.get("history") else None,
            "drift_eval": (record.get("structural") or {}).get("drift_eval")}


def verified_run(run_json) -> dict:
    """The new run's retained checkpoint, verified; raise instead of letting the probe fall back."""

    if not run_json or not str(run_json).strip() or not Path(run_json).is_file():
        raise PilotAbort("missing_checkpoint", f"training produced no run.json ({run_json!r}); nothing is probed")
    record = json.loads(Path(run_json).read_text(encoding="utf-8"))
    if not finite_history(record):
        raise PilotAbort("nonfinite_loss", f"{run_json} logged non-finite values")
    checkpoint = record.get("checkpoint")
    attest = record.get("checkpoint_record") or {}
    if not checkpoint or not Path(checkpoint).is_file() or Path(checkpoint).stat().st_size == 0:
        raise PilotAbort("missing_checkpoint", f"{run_json}: checkpoint {checkpoint!r} is missing or empty")
    sha = sha256_file(checkpoint)
    if sha != attest.get("sha256"):
        raise PilotAbort("missing_checkpoint", f"{run_json}: checkpoint SHA-256 {sha[:16]} differs from its record")
    return {"checkpoint": checkpoint, "sha256": sha, "bytes": Path(checkpoint).stat().st_size, "arm": record.get("arm"),
            "steps": record.get("steps")}


def check_probe(probe_json, run_json, trained: dict) -> dict:
    """The probe must have read exactly the new checkpoint on validation."""

    if not probe_json or not Path(probe_json).is_file():
        raise PilotAbort("probe_mismatch", f"the probe wrote no probe.json ({probe_json!r})")
    probe = json.loads(Path(probe_json).read_text(encoding="utf-8"))
    problems = []
    if not probe.get("checkpoint") or probe.get("checkpoint") != trained["checkpoint"]:
        problems.append(f"checkpoint {probe.get('checkpoint')!r} is not the new {trained['checkpoint']!r}")
    if probe.get("source_run") != str(run_json):
        problems.append(f"source run {probe.get('source_run')!r} is not {str(run_json)!r}")
    if probe.get("eval_split") != "val":
        problems.append(f"split {probe.get('eval_split')!r} is not val")
    if trained.get("arm") and probe.get("arm") != trained["arm"]:
        problems.append(f"arm {probe.get('arm')!r} is not {trained['arm']!r}")
    if problems:
        raise PilotAbort("probe_mismatch", f"{probe_json}: " + "; ".join(problems))
    return probe


def run_gate(argv: list[str]) -> Path:
    from cospro.cli import ijepa_structural_gate

    return ijepa_structural_gate.main(argv)


def run_train(argv: list[str]) -> Path:
    from cospro.cli import ijepa_cross_context

    return ijepa_cross_context.main(argv)


def run_probe(argv: list[str]) -> Path:
    from cospro.cli import ijepa_mean_probe

    return ijepa_mean_probe.main(argv)


def guarded_train(argv: list[str], failure: str) -> Path:
    """Run training; a non-finite loss and any other crash become aborts of their own category."""

    try:
        return run_train(argv)
    except FloatingPointError as error:
        raise PilotAbort("nonfinite_loss", str(error)) from error
    except PilotAbort:
        raise
    except Exception as error:  # noqa: BLE001 - every crash aborts with its message recorded
        raise PilotAbort(failure, f"{type(error).__name__}: {error}") from error
    finally:
        free_gpu()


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


def run_stages(args, record: dict, save) -> Path:
    command = gate_argv(args)
    record["gate"] = {"argv": command, "argv_sha256": argv_hash(command)}
    try:
        gate_path = run_gate(command)
    except Exception as error:  # noqa: BLE001
        raise PilotAbort("invalid_diagnostic", f"gate crashed: {type(error).__name__}: {error}") from error
    finally:
        free_gpu()
    status, reason = gate_status(gate_path, args.idea)
    gate_record = json.loads(Path(gate_path).read_text(encoding="utf-8")) if Path(gate_path).is_file() else {}
    record["gate"].update(path=str(gate_path), sha256=sha256_file(gate_path) if gate_record else None,
                          status=status, flag=f"pass_idea{args.idea}", passed=status == "passed", reason=reason,
                          reasons=gate_record.get("reasons"), result=gate_record.get("result"))
    if status == "invalid":
        raise PilotAbort("invalid_diagnostic", reason)
    if args.mode == "gate":
        return save("gate_only")
    if args.mode == "pilot" and status != "passed":
        return save("skipped", f"valid {status} gate: {reason}")

    record["matched_to_a"] = check_matched_to_a(args, train_argv(args, gate_path, gate_record, "main"))
    if args.mode == "full":
        record["a_probe"] = check_a_probe(args)
    if args.mode in ("smoke", "full"):
        command = train_argv(args, gate_path, gate_record, "smoke")
        record["smoke"] = {"argv": command, "argv_sha256": argv_hash(command)}
        save("smoke_running")
        record["smoke"].update(check_smoke(guarded_train(command, "smoke_failed"), args.smoke_steps))
        if args.mode == "smoke":
            return save("smoke_done")

    # The main run starts afresh: the trainer rebuilds the model from the official checkpoint, builds a new
    # optimizer and reseeds every generator, whatever the smoke run did before in this process.
    command = train_argv(args, gate_path, gate_record, "main")
    record["train"] = {"argv": command, "argv_sha256": argv_hash(command),
                       "gate_override": "full" if "--gate_override" in command else None}
    save("training")
    run_json = guarded_train(command, "training_error")
    record["train"]["run_json"] = str(run_json) if run_json else None
    record["train"]["checkpoint"] = trained = verified_run(run_json)

    command = ["--run_json", str(run_json), "--study", args.probe_study, "--attempt_id", args.attempt_id,
               "--data_folder", str(args.data_folder), "--num_workers", str(args.num_workers), "--device", args.device]
    if args.ckpt:
        command += ["--ckpt", args.ckpt]
    record["probe"] = {"argv": command, "argv_sha256": argv_hash(command)}
    save("probing")
    try:
        probe_json = run_probe(command)
    except Exception as error:  # noqa: BLE001
        raise PilotAbort("probe_mismatch", f"probe crashed: {type(error).__name__}: {error}") from error
    probe = check_probe(probe_json, run_json, trained)
    record["probe"].update(path=str(probe_json), sha256=sha256_file(probe_json), split=probe["eval_split"],
                           worst_group_accuracy=probe["result"]["worst_group_accuracy"],
                           accuracy=probe["result"]["accuracy"])
    record["comparison"] = compare_to_a(args, probe)
    return save("trained_and_probed")


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    arm = f"{args.model}_{args.dataset}_idea{args.idea}_{args.mode}{'_control' if args.control else ''}"
    directory = run_directory(args.seed, args.study, arm, args.attempt_id)
    path = directory / "pilot.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; choose another --attempt_id.")
    print(f"[results] Pilot record: {path}", flush=True)
    print(f"[results] Summary: {directory / 'summary.md'}", flush=True)
    started = time.time()
    record = {"schema": SCHEMA, "idea": args.idea, "mode": args.mode, "control": args.control,
              "weight": args.weight, "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "git": git_state(),
              "config": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
              "labels_used_in_training": False}

    def save(decision: str, reason: str | None = None, abort: str | None = None) -> Path:
        record.update(decision=decision, reason=reason, abort_category=abort, seconds=round(time.time() - started, 1))
        atomic_write_json(path, record)
        (directory / "summary.md").write_text(summary_markdown(record), encoding="utf-8")
        print(f"[results] idea {args.idea} {args.mode}: {decision}" + (f" ({reason})" if reason else ""), flush=True)
        return path

    try:
        return run_stages(args, record, save)
    except PilotAbort as error:
        save("aborted", str(error), error.category)
        raise


# --------------------------------------------------------------------------------------------- summary


def evaluation_labels(args, split: str):
    """Labels, group IDs and group names of ``split`` in index order, the order the probe reads it in."""

    from cospro.cli.ijepa_mean_probe import group_names
    from cospro.data.registry import dataset_class

    dataset = dataset_class(args.dataset)(str(args.data_folder))
    subset = dataset.get_subset(split)
    labels = torch.as_tensor(subset.y_array).long()
    groups, _ = dataset.grouper.metadata_to_group(torch.as_tensor(subset.metadata_array))
    return labels, groups.long(), group_names(dataset)


def compare_to_a(args, probe: dict) -> dict:
    """Per-group, overall and worst-group accuracy against A's probe; paired flips if the order verifies."""

    from cospro.cli.ijepa_mean_probe import score

    a_probe = json.loads(args.a_probe.read_text(encoding="utf-8"))
    new, old = probe["result"], a_probe["result"]
    names = list(dict.fromkeys([*old["groups"], *new["groups"]]))
    result = {"a_probe": str(args.a_probe), "a_probe_job": A_PROBE_JOB, "split": probe["eval_split"],
              "groups": {name: {"n_a": old["groups"].get(name, {}).get("n"), "n_new": new["groups"].get(name, {}).get("n"),
                                "a": old["groups"].get(name, {}).get("accuracy"),
                                "new": new["groups"].get(name, {}).get("accuracy")} for name in names},
              **{key: {"a": old[key], "new": new[key]} for key in
                 ("accuracy", "worst_group_accuracy", "group_mean_accuracy")}}
    for entry in [*result["groups"].values(), *(result[key] for key in
                                                ("accuracy", "worst_group_accuracy", "group_mean_accuracy"))]:
        entry["delta"] = (round(entry["new"] - entry["a"], 2) if entry.get("a") is not None
                          and entry.get("new") is not None else None)
    try:
        labels, groups, group_list = evaluation_labels(args, probe["eval_split"])
        mine, theirs = torch.tensor(probe["predictions"]), torch.tensor(a_probe["predictions"])
        problems = []
        if a_probe.get("eval_split") != probe["eval_split"] or a_probe.get("dataset") != probe.get("dataset"):
            problems.append("different split or dataset")
        if not len(mine) == len(theirs) == len(labels):
            problems.append(f"{len(mine)} / {len(theirs)} predictions for {len(labels)} images")
        else:
            for label, predictions, recorded in (("new", mine, new), ("A", theirs, old)):
                recomputed = score(predictions, labels, groups, group_list)
                if recomputed["groups"] != recorded["groups"] or recomputed["accuracy"] != recorded["accuracy"]:
                    problems.append(f"{label} group results do not recompute from the split in index order")
        if problems:
            result["paired"] = {"verified": False, "reason": "; ".join(problems)}
        else:
            right_new, right_a = mine == labels, theirs == labels
            paired = {"verified": True, "method": "both probes' recorded group counts and accuracies recompute "
                      "exactly from the validation labels in index order",
                      "wrong_to_right": int((~right_a & right_new).sum()),
                      "right_to_wrong": int((right_a & ~right_new).sum()), "images": len(labels), "groups": {}}
            for index, name in enumerate(group_list):
                members = groups == index
                paired["groups"][name] = {"wrong_to_right": int((~right_a & right_new & members).sum()),
                                          "right_to_wrong": int((right_a & ~right_new & members).sum())}
            result["paired"] = paired
    except Exception as error:  # noqa: BLE001 - the comparison reports why pairing is unavailable
        result["paired"] = {"verified": False, "reason": f"{type(error).__name__}: {error}"}
    return result


def _number(value, digits: int = 4) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _delta(value) -> str:
    return "–" if value is None else f"{value:+.2f}"


def diagnostic_lines(record: dict) -> list[str]:
    gate = record.get("gate") or {}
    lines = [f"- Gate status: **{gate.get('status', 'not run')}** (flag `{gate.get('flag')}`)",
             f"- Reasons: {', '.join(gate.get('reasons') or []) or 'all rules hold'}",
             f"- gate.json: `{gate.get('path')}`"]
    result = gate.get("result") or {}
    if record["idea"] == 2 and result.get("statistics"):
        stats = result["statistics"]
        lines += [f"- Valid pairs {stats['valid_pairs']}/{stats['attempted_pairs']}; excluded {stats['excluded']}",
                  f"- Coherence far {_number(stats['coherence_far_mean'])} vs local {_number(stats['coherence_near_mean'])}; "
                  f"gap {_number(stats['gap_mean'])} (95% CI {_number(stats['gap_ci'][0])} to {_number(stats['gap_ci'][1])})",
                  f"- Coherent far shift {_number(stats['coherent_far_mean'])}, raw drift far {_number(stats['raw_far_mean'])} / "
                  f"local {_number(stats['raw_near_mean'])}, no-op {_number(stats['noop_drift_mean'])} (per coordinate)"]
    if record["idea"] == 3 and result.get("per_model"):
        for model, entry in result["per_model"].items():
            selected = entry["selected"]
            ci = selected.get("far_near_ratio_ci", [None, None])
            lines.append(f"- {model}: far/near {_number(selected['far_near_ratio'])} (95% CI {_number(ci[0])} to "
                         f"{_number(ci[1])}) vs random max {_number(entry['random_ratio_max'])}; projected far "
                         f"{_number(selected['far_projected'])}, no-op {_number(selected['noop_projected'])}, near total "
                         f"{_number(selected['near_total'])}; {'pass' if entry['passed'] else 'fail'}")
    return lines


def summary_markdown(record: dict) -> str:
    idea = record["idea"]
    title = {2: "block-relative auxiliary loss", 3: "direction-selective drift penalty"}[idea]
    lines = [f"# Structural pilot, idea {idea} ({title}): {record['mode']}"
             f"{' control' if record.get('control') else ''}", "",
             f"- Decision: **{record.get('decision')}**" + (f" ({record['reason']})" if record.get("reason") else ""),
             f"- Slurm job {record.get('slurm_job_id')}, commit {(record.get('git') or {}).get('commit')}, "
             f"weight {record.get('weight')}"]
    if record.get("abort_category"):
        lines.append(f"- Aborted: `{record['abort_category']}`")
    lines += ["", "## Diagnostic result (frozen gate)", "", *diagnostic_lines(record)]
    smoke, train = record.get("smoke") or {}, record.get("train") or {}
    if smoke or train:
        lines += ["", "## Runs", ""]
        if smoke.get("run_json"):
            lines.append(f"- Smoke: {smoke.get('steps')} steps, GPU peak {smoke.get('gpu_peak_memory_gb')} GB, "
                         f"`{smoke['run_json']}`")
        if train.get("run_json"):
            checkpoint = train.get("checkpoint") or {}
            lines.append(f"- Training: `{train['run_json']}`" + (f", gate override `{train['gate_override']}`"
                                                                 if train.get("gate_override") else ""))
            if checkpoint:
                lines.append(f"- Checkpoint: `{checkpoint['checkpoint']}` (sha256 {checkpoint['sha256'][:16]})")
    comparison = record.get("comparison")
    lines += ["", f"## WGA outcome (validation, fixed mean-pool probe) vs A ({A_PROBE_JOB})", ""]
    if not comparison:
        lines.append("- No probe in this job.")
        return "\n".join(lines) + "\n"
    lines += [f"- probe.json: `{(record.get('probe') or {}).get('path')}`; A: `{comparison['a_probe']}`", "",
              "| group | n (A) | n (new) | A | new | Δ |", "|---|---:|---:|---:|---:|---:|"]
    for name, entry in comparison["groups"].items():
        lines.append(f"| {name} | {entry['n_a']} | {entry['n_new']} | {entry['a']} | {entry['new']} | "
                     f"{_delta(entry['delta'])} |")
    for key, label in (("accuracy", "overall accuracy"), ("worst_group_accuracy", "**WGA**"),
                       ("group_mean_accuracy", "group mean")):
        entry = comparison[key]
        lines.append(f"| {label} | | | {entry['a']} | {entry['new']} | {_delta(entry['delta'])} |")
    paired = comparison.get("paired") or {}
    lines.append("")
    if paired.get("verified"):
        lines.append(f"- Paired over {paired['images']} images (order verified: {paired['method']}): "
                     f"wrong→right {paired['wrong_to_right']}, right→wrong {paired['right_to_wrong']}")
        for name, entry in paired["groups"].items():
            lines.append(f"  - {name}: wrong→right {entry['wrong_to_right']}, right→wrong {entry['right_to_wrong']}")
    else:
        lines.append(f"- Paired counts omitted: image order not verified ({paired.get('reason')})")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
