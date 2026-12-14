"""Structural I-JEPA pilot: block-relative loss (idea 2), projected drift penalty (idea 3), gates and launcher logic."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from cospro.cli import ijepa_structural_pilot as pilot
from cospro.cli.ijepa_cross_context import (
    DriftState, arm_name, check_structural_gate, drift_step, parse_args, train_step,
)
from cospro.cli.ijepa_structural_gate import SCHEMA as GATE_SCHEMA
from cospro.cli.ijepa_structural_gate import gate_passed
from cospro.cli.ijepa_structural_gate import main as gate_main
from cospro.methods.block_relative import (
    block_relative_terms, calibrate_control_weight, centered_residuals, coherence_fraction,
)
from cospro.methods.cross_context import cross_context_loss, jepa_masks
from cospro.methods.drift_subspace import (
    build_panels, generalized_top_basis, haar_basis, layer_normed, pair_geometry, panel_deltas, paste, placements,
    projected_drift_penalty,
)
from cospro.methods.context_invariance import dilate
from cospro.methods.structural_gates import idea2_gate, idea3_gate
from test_ijepa_object_aware import tiny_world_model  # tests/ is on the path, as for pytest

ROOT = Path(__file__).resolve().parents[1]


def plain_args(*extra: str):
    return parse_args(["--arm", "plain", "--device", "cpu", "--batch_size", "4", *extra])


class BlockRelativeTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_world_model()
        self.images = torch.randn(4, 3, 28, 28, generator=torch.Generator().manual_seed(1))
        self.masks = jepa_masks(4, self.model.grid, torch.Generator().manual_seed(0))
        self.target = self.model.target_tokens(self.images)

    def loss(self, mode="none", weight=0.0):
        torch.manual_seed(0)
        return cross_context_loss(self.model, self.images, self.masks, self.target, block_aux=mode,
                                  block_aux_weight=weight)

    def test_zero_weight_is_plain_loss_and_gradient(self):
        plain, _ = self.loss()
        plain.backward()
        reference = [p.grad.clone() for p in self.model.parameters() if p.grad is not None]
        self.model.zero_grad(set_to_none=True)
        for mode in ("centered", "uncentered"):
            loss, logs = self.loss(mode, 0.0)
            torch.testing.assert_close(loss, plain, rtol=0, atol=0)
            self.assertEqual(logs["main_loss"], float(plain))
            self.assertEqual(logs["block_aux_weighted"], 0.0)
            loss.backward()
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            for ours, theirs in zip(grads, reference):
                torch.testing.assert_close(ours, theirs, rtol=0, atol=0)
            self.model.zero_grad(set_to_none=True)
        torch.testing.assert_close(self.model.ijepa_loss(self.images, self.masks, self.target), plain)

    def test_train_step_at_zero_weight_matches_plain_and_leaves_generators(self):
        results = []
        for weight in (None, 0.0):
            args = plain_args()
            if weight is not None:
                args.block_aux, args.block_aux_weight = "centered", weight
            masks_gen, edit_gen = torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)
            torch.manual_seed(0)
            loss, _ = train_step(tiny_world_model(), self.images, torch.arange(4), masks_gen, edit_gen, args)
            results.append((loss, masks_gen.get_state(), edit_gen.get_state()))
        torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
        torch.testing.assert_close(results[0][1], results[1][1])
        torch.testing.assert_close(results[0][2], results[1][2])

    def test_weighted_term_adds_to_main_and_logs(self):
        loss, logs = self.loss("centered", 0.1)
        self.assertAlmostEqual(float(loss), logs["main_loss"] + 0.1 * logs["block_aux_raw"], places=5)
        self.assertAlmostEqual(logs["block_aux_weighted"], 0.1 * logs["block_aux_raw"], places=6)
        for key in ("block_aux_patches", "target_patches", "block_aux_blocks", "block_aux_skipped_blocks"):
            self.assertIn(key, logs)
        self.assertGreater(logs["block_aux_raw"], 0)

    def test_centering_is_per_example_and_per_block(self):
        generator = torch.Generator().manual_seed(2)
        predicted, target = torch.randn(3, 16, 8, generator=generator), torch.randn(3, 16, 8, generator=generator)
        valid = torch.zeros(3, 16, dtype=torch.bool)
        valid[0, [1, 2, 5]] = True
        valid[1, 4:12] = True
        valid[2, 0] = True  # one valid patch: skipped
        total, count, used, skipped = block_relative_terms(predicted, target, valid, "centered")
        manual, patches = 0.0, 0
        for row in range(2):
            where = valid[row]
            p = predicted[row, where] - predicted[row, where].mean(dim=0)
            t = torch.nn.functional.layer_norm(target[row, where], (8,))
            t = t - t.mean(dim=0)
            manual += float(torch.nn.functional.smooth_l1_loss(p, t, reduction="none").mean(dim=-1).sum())
            patches += int(where.sum())
        self.assertAlmostEqual(float(total), manual, places=5)
        self.assertEqual((float(count), used, skipped), (float(patches), 2, 1))

    def test_common_offset_inside_a_block_leaves_the_term_unchanged(self):
        generator = torch.Generator().manual_seed(3)
        predicted, target = torch.randn(2, 16, 8, generator=generator), torch.randn(2, 16, 8, generator=generator)
        valid = torch.rand(2, 16, generator=generator) > 0.4
        offset = torch.randn(2, 1, 8, generator=generator) * 5
        shifted = predicted + offset
        base = block_relative_terms(predicted, target, valid, "centered")[0]
        torch.testing.assert_close(block_relative_terms(shifted, target, valid, "centered")[0], base)
        self.assertNotAlmostEqual(float(block_relative_terms(shifted, target, valid, "uncentered")[0]),
                                  float(block_relative_terms(predicted, target, valid, "uncentered")[0]), places=3)
        torch.testing.assert_close(centered_residuals(target + offset, valid), centered_residuals(target, valid))

    def test_positions_outside_the_block_do_not_count(self):
        generator = torch.Generator().manual_seed(4)
        predicted, target = torch.randn(2, 16, 8, generator=generator), torch.randn(2, 16, 8, generator=generator)
        valid = torch.zeros(2, 16, dtype=torch.bool)
        valid[:, 3:9] = True
        changed_p, changed_t = predicted.clone(), target.clone()
        changed_p[~valid] = float("inf")
        changed_t[~valid] += 100
        for mode in ("centered", "uncentered"):
            torch.testing.assert_close(block_relative_terms(changed_p, changed_t, valid, mode)[0],
                                       block_relative_terms(predicted, target, valid, mode)[0])
        empty = torch.zeros(2, 16, dtype=torch.bool)
        self.assertEqual(block_relative_terms(predicted, target, empty, "centered")[1:], (torch.tensor(0.0), 0, 0))

    def test_teacher_is_detached_and_term_is_fp32(self):
        predicted = torch.randn(2, 16, 8, dtype=torch.float16, requires_grad=True)
        target = torch.randn(2, 16, 8, requires_grad=True)
        valid = torch.ones(2, 16, dtype=torch.bool)
        total, *_ = block_relative_terms(predicted, target, valid, "centered")
        self.assertEqual(total.dtype, torch.float32)
        total.backward()
        self.assertIsNone(target.grad)
        self.assertIsNotNone(predicted.grad)
        loss, _ = self.loss("centered", 0.1)
        loss.backward()
        self.assertTrue(all(parameter.grad is None for parameter in self.model.target.parameters()))

    def test_control_calibration_is_label_free_and_positive(self):
        batches = [torch.randn(4, 3, 28, 28, generator=torch.Generator().manual_seed(seed)) for seed in (5, 6)]
        masks = torch.Generator().manual_seed(7)
        result = calibrate_control_weight(self.model, batches, lambda n: jepa_masks(n, self.model.grid, masks), 0.1,
                                          "cpu")
        self.assertGreater(result["control_weight"], 0)
        self.assertAlmostEqual(result["control_weight"], 0.1 * result["grad_ratio"])
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))

    def test_coherence_fraction(self):
        offset = torch.ones(5, 4)
        self.assertAlmostEqual(coherence_fraction(offset)[0], 1.0)
        alternating = torch.tensor([[1.0, 0], [-1.0, 0]])
        self.assertAlmostEqual(coherence_fraction(alternating)[0], 0.0)


class DriftTests(unittest.TestCase):
    def test_far_edits_keep_block_and_ring_and_areas_match(self):
        generator = torch.Generator().manual_seed(0)
        candidates = placements(16, 4, 4)
        made = 0
        for _ in range(50):
            geometry, reason = pair_geometry(16, generator, candidates=candidates)
            if geometry is None:
                self.assertIn(reason, ("no_near_placement", "no_far_placement"))
                continue
            made += 1
            chosen = geometry["chosen"]
            self.assertFalse(bool((geometry["far"] & dilate(chosen[None], 16, 2)[0]).any()))
            self.assertFalse(bool((geometry["near"] & chosen).any()))
            self.assertTrue(bool((geometry["near"] & geometry["ring"]).any()))
            self.assertEqual(int(geometry["near"].sum()), int(geometry["far"].sum()))
        self.assertGreater(made, 40)
        images, donors = torch.randn(2, 3, 28, 28), torch.randn(2, 3, 28, 28)
        geometry, _ = pair_geometry(4, torch.Generator().manual_seed(1), block_scale=(0.06, 0.07), edit_shape=(1, 1),
                                    far_gap=1)
        region = geometry["far"][None].expand(2, -1)
        edited = paste(images, donors, region, 7)
        patches = lambda x: x.unfold(2, 7, 7).unfold(3, 7, 7).permute(0, 2, 3, 1, 4, 5).reshape(2, 16, -1)  # noqa: E731
        keep = dilate(geometry["chosen"][None], 4, 1)[0]
        torch.testing.assert_close(patches(edited)[:, keep], patches(images)[:, keep], rtol=0, atol=0)
        torch.testing.assert_close(patches(edited)[:, region[0]], patches(donors)[:, region[0]], rtol=0, atol=0)

    def test_panels_are_deterministic_and_disjoint(self):
        first = build_panels(400, 50, 0, 16)
        second = build_panels(400, 50, 0, 16)
        torch.testing.assert_close(first["verify"].far, second["verify"].far)
        pools = [set(first[split].hosts.tolist()) | {s["host"] for s in first[split].skips} for split in first]
        pools += [set(first[split].donors.tolist()) | {s["donor"] for s in first[split].skips} for split in first]
        everything = [item for pool in pools for item in pool]
        self.assertEqual(len(everything), len(set(everything)))
        receipt = first["fit"].receipt()
        self.assertEqual(receipt["near_area"], receipt["far_area"])
        self.assertEqual(receipt["pairs"] + receipt["skipped"], 50)

    def test_noop_has_zero_drift(self):
        model = tiny_world_model()
        panels = build_panels(40, 4, 0, 4, block_scale=(0.06, 0.07), edit_shape=(1, 1), far_gap=1)
        panel = panels["fit"]
        hosts, donors = torch.randn(len(panel), 3, 28, 28), torch.randn(len(panel), 3, 28, 28)
        deltas = panel_deltas(lambda x: model.context.patch_tokens(x), hosts, donors, panel, 7, batch_size=2)
        for delta in deltas["noop"]:
            torch.testing.assert_close(delta, torch.zeros_like(delta), rtol=0, atol=1e-5)
        self.assertGreater(sum(float(d.abs().sum()) for d in deltas["far"]), 0)
        clean = layer_normed(torch.randn(2, 16, 8))
        penalty, logs = projected_drift_penalty(clean.clone(), clean, torch.ones(2, 16, dtype=torch.bool),
                                                haar_basis(8, 2, 0))
        self.assertEqual(float(penalty), 0.0)
        self.assertEqual(logs["drift_total"], 0.0)

    def test_bases_are_orthonormal_and_find_a_planted_direction(self):
        for basis in (haar_basis(32, 8, 0), haar_basis(32, 8, 1)):
            torch.testing.assert_close(basis.T @ basis, torch.eye(8), atol=1e-5, rtol=0)
        generator = torch.Generator().manual_seed(0)
        near = torch.randn(4000, 32, generator=generator, dtype=torch.float64)
        far = torch.randn(4000, 32, generator=generator, dtype=torch.float64)
        far[:, 3] *= 10
        basis, values = generalized_top_basis(far.T @ far / 4000, near.T @ near / 4000, rank=8)
        torch.testing.assert_close(basis.T @ basis, torch.eye(8), atol=1e-5, rtol=0)
        self.assertGreater(abs(float(basis[3, 0])), 0.99)
        self.assertGreater(float(values[0]), 50)

    def test_only_projected_drift_is_penalized(self):
        basis = haar_basis(16, 4, 0)
        clean = torch.randn(2, 8, 16)
        edited = (clean + torch.randn(2, 8, 16)).requires_grad_(True)
        positions = torch.rand(2, 8, generator=torch.Generator().manual_seed(0)) > 0.3
        penalty, logs = projected_drift_penalty(edited, clean.requires_grad_(True), positions, basis)
        orthogonal = torch.randn(2, 8, 16)
        orthogonal = orthogonal - orthogonal @ basis @ basis.T
        moved, _ = projected_drift_penalty(edited.detach() + 3 * orthogonal, clean.detach(), positions, basis)
        torch.testing.assert_close(moved, penalty.detach())
        penalty.backward()
        self.assertIsNone(clean.grad)
        residual = edited.grad - edited.grad @ basis @ basis.T
        torch.testing.assert_close(residual, torch.zeros_like(residual), atol=1e-6, rtol=0)
        self.assertGreater(logs["drift_orthogonal"], 0)
        manual = ((edited.detach() - clean.detach()) @ basis).pow(2).sum(-1)[positions].mean() / 4
        self.assertAlmostEqual(float(penalty), float(manual), places=5)

    def drift_state(self, basis=None):
        geometry = {"block_scale": (0.06, 0.07), "edit_shape": (1, 1), "far_gap": 1}
        basis = haar_basis(16, 4, 0) if basis is None else basis
        return DriftState(basis, basis, torch.Generator().manual_seed(3), geometry, placements(4, 1, 1))

    def test_drift_branch_trains_online_tail_on_clean_jepa_inputs(self):
        model = tiny_world_model()
        images = torch.randn(4, 3, 28, 28, generator=torch.Generator().manual_seed(2))
        args = plain_args("--drift_batch", "3")
        penalty, logs, receipt = drift_step(model, images, self.drift_state(), args)
        self.assertGreater(float(penalty), 0)
        self.assertEqual(logs["drift_images"], 3.0)
        penalty.backward()
        self.assertIsNotNone(model.context.blocks[-1].attn.qkv.weight.grad)
        self.assertTrue(all(parameter.grad is None for parameter in model.target.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in model.predictor.parameters()))

        # The JEPA part sees the clean images: same loss and mask draws as plain, plus the weighted term.
        args = plain_args("--drift_batch", "3")
        args.drift_basis, args.drift_weight = "basis.pt", 0.5
        results = []
        for drift in (None, self.drift_state()):
            masks, edits = torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)
            loss, values = train_step(tiny_world_model(), images, torch.arange(4), masks, edits, args, drift=drift)
            results.append((loss, values, masks.get_state()))
        torch.testing.assert_close(results[0][2], results[1][2])
        self.assertAlmostEqual(results[1][1]["main_loss"], float(results[0][0]), places=6)
        self.assertAlmostEqual(float(results[1][0]),
                               results[1][1]["main_loss"] + 0.5 * results[1][1]["drift_projected"], places=5)

    def test_selected_and_random_controls_draw_identical_edits(self):
        images = torch.randn(4, 3, 28, 28)
        args = plain_args("--drift_batch", "4")
        receipts = [drift_step(tiny_world_model(), images, self.drift_state(basis), args)[2]
                    for basis in (haar_basis(16, 4, 0), haar_basis(16, 4, 9))]
        self.assertEqual(receipts[0], receipts[1])


def synthetic_deltas(pairs: int, coherent_far: bool, seed: int = 0, dim: int = 16, tokens: int = 6):
    generator = torch.Generator().manual_seed(seed)
    result = {"near": [], "far": [], "noop": []}
    for _ in range(pairs):
        local = torch.randn(tokens, dim, generator=generator) * 0.3
        shift = torch.randn(1, dim, generator=generator) * 0.3
        result["near"].append(local)
        result["far"].append(shift + 0.1 * torch.randn(tokens, dim, generator=generator) if coherent_far else
                             torch.randn(tokens, dim, generator=generator) * 0.3)
        result["noop"].append(torch.zeros(tokens, dim))
    return result


class GateTests(unittest.TestCase):
    def test_idea2_passes_only_for_reliable_coherent_far_shift(self):
        passed = idea2_gate(synthetic_deltas(100, True), resamples=200)
        self.assertTrue(passed["passed"], passed["reasons"])
        failed = idea2_gate(synthetic_deltas(100, False), resamples=200)
        self.assertFalse(failed["passed"])
        self.assertIn("far_coherence_not_reliably_above_local", failed["reasons"])
        self.assertIn("too_few_valid_pairs", idea2_gate(synthetic_deltas(10, True), resamples=50)["reasons"])
        zero = {key: [torch.zeros(6, 16)] * 100 for key in ("near", "far", "noop")}
        self.assertFalse(idea2_gate(zero, resamples=50)["passed"])

    def idea3_deltas(self, planted: bool, seed: int):
        generator = torch.Generator().manual_seed(seed)
        result = {"near": [], "far": [], "noop": []}
        for _ in range(80):
            near = torch.randn(5, 32, generator=generator) * 0.2
            far = torch.randn(5, 32, generator=generator) * 0.2
            if planted:
                far[:, :2] += torch.randn(5, 2, generator=generator) * 2
            result["near"].append(near)
            result["far"].append(far)
            result["noop"].append(torch.zeros(5, 32))
        return result

    def test_idea3_needs_a_basis_better_than_random_at_both_models(self):
        fit = self.idea3_deltas(True, 0)
        stack = lambda key: torch.cat(fit[key]).double()  # noqa: E731
        basis, _ = generalized_top_basis(stack("far").T @ stack("far"), stack("near").T @ stack("near"), rank=8)
        rule = dict(__import__("cospro.methods.drift_subspace", fromlist=["IDEA3_RULE"]).IDEA3_RULE, random_bases=4)
        verify = {"official_init": self.idea3_deltas(True, 1), "frozen_a": self.idea3_deltas(True, 2)}
        self.assertTrue(idea3_gate(verify, basis, rule, resamples=200)["passed"])
        flat = {"official_init": self.idea3_deltas(False, 1), "frozen_a": self.idea3_deltas(False, 2)}
        self.assertFalse(idea3_gate(flat, basis, rule, resamples=200)["passed"])
        missing = idea3_gate({"official_init": verify["official_init"]}, basis, rule, resamples=200)
        self.assertFalse(missing["passed"])
        self.assertIn("frozen_a:missing", missing["reasons"])


def write_gate(directory: Path, idea: int, passed: bool, basis: str | None = None, status: str | None = None) -> Path:
    status = status or ("passed" if passed else "failed")
    path = directory / f"gate{idea}_{status}.json"
    result = {"statistics": {}, "basis": {"path": basis, "sha256": "0"}} if basis else {"statistics": {}}
    record = {"schema": GATE_SCHEMA, "idea": idea, "status": status, f"pass_idea{idea}": status == "passed",
              "reasons": [] if passed else ["synthetic failure"], "result": None if status == "invalid" else result}
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


GROUPS = ["background=land, y=landbird", "background=land, y=waterbird", "background=water, y=landbird",
          "background=water, y=waterbird"]


class Scenario:
    """A, A's probe, a gate and the files a smoke run, a main run and the probe would write."""

    def __init__(self, directory: Path, gate_status: str = "failed", idea: int = 2) -> None:
        from cospro.cli.ijepa_mean_probe import SCHEMA as PROBE_SCHEMA
        from cospro.cli.ijepa_mean_probe import score
        from cospro.tracking.artifacts import sha256_file

        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.labels = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1])
        self.groups = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 0, 1, 2, 3])
        self.a_predictions = torch.tensor([0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1])
        self.new_predictions = torch.tensor([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1])
        a_checkpoint = directory / "a.pt"
        a_checkpoint.write_bytes(b"a weights")
        config = vars(parse_args(["--arm", "plain", "--device", "cpu"]))
        config.update(ema=list(config["ema"]), crop_scale=list(config["crop_scale"]))
        self.a_run = directory / "a_run.json"
        self.write(self.a_run, {"arm": "ijepa_vith14_in1k_waterbirds_plain", "config": config, "dataset": "waterbirds",
                                "checkpoint": str(a_checkpoint)})
        self.a_probe = directory / "a_probe.json"
        self.write(self.a_probe, {"schema": PROBE_SCHEMA, "arm": "ijepa_vith14_in1k_waterbirds_plain",
                                  "checkpoint": str(a_checkpoint), "eval_split": "val", "dataset": "waterbirds",
                                  "probe": {"readout": "mean_of_patch_tokens", "fit_split": "train", "l2": 1e-3},
                                  "result": score(self.a_predictions, self.labels, self.groups, GROUPS),
                                  "predictions": self.a_predictions.tolist()})
        basis = str(directory / "basis.pt") if idea == 3 else None
        self.gate = write_gate(directory, idea, gate_status == "passed", basis, gate_status)
        self.checkpoint = directory / "continued.pt"
        self.checkpoint.write_bytes(b"new weights")
        self.arm = "ijepa_vith14_in1k_waterbirds_plain_brc0.1"
        self.run_json = directory / "run.json"
        self.write(self.run_json, {"arm": self.arm, "steps": 2980, "checkpoint": str(self.checkpoint),
                                   "checkpoint_record": {"sha256": sha256_file(self.checkpoint)},
                                   "history": [{"epoch": 1, "train": {"loss": 0.3, "block_aux_raw": 0.1}}]})
        self.smoke_json = directory / "smoke_run.json"
        self.write(self.smoke_json, {"steps": 3, "checkpoint": None, "gpu_peak_memory_gb": 1.5,
                                     "history": [{"epoch": 1, "train": {"loss": 0.4}}]})
        self.probe_json = directory / "probe.json"
        self.write_probe()
        self.train_calls: list[list[str]] = []
        self.probe_calls: list[list[str]] = []

    @staticmethod
    def write(path: Path, payload: dict) -> Path:
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def write_probe(self, **changes) -> None:
        from cospro.cli.ijepa_mean_probe import SCHEMA as PROBE_SCHEMA
        from cospro.cli.ijepa_mean_probe import score

        payload = {"schema": PROBE_SCHEMA, "arm": self.arm, "checkpoint": str(self.checkpoint),
                   "source_run": str(self.run_json), "eval_split": "val", "dataset": "waterbirds",
                   "result": score(self.new_predictions, self.labels, self.groups, GROUPS),
                   "predictions": self.new_predictions.tolist()}
        self.write(self.probe_json, payload | changes)

    def train(self, argv):
        self.train_calls.append(argv)
        return self.smoke_json if "--max_steps" in argv else self.run_json

    def probe(self, argv):
        self.probe_calls.append(argv)
        return self.probe_json

    def patches(self, train=None, probe=None, gate=None):
        return [mock.patch.object(pilot, "run_gate", side_effect=gate or (lambda argv: self.gate)),
                mock.patch.object(pilot, "run_train", side_effect=train or self.train),
                mock.patch.object(pilot, "run_probe", side_effect=probe or self.probe),
                mock.patch.object(pilot, "evaluation_labels", return_value=(self.labels, self.groups, GROUPS))]

    def run(self, mode: str = "full", *extra: str, attempt: str = "a", idea: int = 2, **patches) -> Path:
        argv = ["--idea", str(idea), "--mode", mode, "--a_run", str(self.a_run), "--a_probe", str(self.a_probe),
                "--smoke_steps", "3", "--attempt_id", attempt, "--device", "cpu", *extra]
        active = self.patches(**patches)
        for patch in active:
            patch.start()
        try:
            return pilot.main(argv)
        finally:
            for patch in active:
                patch.stop()


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.environment = mock.patch.dict(os.environ, {"SPUR_SPLICE_OUTPUT_ROOT": str(self.directory / "outputs"),
                                                        "SPUR_SPLICE_SCRATCH_ROOT": str(self.directory / "scratch")})
        self.environment.start()

    def tearDown(self):
        self.environment.stop()

    def record(self, attempt: str = "a", mode: str = "full", idea: int = 2) -> dict:
        path = (self.directory / "outputs" / "seeds" / "ijepa_structural_pilot" / "seed_00"
                / f"ijepa_vith14_in1k_waterbirds_idea{idea}_{mode}" / attempt / "pilot.json")
        return json.loads(path.read_text(encoding="utf-8"))

    def assert_aborts(self, scenario: Scenario, category: str, attempt: str, **patches) -> dict:
        with self.assertRaises(pilot.PilotAbort) as caught:
            scenario.run("full", attempt=attempt, **patches)
        self.assertEqual(caught.exception.category, category)
        record = self.record(attempt)
        self.assertEqual((record["decision"], record["abort_category"]), ("aborted", category))
        self.assertEqual(scenario.probe_calls, [], "an aborted job never probes")
        return record

    # Conditional pilot

    def test_pilot_records_a_valid_negative_gate_and_never_trains_or_probes(self):
        for idea in (2, 3):
            scenario = Scenario(self.directory / f"i{idea}", "failed", idea)
            path = scenario.run("pilot", attempt=f"t{idea}", idea=idea)
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(record["decision"], "skipped")
            self.assertEqual(record["gate"]["status"], "failed")
            self.assertEqual((scenario.train_calls, scenario.probe_calls), ([], []))

    def setUpScenario(self, *arguments, **keywords) -> Scenario:
        return Scenario(self.directory, *arguments, **keywords)

    def test_one_idea_passing_does_not_launch_the_other(self):
        scenario = self.setUpScenario("passed", 2)
        self.assertEqual(gate_passed(scenario.gate, 2), (True, "passed"))
        self.assertFalse(gate_passed(scenario.gate, 3)[0])
        for mode in ("pilot", "full"):
            with self.assertRaises(pilot.PilotAbort) as caught:
                scenario.run(mode, attempt=f"x{mode}", idea=3)
            self.assertEqual(caught.exception.category, "invalid_diagnostic")
        self.assertEqual((scenario.train_calls, scenario.probe_calls), ([], []))
        args = plain_args("--drift_basis", "basis.pt", "--drift_weight", "1", "--structural_gate", str(scenario.gate))
        with self.assertRaises(RuntimeError):
            check_structural_gate(args, 3)

    # Trainer checkpoint guard

    def test_checkpoint_guard_by_gate_status_and_override(self):
        base = ["--block_aux", "centered", "--block_aux_weight", "0.1", "--structural_gate"]
        failed = write_gate(self.directory, 2, False)
        invalid = write_gate(self.directory, 2, False, status="invalid")
        passed = write_gate(self.directory, 2, True)
        smoke = ["--gate_override", "smoke", "--max_steps", "20", "--no-save_checkpoint"]
        refused = [[str(failed)], [str(failed), "--gate_override", "smoke", "--max_steps", "20"],
                   [str(failed), "--gate_override", "smoke", "--max_steps", "500", "--no-save_checkpoint"],
                   [str(failed), "--gate_override", "full", "--max_steps", "20"],
                   [str(failed), "--gate_override", "full", "--no-save_checkpoint"],
                   [str(invalid), *smoke], [str(invalid), "--gate_override", "full"], [str(invalid)]]
        for extra in refused:
            with self.subTest(extra=extra), self.assertRaises(RuntimeError):
                check_structural_gate(plain_args(*base, *extra), 2)
        self.assertEqual(check_structural_gate(plain_args(*base, str(failed), *smoke), 2)["override"], "smoke")
        full = check_structural_gate(plain_args(*base, str(failed), "--gate_override", "full"), 2)
        self.assertEqual((full["override"], full["gate_status"], full["passed"]), ("full", "failed", False))
        self.assertTrue(check_structural_gate(plain_args(*base, str(passed)), 2)["passed"])

    # MODE=full

    def test_full_mode_continues_after_a_valid_negative_gate_and_probes_the_new_checkpoint(self):
        scenario = self.setUpScenario("failed", 2)
        path = scenario.run("full", "--use_wandb")
        record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(record["decision"], "trained_and_probed")
        self.assertEqual(record["gate"]["status"], "failed")
        smoke, main = scenario.train_calls
        self.assertIn("--no-save_checkpoint", smoke)
        self.assertEqual(smoke[smoke.index("--max_steps") + 1], "3")
        self.assertNotIn("--use_wandb", smoke)
        for flag in ("--max_steps", "--no-save_checkpoint", "--epochs"):
            self.assertNotIn(flag, main)
        self.assertEqual(main[main.index("--gate_override") + 1], "full")
        self.assertIn("--use_wandb", main)
        self.assertEqual(smoke[smoke.index("--seed") + 1], main[main.index("--seed") + 1])
        probe_argv, = scenario.probe_calls
        self.assertEqual(probe_argv[probe_argv.index("--run_json") + 1], str(scenario.run_json))
        self.assertNotIn("--final_test", probe_argv)
        comparison = record["comparison"]
        self.assertEqual(comparison["worst_group_accuracy"]["a"], scenario_wga(scenario.a_predictions, scenario))
        paired = comparison["paired"]
        self.assertTrue(paired["verified"])
        right_a = scenario.a_predictions == scenario.labels
        right_new = scenario.new_predictions == scenario.labels
        self.assertEqual(paired["wrong_to_right"], int((~right_a & right_new).sum()))
        self.assertEqual(paired["right_to_wrong"], int((right_a & ~right_new).sum()))
        summary = (path.parent / "summary.md").read_text(encoding="utf-8")
        diagnostic, outcome = summary.split("## WGA outcome")
        self.assertIn("Gate status: **failed**", diagnostic)
        self.assertIn("job25935725", outcome)
        for name in GROUPS:
            self.assertIn(f"| {name} |", outcome)
        self.assertIn("wrong→right", outcome)

    def test_full_mode_passed_gate_trains_without_override(self):
        scenario = self.setUpScenario("passed", 2)
        scenario.run("full")
        self.assertNotIn("--gate_override", scenario.train_calls[1])

    def test_unverified_order_omits_paired_counts_but_keeps_the_result(self):
        scenario = self.setUpScenario("failed", 2)
        scenario.write_probe(predictions=scenario.new_predictions.flip(0).tolist())
        record = json.loads(scenario.run("full").read_text(encoding="utf-8"))
        self.assertEqual(record["decision"], "trained_and_probed")
        self.assertFalse(record["comparison"]["paired"]["verified"])
        self.assertIn("Paired counts omitted", (self.record_dir() / "summary.md").read_text(encoding="utf-8"))

    def record_dir(self, attempt: str = "a") -> Path:
        return (self.directory / "outputs" / "seeds" / "ijepa_structural_pilot" / "seed_00"
                / "ijepa_vith14_in1k_waterbirds_idea2_full" / attempt)

    # Aborts: broken evidence stops the job

    def test_invalid_or_crashed_diagnostic_aborts_before_training(self):
        scenario = self.setUpScenario("invalid", 2)
        self.assert_aborts(scenario, "invalid_diagnostic", "inv")
        crashed = self.setUpScenario("passed", 2)

        def crash(argv):
            raise RuntimeError("CUDA error")

        self.assert_aborts(crashed, "invalid_diagnostic", "crash", gate=crash)
        self.assertEqual(scenario.train_calls + crashed.train_calls, [])

    def test_idea3_gate_without_basis_aborts(self):
        scenario = self.setUpScenario("failed", 2)
        gate = write_gate(self.directory, 3, False)  # valid failure but no basis
        with self.assertRaises(pilot.PilotAbort) as caught:
            scenario.run("full", attempt="nb", idea=3, gate=lambda argv: gate)
        self.assertEqual(caught.exception.category, "invalid_diagnostic")
        self.assertEqual(scenario.train_calls, [])

    def test_a_settings_checkpoint_or_probe_mismatch_aborts_before_training(self):
        scenario = self.setUpScenario("failed", 2)
        a_run = json.loads(scenario.a_run.read_text(encoding="utf-8"))
        scenario.write(scenario.a_run, a_run | {"config": a_run["config"] | {"lr": 3e-5}})
        record = self.assert_aborts(scenario, "a_mismatch", "cfg")
        self.assertIn("lr", record["reason"])
        scenario.write(scenario.a_run, a_run)
        probe = json.loads(scenario.a_probe.read_text(encoding="utf-8"))
        for attempt, change in (("ck", {"checkpoint": "/scratch/other/continued.pt"}), ("sp", {"eval_split": "test"}),
                                ("ro", {"probe": probe["probe"] | {"readout": "centre"}})):
            scenario.write(scenario.a_probe, probe | change)
            self.assert_aborts(scenario, "a_mismatch", attempt)
        scenario.write(scenario.a_probe, probe)
        scenario.a_probe.unlink()
        self.assert_aborts(scenario, "a_mismatch", "gone")
        self.assertEqual(scenario.train_calls, [])

    def test_failed_smoke_aborts_before_the_main_run(self):
        scenario = self.setUpScenario("failed", 2)

        def crash(argv):
            scenario.train_calls.append(argv)
            raise torch.cuda.OutOfMemoryError("CUDA out of memory") if hasattr(torch.cuda, "OutOfMemoryError") \
                else RuntimeError("CUDA out of memory")

        self.assert_aborts(scenario, "smoke_failed", "oom", train=crash)
        self.assertEqual(len(scenario.train_calls), 1)
        for attempt, change in (("short", {"steps": 2}), ("saved", {"checkpoint": "x.pt"})):
            smoke = json.loads(scenario.smoke_json.read_text(encoding="utf-8"))
            scenario.write(scenario.smoke_json, smoke | change)
            scenario.train_calls.clear()
            self.assert_aborts(scenario, "smoke_failed", attempt)
            self.assertEqual(len(scenario.train_calls), 1, "the main run never starts after a failed smoke")
            scenario.write(scenario.smoke_json, smoke)

    def test_nonfinite_loss_aborts_in_smoke_or_main_run(self):
        scenario = self.setUpScenario("failed", 2)

        def nonfinite_main(argv):
            scenario.train_calls.append(argv)
            if "--max_steps" in argv:
                return scenario.smoke_json
            raise FloatingPointError("Non-finite loss at step 812")

        self.assert_aborts(scenario, "nonfinite_loss", "main", train=nonfinite_main)
        run = json.loads(scenario.run_json.read_text(encoding="utf-8"))
        scenario.write(scenario.run_json, run | {"history": [{"epoch": 1, "train": {"loss": float("nan")}}]})
        self.assert_aborts(scenario, "nonfinite_loss", "nan_history")
        scenario.write(scenario.run_json, run)
        smoke = json.loads(scenario.smoke_json.read_text(encoding="utf-8"))
        scenario.write(scenario.smoke_json, smoke | {"history": [{"epoch": 1, "train": {"loss": float("inf")}}]})
        self.assert_aborts(scenario, "nonfinite_loss", "nan_smoke")

    def test_missing_checkpoint_aborts_and_is_never_probed(self):
        scenario = self.setUpScenario("failed", 2)
        run = json.loads(scenario.run_json.read_text(encoding="utf-8"))
        cases = [("none", run | {"checkpoint": None}), ("gone", run | {"checkpoint": str(self.directory / "gone.pt")}),
                 ("sha", run | {"checkpoint_record": {"sha256": "0" * 64}})]
        for attempt, payload in cases:
            scenario.write(scenario.run_json, payload)
            self.assert_aborts(scenario, "missing_checkpoint", attempt)
        scenario.write(scenario.run_json, run)
        for attempt, returned in (("nojson", None), ("empty", Path(""))):
            def train(argv, returned=returned):
                return scenario.smoke_json if "--max_steps" in argv else returned
            self.assert_aborts(scenario, "missing_checkpoint", attempt, train=train)

    def test_no_fallback_to_the_official_probe(self):
        scenario = self.setUpScenario("failed", 2)
        cases = (("official", {"checkpoint": None, "source_run": None, "arm": "ijepa_vith14_in1k_waterbirds_official"}),
                 ("a_ckpt", {"checkpoint": json.loads(scenario.a_probe.read_text(encoding="utf-8"))["checkpoint"]}),
                 ("other_run", {"source_run": str(self.directory / "other" / "run.json")}),
                 ("test_split", {"eval_split": "test"}))
        for attempt, change in cases:
            scenario.write_probe(**change)
            calls = len(scenario.probe_calls)
            with self.assertRaises(pilot.PilotAbort) as caught:
                scenario.run("full", attempt=attempt)
            self.assertEqual(caught.exception.category, "probe_mismatch")
            self.assertEqual(self.record(attempt)["abort_category"], "probe_mismatch")
            argv = scenario.probe_calls[calls]
            self.assertEqual(argv[argv.index("--run_json") + 1], str(scenario.run_json))
        for attempt, error in (("crash", RuntimeError("checkpoint missing")),):
            def probe(argv, error=error):
                raise error
            with self.assertRaises(pilot.PilotAbort) as caught:
                scenario.run("full", attempt=attempt, probe=probe)
            self.assertEqual(caught.exception.category, "probe_mismatch")

    def test_gate_with_missing_a_reference_is_invalid(self):
        path = gate_main(["--idea", "3", "--a_run", str(self.directory / "absent.json"), "--attempt_id", "g",
                          "--device", "cpu"])
        record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "invalid")
        self.assertFalse(record["pass_idea3"])
        self.assertFalse(gate_passed(path, 3)[0])

    def test_arm_names_and_argument_rules(self):
        self.assertEqual(arm_name(plain_args("--block_aux", "centered", "--block_aux_weight", "0.1")),
                         "ijepa_vith14_in1k_waterbirds_plain_brc0.1")
        self.assertEqual(arm_name(plain_args("--drift_basis", "b.pt", "--drift_weight", "1",
                                             "--drift_basis_kind", "random")),
                         "ijepa_vith14_in1k_waterbirds_plain_dpr1")
        self.assertEqual(arm_name(plain_args()), "ijepa_vith14_in1k_waterbirds_plain")
        for bad in (["--arm", "edit", "--block_aux", "centered", "--block_aux_weight", "0.1"],
                    ["--arm", "plain", "--block_aux", "centered"],
                    ["--arm", "plain", "--block_aux", "centered", "--block_aux_weight", "0.1", "--drift_basis", "b"]):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                parse_args([*bad, "--device", "cpu"])


def scenario_wga(predictions: torch.Tensor, scenario: Scenario) -> float:
    from cospro.cli.ijepa_mean_probe import score

    return score(predictions, scenario.labels, scenario.groups, GROUPS)["worst_group_accuracy"]


class FakeImages:
    """Unlabeled stand-in for a dataset adapter: ``get_input`` only; any label access fails."""

    mean, std, num_classes = (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), 2

    def __init__(self, data_folder: str = "") -> None:
        self.indices = list(range(48))

    def get_subset(self, split: str, **_):
        if split != "train":
            raise AssertionError("only the train split is read")
        return self

    @property
    def dataset(self):
        return self

    def get_input(self, index: int):
        from PIL import Image

        generator = torch.Generator().manual_seed(int(index))
        pixels = (torch.rand(28, 28, 3, generator=generator) * 255).to(torch.uint8).numpy()
        return Image.fromarray(pixels)

    def __getitem__(self, index):
        raise AssertionError("labels and metadata must not be read")


class EndToEndCpuTests(unittest.TestCase):
    """The real gate and training entry points on a tiny model and fake unlabeled images."""

    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.patches = [
            mock.patch.dict(os.environ, {"SPUR_SPLICE_OUTPUT_ROOT": str(self.directory / "outputs"),
                                         "SPUR_SPLICE_SCRATCH_ROOT": str(self.directory / "scratch")}),
            mock.patch.dict("cospro.models.ijepa.IJEPA_SPECS",
                            {"ijepa_vith14_in1k": tiny_world_model().context.spec}),
        ]
        for module in ("cospro.cli.ijepa_cross_context", "cospro.cli.ijepa_structural_gate"):
            self.patches += [mock.patch(f"{module}.dataset_class", return_value=FakeImages),
                             mock.patch(f"{module}.build_ijepa_world_model", side_effect=self.world)]
        for patch in self.patches:
            patch.start()
        self.a_run = self.write_a_reference()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()

    @staticmethod
    def world(*_):
        model = tiny_world_model()
        return model.target, model.context, model.predictor

    def write_a_reference(self) -> Path:
        from cospro.tracking.artifacts import sha256_file

        model = tiny_world_model()
        with torch.no_grad():
            for parameter in model.trainable_modules(model.context)[0].parameters():
                parameter.add_(0.05 * torch.randn_like(parameter))
        checkpoint = self.directory / "a_continued.pt"
        torch.save({"state": model.trained_state()}, checkpoint)
        config = vars(parse_args(["--arm", "plain", "--device", "cpu"]))
        config.update(ema=list(config["ema"]), crop_scale=list(config["crop_scale"]), device="cuda")
        path = self.directory / "a_run.json"
        path.write_text(json.dumps({"arm": "ijepa_vith14_in1k_waterbirds_plain", "dataset": "waterbirds",
                                    "config": config, "checkpoint": str(checkpoint), "steps": 3000,
                                    "checkpoint_record": {"sha256": sha256_file(checkpoint)}}), encoding="utf-8")
        return path

    def gate(self, idea: int, attempt: str) -> Path:
        return gate_main(["--idea", str(idea), "--a_run", str(self.a_run), "--hosts_per_split", "10",
                          "--block_scale", "0.06,0.07", "--edit_shape", "1", "1", "--far_gap", "1", "--rank", "4",
                          "--bootstrap", "50", "--batch_size", "4", "--attempt_id", attempt, "--device", "cpu"])

    def test_gates_write_complete_records_and_training_runs_as_unsaved_smoke(self):
        from cospro.cli.ijepa_cross_context import main as train_main

        for idea in (2, 3):
            record = json.loads(self.gate(idea, f"e{idea}").read_text(encoding="utf-8"))
            self.assertIn(record["status"], ("passed", "failed"), record["reasons"])
            self.assertFalse(record["labels_used"])
            self.assertEqual(record["panel"]["fit"]["near_area"], record["panel"]["fit"]["far_area"])
            self.assertTrue(record["a_reference"]["sha256"])
        self.assertIn("coherence_far_mean", json.loads(self.gate(2, "f2").read_text(encoding="utf-8"))
                      ["result"]["statistics"])
        gate3 = self.gate(3, "f3")
        record = json.loads(gate3.read_text(encoding="utf-8"))
        basis = record["result"]["basis"]["path"]
        self.assertEqual(set(record["result"]["per_model"]), {"official_init", "frozen_a"})
        self.assertNotEqual(record["fingerprints"]["official_init_context"], record["fingerprints"]["frozen_a_context"])
        saved = torch.load(basis, weights_only=True)
        torch.testing.assert_close(saved["basis"].T @ saved["basis"], torch.eye(4), atol=1e-5, rtol=0)

        common = ["--arm", "plain", "--device", "cpu", "--batch_size", "4", "--num_workers", "0", "--epochs", "1", "--trainable_blocks", "1",
                  "--stats_images", "4", "--study", "smoke"]
        smoke = ["--max_steps", "3", "--no-save_checkpoint", "--gate_override", "smoke"]
        for kind in ("selected", "random"):
            arguments = common + ["--drift_basis", basis, "--drift_basis_kind", kind, "--drift_weight", "1",
                                  "--drift_batch", "2", "--drift_eval_every", "2", "--drift_eval_images", "4",
                                  "--structural_gate", str(gate3), "--attempt_id", f"d{kind}"]
            if record["status"] != "passed":
                with self.assertRaises(RuntimeError):
                    train_main(arguments + ["--max_steps", "3"])
            run = json.loads(train_main(arguments + smoke).read_text(encoding="utf-8"))
            self.assertEqual([entry["step"] for entry in run["structural"]["drift_eval"]], [0, 2, 3])
            self.assertIn("near_total", run["structural"]["drift_eval"][-1]["train_basis"])
            self.assertIn("drift_projected", run["history"][0]["train"])
            self.assertIsNone(run["checkpoint"])
        gate2 = self.gate(2, "g2")
        for mode in ("centered", "uncentered"):
            run = json.loads(train_main(common + smoke + ["--block_aux", mode, "--block_aux_weight", "0.1",
                                                          "--structural_gate", str(gate2), "--calibration_batches",
                                                          "2", "--attempt_id", f"b{mode}"]).read_text(encoding="utf-8"))
            self.assertIn("block_aux_raw", run["history"][0]["train"])
            if mode == "uncentered":
                calibration = run["structural"]["block_aux"]["calibration"]
                self.assertGreater(calibration["control_weight"], 0)
                self.assertAlmostEqual(run["history"][0]["train"]["block_aux_weight"], calibration["control_weight"],
                                       places=4)

    def test_structural_run_keeps_the_plain_data_order_and_masks(self):
        from cospro.cli.ijepa_cross_context import main as train_main

        gate2 = self.gate(2, "h2")
        common = ["--arm", "plain", "--device", "cpu", "--batch_size", "4", "--num_workers", "0", "--epochs", "1", "--trainable_blocks", "1",
                  "--stats_images", "4", "--study", "order", "--max_steps", "2", "--no-save_checkpoint"]
        plain = json.loads(train_main(common + ["--attempt_id", "p"]).read_text(encoding="utf-8"))
        control = json.loads(train_main(common + ["--attempt_id", "c", "--block_aux", "uncentered",
                                                  "--block_aux_weight", "0.1", "--structural_gate", str(gate2),
                                                  "--gate_override", "smoke", "--calibration_batches", "2"]
                                        ).read_text(encoding="utf-8"))
        self.assertEqual(plain["receipts"]["first_steps"], control["receipts"]["first_steps"])

    def test_main_run_after_a_smoke_run_restarts_from_scratch(self):
        """MODE=full runs smoke and main training in one process; the main run must equal a fresh one."""

        from cospro.cli.ijepa_cross_context import main as train_main

        common = ["--arm", "plain", "--device", "cpu", "--batch_size", "4", "--num_workers", "0", "--epochs", "1",
                  "--trainable_blocks", "1", "--stats_images", "4", "--study", "restart", "--no-save_checkpoint"]
        alone = json.loads(train_main(common + ["--max_steps", "3", "--attempt_id", "alone"]).read_text(encoding="utf-8"))
        torch.manual_seed(123)
        train_main(common + ["--max_steps", "2", "--attempt_id", "smoke"])
        after = json.loads(train_main(common + ["--max_steps", "3", "--attempt_id", "after"]).read_text(encoding="utf-8"))
        self.assertEqual(alone["history"], after["history"])
        self.assertEqual(alone["receipts"], after["receipts"])
        self.assertEqual(alone["token_spread"], after["token_spread"])

    def test_full_override_saves_only_after_a_valid_gate(self):
        from cospro.cli.ijepa_cross_context import main as train_main

        gate = self.gate(2, "full2")
        record = json.loads(gate.read_text(encoding="utf-8"))
        common = ["--arm", "plain", "--device", "cpu", "--batch_size", "4", "--num_workers", "0", "--epochs", "1",
                  "--trainable_blocks", "1", "--stats_images", "4", "--study", "fullguard", "--block_aux",
                  "centered", "--block_aux_weight", "0.1", "--gate_override", "full"]
        if record["status"] == "failed":
            run = json.loads(train_main(common + ["--structural_gate", str(gate), "--attempt_id", "ok"]
                                        ).read_text(encoding="utf-8"))
            self.assertEqual(run["structural"]["gate_status"], "failed")
            self.assertEqual(run["structural"]["override"], "full")
            self.assertTrue(Path(run["checkpoint"]).is_file())
        invalid = write_gate(self.directory, 2, False, status="invalid")
        with self.assertRaises(RuntimeError):
            train_main(common + ["--structural_gate", str(invalid), "--attempt_id", "bad"])

    def test_settings_are_checked_against_a(self):
        args = pilot.parse_args(["--idea", "2", "--mode", "pilot", "--a_run", str(self.a_run), "--device", "cpu"])
        argv = pilot.train_argv(args, Path("gate.json"), {})
        self.assertEqual(pilot.check_matched_to_a(args, argv)["epochs"], 20)
        with self.assertRaises(pilot.PilotAbort):
            pilot.check_matched_to_a(args, argv + ["--lr", "5e-5"])


class LauncherTests(unittest.TestCase):
    def test_launcher_defaults_to_gate_and_forwards_the_variables(self):
        text = (ROOT / "scripts" / "ijepa_structural_pilot.sbatch").read_text(encoding="utf-8")
        self.assertIn('MODE="${MODE:-gate}"', text)
        for variable in ("IDEA", "A_RUN", "DATASET", "SEED"):
            self.assertIn(f"${{{variable}", text)
        self.assertIn("job25931387", text)
        self.assertNotIn("--final_test", text)


if __name__ == "__main__":
    unittest.main()
