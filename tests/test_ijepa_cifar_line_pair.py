"""The matched clean/spurious I-JEPA pair on CIFAR-10: matching, label-free training, aligned evaluation.

Training and comparison run end to end through their entry points on fake CIFAR-10 with a tiny I-JEPA.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from cospro.cli import ijepa_cifar_line_compare as compare_cli
from cospro.cli import ijepa_cifar_line_train as train_cli
from cospro.data.spur_cifar10 import SpurCIFAR10Dataset
from cospro.methods import cifar_line_pair as pair
from cospro.models.ijepa import IJEPAEncoder, IJEPAPredictor, IJEPASpec

try:
    from tests.test_finetune_ijepa_datasets import FakeCIFAR10
except ModuleNotFoundError:  # run as a script: the tests folder itself is on the path
    from test_finetune_ijepa_datasets import FakeCIFAR10

SPEC = IJEPASpec("tiny", image_size=28, patch_size=7, embed_dim=16, depth=4, num_heads=2)
MODEL = "ijepa_vith14_in1k"


def tiny_world(model: str = MODEL, checkpoint: str = ""):
    """The same tiny official model at every call, standing in for the ViT-H/14 checkpoint."""

    generator_state = torch.get_rng_state()
    torch.manual_seed(0)
    target, context = IJEPAEncoder(SPEC), IJEPAEncoder(SPEC)
    context.load_state_dict(target.state_dict())
    predictor = IJEPAPredictor(16, 16, 8, 2, 2)
    with torch.no_grad():
        for module in (target, context):
            module.pos_embed.normal_()
        context.pos_embed.copy_(target.pos_embed)
        predictor.predictor_pos_embed.normal_()
    torch.set_rng_state(generator_state)
    return target, context, predictor


class Sandbox:
    """Fake CIFAR-10, the tiny model and disposable output and scratch roots for both entry points."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.patches = [
            mock.patch("cospro.data.spur_cifar10.datasets.CIFAR10", FakeCIFAR10),
            mock.patch.object(train_cli, "build_ijepa_world_model", tiny_world),
            mock.patch.object(train_cli, "IJEPA_SPECS", {MODEL: SPEC}),
            mock.patch.object(compare_cli, "build_ijepa_world_model", tiny_world),
            mock.patch.object(compare_cli, "IJEPA_SPECS", {MODEL: SPEC}),
            mock.patch.dict(os.environ, {"SPUR_SPLICE_OUTPUT_ROOT": str(root / "outputs"),
                                         "SPUR_SPLICE_SCRATCH_ROOT": str(root / "scratch")}),
        ]

    def __enter__(self) -> "Sandbox":
        for patch in self.patches:
            patch.start()
        return self

    def __exit__(self, *exc) -> None:
        for patch in reversed(self.patches):
            patch.stop()

    def train(self, overlay: str, attempt: str = "a", *extra: str) -> dict:
        path = train_cli.main(["--overlay", overlay, "--data_folder", str(self.root), "--device", "cpu",
                               "--steps", "4", "--warmup_steps", "1", "--batch_size", "8", "--trainable_blocks", "2",
                               "--num_workers", "0", "--signal_check_steps", "4", "--receipt_steps", "2",
                               "--log_every", "2", "--attempt_id", attempt, *extra])
        return {"path": Path(path), "record": json.loads(Path(path).read_text(encoding="utf-8"))}

    def compare(self, clean: Path, spurious: Path, attempt: str = "c", *extra: str) -> Path:
        return Path(compare_cli.main(["--clean_run", str(clean), "--spurious_run", str(spurious),
                                      "--data_folder", str(self.root), "--device", "cpu", "--eval_per_class", "30",
                                      "--num_workers", "0", "--batch_size", "64", "--plot_points", "100",
                                      "--pairs", "500", "--attempt_id", attempt, *extra]))


class ViewAndPanelTests(unittest.TestCase):
    def test_crops_follow_their_generator_only(self):
        first = pair.sample_views(64, 32, 32, (0.3, 1.0), torch.Generator().manual_seed(1))
        torch.manual_seed(123)  # the global generator must not matter
        second = pair.sample_views(64, 32, 32, (0.3, 1.0), torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(first, second))
        top, left, h, w = first[:, 0], first[:, 1], first[:, 2], first[:, 3]
        self.assertTrue(((top >= 0) & (left >= 0) & (top + h <= 32) & (left + w <= 32)).all())
        self.assertTrue(((h * w) >= 0.25 * 32 * 32).all())

    def test_line_visibility_matches_the_rows(self):
        rows = pair.line_rows(2)
        self.assertEqual(rows, (15, 16))
        views = torch.tensor([[0, 0, 15, 32, 0], [0, 0, 16, 32, 0], [17, 0, 15, 32, 0], [16, 0, 10, 10, 1]])
        self.assertEqual(pair.line_in_view(views, rows).tolist(), [False, True, False, True])
        # With the vertical line: a crop that misses the rows still shows the centre columns.
        crops = torch.tensor([[0, 0, 15, 15, 0], [0, 0, 15, 16, 0], [17, 17, 15, 15, 0]])
        self.assertEqual(pair.line_in_view(crops, rows, rows).tolist(), [False, True, False])

    def test_panel_colors_are_balanced_within_every_class(self):
        labels = np.repeat(np.arange(10), 1000)
        colors = pair.balanced_line_colors(labels, 10)
        table = np.asarray(pair.contingency(labels, colors, 10, 10))
        self.assertTrue((table == 100).all())
        np.testing.assert_array_equal(colors, pair.balanced_line_colors(labels, 10))

    def test_probe_halves_are_disjoint_and_stratified(self):
        labels = np.repeat(np.arange(10), 40)
        colors = pair.balanced_line_colors(labels, 10)
        fit = pair.probe_halves(labels, colors)
        self.assertEqual(int(fit.sum()), 200)
        self.assertTrue((np.asarray(pair.contingency(labels[fit], colors[fit], 10, 10)) == 2).all())

    def test_eval_ids_are_sorted_and_class_balanced(self):
        ids, labels = np.arange(500, 1500), np.arange(1000) % 10
        chosen = pair.select_eval_ids(ids, labels, 20, seed=0)
        self.assertTrue((np.diff(chosen) > 0).all())
        self.assertEqual(np.bincount(labels[chosen - 500]).tolist(), [20] * 10)


class OverlayTests(unittest.TestCase):
    def test_arms_share_pixels_off_the_line_and_never_read_labels(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("cospro.data.spur_cifar10.datasets.CIFAR10", FakeCIFAR10):
            dataset = SpurCIFAR10Dataset(directory)
            ids = np.asarray(dataset.get_subset("train").indices[:16])
            colors = pair.training_overlay(dataset, ids, "spurious")
            self.assertIsNone(pair.training_overlay(dataset, ids, "clean"))
            render_only = mock.Mock(spec=["render"])
            render_only.render = dataset.render
            clean = pair.OverlayImages(render_only.render, ids, None)
            lined = pair.OverlayImages(render_only.render, ids, colors)
            for position in range(len(ids)):
                a, position_a = clean[position]
                b, position_b = lined[position]
                self.assertEqual((position_a, position_b), (position, position))
                self.assertEqual(a.dtype, torch.uint8)
                y0, y1 = pair.line_rows(dataset.line_width)
                off_lines = torch.ones(32, 32, dtype=torch.bool)
                off_lines[y0:y1 + 1, :] = False
                off_lines[:, y0:y1 + 1] = False
                self.assertTrue(torch.equal(a[:, off_lines], b[:, off_lines]))
                self.assertFalse(torch.equal(a[:, y0:y1 + 1], b[:, y0:y1 + 1]))
                self.assertFalse(torch.equal(a[:, :, y0:y1 + 1], b[:, :, y0:y1 + 1]))


class TrainingTests(unittest.TestCase):
    def test_arms_are_matched_reproducible_and_label_free(self):
        seen = []
        original_step = train_cli.train_step

        def recording_step(*arguments, **keywords):
            seen.append((arguments, keywords))
            return original_step(*arguments, **keywords)

        with tempfile.TemporaryDirectory() as directory, Sandbox(Path(directory)) as box, \
                mock.patch.object(train_cli, "train_step", recording_step):
            clean = box.train("clean")
            spurious = box.train("spurious")
            again = box.train("clean", "b")
            c, s, r = clean["record"], spurious["record"], again["record"]
            clean_state = torch.load(c["checkpoint"], weights_only=True)["state"]
            again_state = torch.load(r["checkpoint"], weights_only=True)["state"]
        # Matched: same recipe and the same order, crops and masks over every step.
        self.assertEqual(c["recipe"], s["recipe"])
        self.assertEqual(c["recipe_sha256"], s["recipe_sha256"])
        self.assertEqual(c["sequence_sha256"], s["sequence_sha256"])
        self.assertEqual([x["positions"] for x in c["receipts"]], [x["positions"] for x in s["receipts"]])
        # The only difference is the overlay, and the spurious inputs carry the line after cropping.
        self.assertEqual(c["signal_check"]["input_differs_from_clean"], 0)
        self.assertGreater(s["signal_check"]["input_differs_from_clean"], 0)
        self.assertEqual(s["signal_check"]["differs_without_line_rows"], 0)
        self.assertEqual(s["signal_check"]["line_rows_without_difference"], 0)
        self.assertEqual(s["signal_check"]["input_differs_from_clean"],
                         s["line_in_model_input"]["line_rows_in_crop"])
        self.assertGreater(s["overlay"]["color_equals_class"], 0.9)
        self.assertNotEqual(c["receipts"][0]["input_checksum"], s["receipts"][0]["input_checksum"])
        # Reproducible: a second clean run trains to the same parameters.
        self.assertEqual(c["sequence_sha256"], r["sequence_sha256"])
        for part in clean_state:
            for name, value in clean_state[part].items():
                self.assertTrue(torch.equal(value, again_state[part][name]), f"{part}.{name} differs")
        # Label-free: the loss receives the model, the model inputs and the I-JEPA masks, nothing else.
        self.assertEqual(len(seen), 12)
        for arguments, keywords in seen:
            self.assertEqual(keywords, {})
            self.assertEqual(len(arguments), 3)
            _, images, masks = arguments
            self.assertEqual(images.dtype, torch.float32)
            self.assertEqual(tuple(images.shape), (8, 3, SPEC.image_size, SPEC.image_size))
            self.assertEqual(set(masks), {"targets", "context"})
            self.assertTrue(all(value.dtype == torch.bool for value in masks.values()))
        self.assertFalse(c["labels_used_in_training"])
        self.assertEqual(c["training_batch_fields"], ["image_uint8", "position"])

    def test_target_blocks_are_configurable_and_the_default_stays_official(self):
        with tempfile.TemporaryDirectory() as directory, Sandbox(Path(directory)) as box:
            official = box.train("spurious", "a")["record"]
            explicit = box.train("spurious", "b", "--num_targets", "4", "--target_placement", "random")["record"]
            with mock.patch.object(train_cli, "jepa_masks", side_effect=AssertionError("official masks used")), \
                    mock.patch.object(train_cli, "batch_masks", wraps=train_cli.batch_masks) as drawn:
                six = box.train("spurious", "c", "--num_targets", "6", "--target_placement", "center_edge")["record"]
        self.assertEqual(official["recipe"]["masks"],
                         "official I-JEPA collator (cospro.methods.cross_context.jepa_masks)")
        self.assertEqual(official["recipe_sha256"], explicit["recipe_sha256"])
        self.assertEqual(official["sequence_sha256"], explicit["sequence_sha256"])
        self.assertEqual(drawn.call_args.kwargs, {"num_targets": 6, "placement": "center_edge"})
        self.assertEqual(six["masks"]["num_targets"], 6)
        self.assertNotEqual(six["recipe_sha256"], official["recipe_sha256"])
        # Only the masks differ: the same images, crops and initialization as the official run.
        for name in ("order", "views"):
            self.assertEqual(six["sequence_sha256"][name], official["sequence_sha256"][name])
        self.assertNotEqual(six["sequence_sha256"]["masks"], official["sequence_sha256"]["masks"])
        self.assertEqual([k for k in six["recipe"] if six["recipe"][k] != official["recipe"][k]], ["masks"])

    def test_cuda_is_never_replaced_by_cpu(self):
        with mock.patch("torch.cuda.is_available", return_value=False), \
                mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            train_cli.parse_args(["--overlay", "clean"])
        with mock.patch("torch.cuda.is_available", return_value=False), \
                mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            compare_cli.parse_args(["--clean_run", "a", "--spurious_run", "b"])


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        with Sandbox(cls.root) as box:
            cls.clean = box.train("clean")["path"]
            cls.spurious = box.train("spurious")["path"]
            cls.results_path = box.compare(cls.clean, cls.spurious)
        cls.results = json.loads(cls.results_path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_report_holds_metrics_provenance_and_figures(self):
        results, folder = self.results, self.results_path.parent
        self.assertEqual(results["status"], "complete")
        self.assertEqual(set(results["metrics"]), {"clean_trained", "spurious_trained", "official_frozen"})
        self.assertEqual(results["panel"]["images"], 300)
        self.assertTrue(all(row == [3] * 10 for row in results["panel"]["class_by_color"]))
        for name in results["files"]:
            self.assertTrue((folder / name).is_file(), name)
        for stem in ("feature_space_lined", "feature_space_clean", "feature_space_reference", "readable_vs_organizing"):
            self.assertIn(f"{stem}.png", results["files"])
            self.assertIn(f"{stem}.pdf", results["files"])
        lined = results["metrics"]["clean_trained"]["neighbours"]["lined"]
        self.assertEqual(lined["class"]["n"], 300)
        self.assertAlmostEqual(lined["line_color"]["chance"], 29 / 299, places=4)
        probe = results["metrics"]["spurious_trained"]["probes"]["line_color_from_lined"]
        self.assertEqual(probe["fit_images"] + probe["eval_images"], 300)
        self.assertTrue(Path(results["features"]["path"]).is_file())
        self.assertTrue(results["features"]["path"].startswith(str(self.root / "scratch")))
        self.assertIn("exposure", (folder / "summary.md").read_text(encoding="utf-8"))
        names = {check["check"] for check in results["verification"]}
        self.assertIn("same data order over every step", names)
        self.assertIn("official initialization fingerprint matches both runs", names)

    def test_every_encoder_sees_the_same_pixels(self):
        calls: dict[str, list[torch.Tensor]] = {}

        class Recorder(torch.nn.Module):
            def __init__(self, name):
                super().__init__()
                self.name, self.spec = name, SPEC

            def forward(self, images):
                calls.setdefault(self.name, []).append(images.clone())
                return images.flatten(1)[:, :4].float()

        with Sandbox(self.root):
            dataset = SpurCIFAR10Dataset(str(self.root))
            args = compare_cli.parse_args(["--clean_run", "a", "--spurious_run", "b", "--device", "cpu",
                                           "--eval_per_class", "5", "--num_workers", "0", "--batch_size", "16"])
            panel = compare_cli.build_panel(dataset, args)
            out = compare_cli.extract(dataset, panel, {n: Recorder(n) for n in ("a", "b", "c")}, args)
        self.assertEqual(len(calls["a"]), 2 * 4)  # two panels of 50 images in batches of 16
        for first, second, third in zip(calls["a"], calls["b"], calls["c"]):
            self.assertTrue(torch.equal(first, second) and torch.equal(first, third))
        self.assertNotEqual(out["input_sha256"]["clean"], out["input_sha256"]["lined"])

    def test_tampered_checkpoint_is_refused(self):
        record = json.loads(self.spurious.read_text(encoding="utf-8"))
        checkpoint = Path(record["checkpoint"])
        original = checkpoint.read_bytes()
        try:
            checkpoint.write_bytes(original + b"x")
            with Sandbox(self.root) as box, self.assertRaisesRegex(compare_cli.PairMismatch, "SHA-256"):
                box.compare(self.clean, self.spurious, "tampered")
        finally:
            checkpoint.write_bytes(original)

    def test_unmatched_or_swapped_runs_are_refused(self):
        changed = json.loads(self.spurious.read_text(encoding="utf-8"))
        changed["recipe"]["lr"] = 2e-5
        changed["recipe_sha256"] = pair.digest_json(changed["recipe"])
        other = self.root / "other_run.json"
        other.write_text(json.dumps(changed), encoding="utf-8")
        with Sandbox(self.root) as box:
            with self.assertRaisesRegex(compare_cli.PairMismatch, "recipe"):
                box.compare(self.clean, other, "unmatched")
            with self.assertRaisesRegex(compare_cli.PairMismatch, "overlay"):
                box.compare(self.spurious, self.clean, "swapped")

    def test_misaligned_features_are_refused(self):
        features = torch.load(self.results["features"]["path"], weights_only=True)
        features["ids"] = features["ids"].flip(0)
        path = self.root / "shuffled_features.pt"
        torch.save(features, path)
        with Sandbox(self.root) as box, self.assertRaisesRegex(compare_cli.PairMismatch, "alignment"):
            box.compare(self.clean, self.spurious, "shuffled", "--features", str(path))

    def test_stored_features_reproduce_the_metrics(self):
        with Sandbox(self.root) as box:
            path = box.compare(self.clean, self.spurious, "rerun", "--features", self.results["features"]["path"])
        rerun = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(rerun["metrics"], self.results["metrics"])


if __name__ == "__main__":
    unittest.main()
