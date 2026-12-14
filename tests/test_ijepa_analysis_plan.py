"""Experiments 1-3 of docs/notes/IJEPA_ANALYSIS_PLAN_2026_12_14.md: the random-colour arm, the WGA evaluation of
the CIFAR line arms and the Waterbirds bird/background sensitivity.

Training and evaluation run end to end on fake CIFAR-10 with a tiny I-JEPA, as in test_ijepa_cifar_line_pair.
"""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from cospro.cli import ijepa_cifar_line_eval as eval_cli
from cospro.cli import ijepa_waterbirds_sensitivity as sensitivity_cli
from cospro.data.spur_cifar10 import SpurCIFAR10Dataset
from cospro.methods import cifar_line_pair as pair
from cospro.models.ijepa import IJEPAEncoder

try:
    from tests.test_finetune_ijepa_datasets import FakeCIFAR10
    from tests.test_ijepa_cifar_line_pair import SPEC, Sandbox, tiny_world
except ModuleNotFoundError:  # run as a script: the tests folder itself is on the path
    from test_finetune_ijepa_datasets import FakeCIFAR10
    from test_ijepa_cifar_line_pair import SPEC, Sandbox, tiny_world


class RandomOverlayTests(unittest.TestCase):
    def test_random_colours_ignore_the_class(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("cospro.data.spur_cifar10.datasets.CIFAR10", FakeCIFAR10):
            dataset = SpurCIFAR10Dataset(directory)
            ids = np.asarray(dataset.get_subset("train").indices)
            colors = pair.training_overlay(dataset, ids, "random")
            labels = dataset.y_array[torch.as_tensor(ids)].numpy()
            with mock.patch.object(type(dataset), "y_array", new_callable=mock.PropertyMock) as labels_read:
                again = pair.training_overlay(dataset, ids, "random")
                labels_read.assert_not_called()
        np.testing.assert_array_equal(colors, again)
        self.assertEqual(colors.shape, ids.shape)
        self.assertLess(abs(float((colors == labels).mean()) - 0.1), 0.02)
        self.assertTrue((np.bincount(colors, minlength=10) > 0.08 * len(ids)).all())


def eval_args(root: Path, runs: list[Path], attempt: str, *extra: str) -> list[str]:
    return [*[item for run in runs for item in ("--run", str(run))], "--data_folder", str(root), "--device", "cpu",
            "--train_per_class", "40", "--eval_per_class", "20", "--num_workers", "0", "--batch_size", "64",
            "--pairs", "300", "--attempt_id", attempt, *extra]


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        with Sandbox(cls.root) as box, mock.patch.object(eval_cli, "build_ijepa_world_model", tiny_world):
            cls.runs = {overlay: box.train(overlay)["path"] for overlay in ("clean", "spurious", "random")}
            cls.random_record = json.loads(cls.runs["random"].read_text(encoding="utf-8"))
            cls.results_path = Path(eval_cli.main(eval_args(cls.root, list(cls.runs.values()), "e")))
        cls.results = json.loads(cls.results_path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_random_arm_is_matched_and_carries_lines(self):
        record = self.random_record
        spurious = json.loads(self.runs["spurious"].read_text(encoding="utf-8"))
        self.assertEqual(record["recipe_sha256"], spurious["recipe_sha256"])
        self.assertEqual(record["sequence_sha256"], spurious["sequence_sha256"])
        self.assertGreater(record["signal_check"]["input_differs_from_clean"], 0)
        self.assertLess(record["overlay"]["color_equals_class"], 0.2)
        self.assertFalse(record["labels_used_in_training"])

    def test_report_holds_heads_panel_and_predictions(self):
        results, folder = self.results, self.results_path.parent
        names = {"clean_trained", "spurious_trained", "random_trained", "official_frozen"}
        self.assertEqual(results["status"], "complete")
        self.assertEqual(set(results["heads"]), names)
        self.assertEqual(set(results["metrics"]), names)
        self.assertEqual(results["train"]["images"], 400)
        self.assertEqual(results["eval"]["images"], 200)
        self.assertGreater(results["train"]["color_equals_class"], 0.8)
        for name in names:
            for head in ("biased", "balanced"):
                entry = results["heads"][name][head]
                self.assertLessEqual(entry["worst_group_accuracy"], entry["accuracy"])
                self.assertEqual(sum(map(sum, entry["group_counts"])), 200)
        subset = results["balanced_subset"]
        self.assertEqual(results["heads"]["clean_trained"]["balanced"]["fit_images"], subset["images"])
        self.assertEqual(subset["images"], subset["groups"] * subset["per_group"])
        with (folder / "predictions.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 200)
        self.assertIn("random_trained_biased", rows[0])
        self.assertTrue(Path(results["features"]["path"]).is_file())
        summary = (folder / "summary.md").read_text(encoding="utf-8")
        self.assertIn("random colours", summary)
        self.assertIn("same final step (clean vs random)", {c["check"] for c in results["verification"]})

    def test_two_runs_of_one_overlay_are_refused(self):
        with Sandbox(self.root), mock.patch.object(eval_cli, "build_ijepa_world_model", tiny_world), \
                self.assertRaisesRegex(eval_cli.PanelMismatch, "two runs with overlay"):
            eval_cli.main(eval_args(self.root, [self.runs["clean"], self.runs["clean"]], "dup"))

    def test_unmatched_run_is_refused(self):
        changed = json.loads(self.runs["random"].read_text(encoding="utf-8"))
        changed["sequence_sha256"]["masks"] = "0" * 64
        other = self.root / "other_random.json"
        other.write_text(json.dumps(changed), encoding="utf-8")
        with Sandbox(self.root), mock.patch.object(eval_cli, "build_ijepa_world_model", tiny_world), \
                self.assertRaisesRegex(eval_cli.PanelMismatch, "masks"):
            eval_cli.main(eval_args(self.root, [self.runs["clean"], other], "unmatched"))


class HeadScoringTests(unittest.TestCase):
    def test_balanced_rows_take_the_same_count_from_every_group(self):
        labels = np.repeat(np.arange(10), 50)
        colors = labels.copy()
        colors[::10] = (labels[::10] + 1) % 10  # 5 misaligned images per class
        rows, info = eval_cli.balanced_rows(labels, colors, seed=0)
        self.assertEqual(info["per_group"], 5)
        self.assertEqual(info["groups"], 20)
        cells = colors[rows] * 10 + labels[rows]
        self.assertTrue((np.unique(cells, return_counts=True)[1] == 5).all())

    def test_score_splits_aligned_and_misaligned(self):
        labels = np.repeat(np.arange(10), 20)
        colors = np.tile(np.arange(10), 20)
        predictions = colors.copy()  # a head that reads only the colour
        result = eval_cli.score(predictions, labels, colors)
        self.assertEqual(result["aligned_accuracy"], 100.0)
        self.assertEqual(result["misaligned_accuracy"], 0.0)
        self.assertEqual(result["worst_group_accuracy"], 0.0)
        self.assertEqual(result["accuracy"], 10.0)


class SensitivityTests(unittest.TestCase):
    def test_measure_and_shifts(self):
        torch.manual_seed(0)
        encoder = IJEPAEncoder(SPEC).eval()
        with torch.no_grad():
            encoder.pos_embed.normal_()
        images = torch.randn(6, 3, SPEC.image_size, SPEC.image_size)
        subset = [(image, 0, torch.zeros(2, dtype=torch.long)) for image in images]
        grid = SPEC.image_size // SPEC.patch_size
        share = torch.zeros(6, grid * grid)
        share[:3, :4] = 1.0  # images 0-2 have a bird in the first four patches; images 3-5 have none
        args = SimpleNamespace(batch_size=4, num_workers=0, device="cpu")
        pooled = sensitivity_cli.measure(encoder, subset, share, args)
        self.assertEqual(set(pooled), {"whole", "whole_bird", "whole_background", "bird_only", "background_only"})
        with torch.no_grad():
            whole = encoder.patch_tokens(images)
            alone = encoder.patch_tokens(images[:1], keep=(share[:1] > 0))
        torch.testing.assert_close(pooled["whole"], whole.mean(dim=1))
        torch.testing.assert_close(pooled["bird_only"][0], alone[0, :4].mean(dim=0))
        distance, cosine, scale = sensitivity_cli.shifts(pooled, pairs=200, seed=0)
        self.assertGreater(scale, 0)
        # Without a bird every patch counts as bird and as background, so nothing is removed.
        np.testing.assert_allclose(distance["vector_background_removed"][3:], 0, atol=1e-6)
        np.testing.assert_allclose(cosine["vector_bird_removed"][3:], 1, atol=1e-6)
        self.assertTrue((distance["vector_bird_removed"][:3] > 0).all())

    def test_run_labels_keep_the_study(self):
        path = Path("outputs/seeds/ijepa_regularizers_v2/seed_00/arm/job1/run.json")
        self.assertEqual(sensitivity_cli.run_label(path, {"arm": "arm"}), "ijepa_regularizers_v2/arm")


if __name__ == "__main__":
    unittest.main()
