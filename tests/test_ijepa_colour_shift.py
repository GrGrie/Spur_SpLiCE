"""The colour-pull diagnostic of cospro.cli.ijepa_cifar_colour_shift and weighted logistic heads."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cospro.cli import ijepa_cifar_colour_followups as followups_cli
from cospro.cli import ijepa_cifar_colour_shift as shift_cli
from cospro.evaluation.logistic_probe import fit_logistic_probe

CLASSES = 10


def panel(per_group: int = 12, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    labels = np.repeat(np.arange(CLASSES), CLASSES * per_group)
    colors = np.tile(np.repeat(np.arange(CLASSES), per_group), CLASSES)
    order = np.random.RandomState(seed).permutation(len(labels))
    return labels[order], colors[order]


def synthetic_features(labels: np.ndarray, colors: np.ndarray, entangled: bool, seed: int) -> dict:
    """Class signal in dims 0-9; the line adds its colour in dims 10-19, or in the class dims when entangled."""

    generator = torch.Generator().manual_seed(seed)
    clean = torch.randn(len(labels), 24, generator=generator) * 0.8
    clean[torch.arange(len(labels)), torch.as_tensor(labels)] += 2.5
    lined = clean.clone()
    target = torch.as_tensor(colors) if entangled else torch.as_tensor(colors) + CLASSES
    lined[torch.arange(len(labels)), target] += 1.5
    return {"clean": clean.float(), "lined": lined.float()}


class WeightedProbeTests(unittest.TestCase):
    def test_equal_weights_match_the_plain_mean(self):
        generator = torch.Generator().manual_seed(1)
        x = torch.randn(60, 5, generator=generator)
        y = torch.arange(60) % 3
        plain, weighted = {}, {}
        fit_logistic_probe(x, y, x, y, num_classes=3, parameters=plain, verbose=False)
        fit_logistic_probe(x, y, x, y, num_classes=3, parameters=weighted, verbose=False,
                           sample_weight=torch.full((60,), 7.0))
        torch.testing.assert_close(plain["weight"], weighted["weight"], atol=1e-6, rtol=0)

    def test_invalid_weights_are_refused(self):
        x, y = torch.randn(9, 2), torch.arange(9) % 3
        for bad in (torch.ones(8), -torch.ones(9), torch.zeros(9)):
            with self.assertRaises(ValueError):
                fit_logistic_probe(x, y, x, y, num_classes=3, verbose=False, sample_weight=bad)


class WeightTests(unittest.TestCase):
    def test_neutral_and_biased_group_totals(self):
        labels, colors = panel(per_group=3)
        labels, colors = labels[:-7], colors[:-7]  # uneven groups
        cells = colors * CLASSES + labels
        aligned = colors == labels
        neutral = shift_cli.head_weights(labels, colors, CLASSES, None)
        biased = shift_cli.head_weights(labels, colors, CLASSES, 0.95)
        for weights in (neutral, biased):
            self.assertAlmostEqual(weights.sum(), len(labels), places=6)
        totals = np.array([neutral[cells == cell].sum() for cell in np.unique(cells)])
        np.testing.assert_allclose(totals, totals[0])
        self.assertAlmostEqual(biased[aligned].sum() / biased.sum(), 0.95, places=6)

    def test_half_split_halves_every_group(self):
        labels, colors = panel(per_group=5)
        fit = shift_cli.half_split(labels, colors, CLASSES, seed=3)
        cells = colors * CLASSES + labels
        for cell in np.unique(cells):
            self.assertEqual(int(fit[cells == cell].sum()), 2)
        self.assertFalse(np.array_equal(fit, shift_cli.half_split(labels, colors, CLASSES, seed=4)))


class MeasureTests(unittest.TestCase):
    def test_pull_counts_only_the_colour_class(self):
        labels, colors = panel(per_group=2)
        clean = torch.zeros(len(labels), CLASSES)
        clean[torch.arange(len(labels)), torch.as_tensor(labels)] = 3.0
        lined = clean.clone()
        lined[torch.arange(len(labels)), torch.as_tensor(labels)] -= 1.0  # any line weakens the true class
        lined += 0.5  # a shift shared by every class leaves the pull unchanged
        no_colour = shift_cli.shift_measures(clean, lined, labels, colors)
        self.assertAlmostEqual(no_colour["pull_misaligned"], 0.0, places=9)
        self.assertAlmostEqual(no_colour["pull_aligned"], 0.0, places=9)
        self.assertAlmostEqual(no_colour["flip_misaligned"], 0.0, places=9)
        lined[torch.arange(len(labels)), torch.as_tensor(colors)] += 4.0  # the colour pushes its own class
        coloured = shift_cli.shift_measures(clean, lined, labels, colors)
        self.assertAlmostEqual(coloured["pull_misaligned"], 4.0, places=9)
        self.assertAlmostEqual(coloured["pull_aligned"], 4.0, places=9)
        self.assertAlmostEqual(coloured["flip_misaligned"], 100.0, places=9)  # 4.5 > 3.5: every one flips
        by_colour = shift_cli.pull_by_colour(clean, lined, labels, colors)
        np.testing.assert_allclose(by_colour, 4.0)


class EndToEndTests(unittest.TestCase):
    def test_neutral_head_separates_entangled_encoders(self):
        labels, colors = panel(per_group=16)
        features = {"random_trained": synthetic_features(labels, colors, entangled=False, seed=0),
                    "spurious_trained": synthetic_features(labels, colors, entangled=True, seed=0)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "features.pt"
            torch.save({"labels": torch.as_tensor(labels), "colors": torch.as_tensor(colors), "features": features},
                       path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            (root / "results.json").write_text(json.dumps({"attempt_id": "eval_test",
                                                           "features": {"path": str(path), "sha256": sha}}))
            out = shift_cli.main(["--compare_dir", str(root), "--splits", "2"])
            results = json.loads((out / "results.json").read_text())
            self.assertTrue((out / "summary.md").is_file())
            self.assertTrue((out / "colour_shift.png").is_file())
        separate, entangled = results["encoders"]["random_trained"], results["encoders"]["spurious_trained"]
        # Colour in its own dims: only the head fitted on correlated weights reads it.
        self.assertGreater(separate["biased"]["pull_misaligned"]["mean"], 0.5)
        self.assertLess(abs(separate["neutral"]["pull_misaligned"]["mean"]), 0.3)
        # Colour inside the class dims: even the neutral head moves toward the colour's class.
        self.assertGreater(entangled["neutral"]["pull_misaligned"]["mean"], 0.5)
        difference = results["differences"]["spurious_trained - random_trained"]["neutral"]["pull_misaligned"]
        self.assertGreater(difference["mean"], 0.5)

    def test_balanced_draw_takes_the_same_rows_for_every_encoder(self):
        labels, colors = panel(per_group=30)
        features = {"random_trained": synthetic_features(labels, colors, entangled=False, seed=0),
                    "spurious_trained": synthetic_features(labels, colors, entangled=True, seed=1)}
        drawn = shift_cli.balanced_draw(labels, colors, CLASSES, 14, seed=5)
        cells = colors * CLASSES + labels
        self.assertTrue((np.bincount(cells[drawn], minlength=CLASSES * CLASSES) == 14).all())
        np.testing.assert_array_equal(drawn, shift_cli.balanced_draw(labels, colors, CLASSES, 14, seed=5))
        with self.assertRaises(ValueError):
            shift_cli.balanced_draw(labels, colors, CLASSES, 31, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "features.pt"
            torch.save({"labels": torch.as_tensor(labels), "colors": torch.as_tensor(colors), "features": features},
                       path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            (root / "results.json").write_text(json.dumps({"attempt_id": "eval_test",
                                                           "features": {"path": str(path), "sha256": sha}}))
            out = shift_cli.main(["--compare_dir", str(root), "--splits", "2", "--balanced_per_group", "14"])
            self.assertEqual(out.name, "colour_shift_balanced14")
            results = json.loads((out / "results.json").read_text())
            self.assertIn("diagnostic split", (out / "summary.md").read_text(encoding="utf-8"))
        self.assertEqual(results["head_names"], ["biased", "balanced"])
        self.assertEqual([draw["rows"] for draw in results["balanced_draws"]], [1400, 1400])
        self.assertNotEqual(results["balanced_draws"][0]["sha256"], results["balanced_draws"][1]["sha256"])
        self.assertLess(abs(results["encoders"]["random_trained"]["balanced"]["pull_misaligned"]["mean"]), 0.3)
        self.assertGreater(results["encoders"]["spurious_trained"]["balanced"]["pull_misaligned"]["mean"], 0.5)

    def test_wrong_features_file_is_refused(self):
        labels, colors = panel(per_group=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "features.pt"
            torch.save({"labels": torch.as_tensor(labels), "colors": torch.as_tensor(colors), "features": {}}, path)
            (root / "results.json").write_text(json.dumps({"features": {"path": str(path), "sha256": "0" * 64}}))
            with self.assertRaises(ValueError):
                shift_cli.main(["--compare_dir", str(root)])



class FollowupTests(unittest.TestCase):
    def test_leace_removes_linear_colour_information(self):
        labels, colors = panel(per_group=12)
        lined = synthetic_features(labels, colors, entangled=False, seed=2)["lined"]
        eraser = followups_cli.fit_leace(lined, colors, None, CLASSES)
        erased = followups_cli.erase(eraser, lined)
        self.assertEqual(eraser["rank"], CLASSES - 1)
        onehot = torch.nn.functional.one_hot(torch.as_tensor(colors, dtype=torch.long), CLASSES).double()
        cross = (erased - erased.mean(0)).T @ (onehot - onehot.mean(0)) / len(colors)
        self.assertLess(float(cross.abs().max()), 1e-8)
        # The class signal in dims 0-9 survives when the colour sits in its own dims.
        class_means = torch.stack([erased[torch.as_tensor(labels == c)].mean(0) for c in range(CLASSES)])
        self.assertGreater(float(class_means[:, :CLASSES].diagonal().mean() - class_means[:, :CLASSES].mean()), 1.5)

    def test_erasure_and_sweep_end_to_end(self):
        labels, colors = panel(per_group=16)
        features = {"random_trained": synthetic_features(labels, colors, entangled=False, seed=0)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "features.pt"
            torch.save({"labels": torch.as_tensor(labels), "colors": torch.as_tensor(colors), "features": features},
                       path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            (root / "results.json").write_text(json.dumps({"attempt_id": "eval_test",
                                                           "features": {"path": str(path), "sha256": sha}}))
            out = followups_cli.main(["--compare_dir", str(root), "--splits", "2", "--shares", "0.1,0.95"])
            results = json.loads((out / "results.json").read_text())
            self.assertTrue((out / "erasure.png").is_file() and (out / "sweep.png").is_file())
        erasure = results["erasure"]["random_trained"]
        self.assertGreater(erasure["none"]["colour_probe"]["mean"], 40)
        self.assertLess(erasure["decorrelated"]["colour_probe"]["mean"], 25)
        self.assertGreater(erasure["none"]["flip_misaligned"]["mean"], erasure["decorrelated"]["flip_misaligned"]["mean"])
        sweep = results["sweep"]["random_trained"]
        self.assertGreater(sweep["0.95"]["flip_misaligned"]["mean"], sweep["0.1"]["flip_misaligned"]["mean"])

if __name__ == "__main__":
    unittest.main()
