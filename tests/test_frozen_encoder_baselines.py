"""The frozen-encoder baseline CLI probes a stand-in encoder on a fake Waterbirds on both training sets."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

import cospro.cli.frozen_encoder_baselines as baseline_cli
from test_ijepa_visual_examples import fake_waterbirds


def stand_in_encoder(name: str, device: str) -> baseline_cli.LoadedEncoder:
    """Four 'patch tokens' plus a class token, each a noisy copy of the mean image intensity."""

    module = torch.nn.Identity()

    def features(images: torch.Tensor) -> dict[str, torch.Tensor]:
        signal = images.mean(dim=(1, 2, 3))[:, None, None]
        tokens = signal + 0.1 * torch.randn(len(images), 5, 3)
        return baseline_cli.vit_pools(tokens, 1)

    return baseline_cli.LoadedEncoder(features, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), module)


class FrozenEncoderBaselineTests(unittest.TestCase):
    def test_vit_pools(self):
        tokens = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3)
        pools = baseline_cli.vit_pools(tokens, 1)
        self.assertEqual(pools["cls"].tolist(), [[0.0, 1.0, 2.0]])
        self.assertEqual(pools["mean"].tolist(), [[6.0, 7.0, 8.0]])
        self.assertEqual(set(baseline_cli.vit_pools(tokens, 0)), {"mean"})

    def test_every_encoder_states_its_supervision(self):
        for name, spec in baseline_cli.ENCODERS.items():
            with self.subTest(encoder=name):
                self.assertIn(spec.source, ("ijepa", "timm", "torchvision"))
                self.assertTrue(spec.labels)
        self.assertEqual(baseline_cli.ENCODERS["mae_vith14_in1k"].labels, "none")

    def test_cli_writes_both_training_sets(self):
        count = 64
        names = ("dataset_class", "load_encoder", "run_directory", "dataset_transforms")
        originals = {name: getattr(baseline_cli, name) for name in names}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            try:
                baseline_cli.dataset_class = lambda name: fake_waterbirds(count)
                baseline_cli.load_encoder = stand_in_encoder
                baseline_cli.run_directory = lambda seed, study, arm, attempt: root / study / arm
                baseline_cli.dataset_transforms = lambda *x: (None, None, None)
                paths = baseline_cli.main(["--encoders", "mae_vith14_in1k", "dino_vitb16_in1k", "--device", "cpu",
                                           "--num_workers", "0", "--batch_size", "16"])
            finally:
                for name, value in originals.items():
                    setattr(baseline_cli, name, value)
            results = [json.loads(path.read_text()) for path in paths]
        self.assertEqual([result["encoder"] for result in results], ["mae_vith14_in1k", "dino_vitb16_in1k"])
        for result in results:
            self.assertTrue(result["self_supervised"])
            self.assertEqual(result["train_sets"]["unbalanced"]["images"], count)
            self.assertEqual(result["train_sets"]["balanced"]["images"], 32)
            for pool in ("mean", "cls"):
                for set_name in ("unbalanced", "balanced"):
                    entry = result["probes"][pool][set_name]
                    self.assertEqual(len(entry["group_accuracy"]), 4)
                    self.assertLessEqual(entry["worst_group_accuracy"], entry["group_mean_accuracy"] + 1e-6)
            # The fake images carry the class in their intensity, so the probe learns it.
            self.assertGreater(result["probes"]["mean"]["unbalanced"]["accuracy"], 70)


if __name__ == "__main__":
    unittest.main()
