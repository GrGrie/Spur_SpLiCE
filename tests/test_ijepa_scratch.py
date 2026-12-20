"""Two-line Spur-CIFAR10, the biased-training guard, the patching masks, teacher spectra and full I-JEPA training."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from cospro.cli import ijepa_scratch_train as scratch_cli
from cospro.cli import ijepa_teacher_rank as rank_cli
from cospro.data.spur_cifar10 import PATTERN_BITS, SpurCIFAR10Dataset, channel_levels, pattern_values
from cospro.evaluation.jepa_diagnostics import block_masks
from cospro.evaluation.rank_metrics import spectrum_metrics
from cospro.methods import jepa_masking as masking
from cospro.methods.biased_training import UnbiasedTrainingSet, require_biased, training_set_record
from cospro.models.ijepa_scratch import build_scratch_world
from cospro.methods.scratch_ijepa import ScratchIJEPA

try:
    from tests.test_finetune_ijepa_datasets import FakeCIFAR10
except ModuleNotFoundError:  # run as a script: the tests folder itself is on the path
    from test_finetune_ijepa_datasets import FakeCIFAR10


def fake_dataset(directory: str) -> SpurCIFAR10Dataset:
    with mock.patch("cospro.data.spur_cifar10.datasets.CIFAR10", FakeCIFAR10):
        return SpurCIFAR10Dataset(directory)


class TwoLinePatternTests(unittest.TestCase):
    def test_ten_distinct_patterns_with_nagarajan_levels(self):
        self.assertEqual(len(set(PATTERN_BITS)), 10)
        self.assertEqual(channel_levels(0.5), (64, 191))
        self.assertEqual(pattern_values(0), ((64, 64, 64), 64))
        self.assertEqual(pattern_values(9), ((64, 64, 191), 191))

    def test_vertical_line_in_three_channels_and_horizontal_line_in_red(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = fake_dataset(directory)
            for pattern in range(10):
                clean = np.asarray(dataset.render(5, None))
                lined = np.asarray(dataset.render(5, pattern))
                vertical, horizontal = pattern_values(pattern)
                rows = [r for r in range(32) if r != 16]
                np.testing.assert_array_equal(lined[rows, 16], np.tile(vertical, (31, 1)))
                np.testing.assert_array_equal(lined[16, :, 0], np.full(32, horizontal))
                cols = [c for c in range(32) if c != 16]
                # Green and blue of the horizontal line keep the image; everything off the lines is untouched.
                np.testing.assert_array_equal(lined[16, cols, 1:], clean[16, cols, 1:])
                off = np.ones((32, 32), dtype=bool)
                off[16, :] = off[:, 16] = False
                np.testing.assert_array_equal(lined[off], clean[off])


class BiasedTrainingTests(unittest.TestCase):
    def test_train_split_is_biased_and_subsets_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = fake_dataset(directory)
            ids = np.asarray(dataset.get_subset("train").indices)
            record = require_biased(training_set_record(dataset, ids), 0.94)
            self.assertTrue(record["biased"])
            self.assertGreater(record["aligned_share"], 0.94)
            with self.assertRaises(UnbiasedTrainingSet):
                training_set_record(dataset, ids[:100])
            uniform = np.random.RandomState(0).randint(0, 10, size=len(ids))
            with self.assertRaises(UnbiasedTrainingSet):
                require_biased(training_set_record(dataset, ids, uniform), 0.94)


class MaskingTests(unittest.TestCase):
    def test_official_draws_are_reproduced(self):
        a, b = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
        for _ in range(20):
            official = block_masks(14, a)
            ours = masking.sample_block_masks(14, b, min_context=1)
            self.assertTrue(torch.equal(official[0], ours[0]) and torch.equal(official[1], ours[1]))

    def test_center_and_edge_blocks(self):
        generator = torch.Generator().manual_seed(0)
        for grid in (8, 14):
            for _ in range(50):
                targets, context = masking.sample_block_masks(grid, generator, num_targets=6, placement="center_edge")
                blocks = targets.reshape(6, grid, grid)
                centre = grid // 2
                self.assertTrue(bool(blocks[0, centre - 1:centre + 1, centre - 1:centre + 1].any()))
                edge = blocks[1]
                self.assertTrue(bool(edge[0].any() or edge[-1].any() or edge[:, 0].any() or edge[:, -1].any()))
                self.assertFalse(bool((context & targets.any(0)).any()))
                self.assertGreaterEqual(int(context.sum()), 4)

    def test_many_targets_keep_a_context(self):
        masks = masking.batch_masks(16, 8, torch.Generator().manual_seed(1), num_targets=10)
        self.assertEqual(tuple(masks["targets"].shape), (10, 16, 64))
        self.assertTrue((masks["context"].sum(dim=1) >= 4).all())


class SpectrumTests(unittest.TestCase):
    def test_isotropic_and_collapsed_features(self):
        generator = torch.Generator().manual_seed(0)
        isotropic = spectrum_metrics(torch.randn(4000, 16, generator=generator))
        self.assertGreater(isotropic["effective_rank"], 15)
        self.assertGreater(isotropic["rankme"], 15)
        collapsed = spectrum_metrics(torch.randn(500, 1, generator=generator) @ torch.randn(1, 16, generator=generator))
        self.assertLess(collapsed["effective_rank"], 1.01)
        self.assertEqual(collapsed["numerical_rank"], 1)


class ScratchTrainingTests(unittest.TestCase):
    def test_every_weight_trains_and_the_teacher_follows_by_ema(self):
        model = ScratchIJEPA(*build_scratch_world("vit_tiny", 32, 8, seed=0))
        self.assertTrue(model.context.patch_embed.proj.weight.requires_grad)
        self.assertFalse(model.context.pos_embed.requires_grad)
        self.assertFalse(any(p.requires_grad for p in model.target.parameters()))
        self.assertTrue(torch.equal(model.target.blocks[0].attn.qkv.weight, model.context.blocks[0].attn.qkv.weight))

    def test_end_to_end_on_spur_cifar10_and_teacher_rank(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("cospro.data.spur_cifar10.datasets.CIFAR10", FakeCIFAR10), \
                mock.patch.dict(os.environ, {"SPUR_SPLICE_OUTPUT_ROOT": str(Path(directory) / "out"),
                                             "SPUR_SPLICE_SCRATCH_ROOT": str(Path(directory) / "scratch")}):
            path = scratch_cli.main(["--dataset", "spur_cifar10", "--data_folder", directory, "--device", "cpu",
                                     "--arch", "vit_tiny", "--patch_size", "8", "--epochs", "1", "--warmup_epochs", "0",
                                     "--batch_size", "16", "--max_train_images", "64", "--num_workers", "0",
                                     "--num_targets", "6", "--target_placement", "center_edge", "--final_test",
                                     "--rank_tokens_images", "8", "--attempt_id", "t"])
            record = json.loads(Path(path).read_text(encoding="utf-8"))
            ranks = rank_cli.main(["--scratch_run", str(path), "--no-reference", "--data_folder", directory,
                                   "--device", "cpu", "--images", "40", "--token_images", "4", "--num_workers", "0",
                                   "--attempt_id", "r"])
            rank = json.loads(Path(ranks).read_text(encoding="utf-8"))
        self.assertTrue(record["training_set"]["biased"])
        self.assertEqual(record["training_set"]["split"], "train")
        self.assertFalse(record["labels_used_in_training"])
        self.assertEqual(record["masks"]["num_targets"], 6)
        self.assertEqual(record["headline"]["split"], "test")
        self.assertIn("effective_rank", record["teacher_rank"]["image"])
        self.assertIn("probe/val_wga_balanced", scratch_cli.flat_probe_log(record["probes"][-1]))
        teacher = next(iter(rank["teachers"].values()))
        self.assertEqual(set(teacher["spectrum"]), {"clean", "pattern"})

    def test_end_to_end_on_waterbirds(self):
        try:
            from tests.golden_support import write_waterbirds_fixture
        except ModuleNotFoundError:
            from golden_support import write_waterbirds_fixture
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(scratch_cli.MINIMUM_ALIGNED, {"waterbirds": 0.7}), \
                mock.patch.dict(os.environ, {"SPUR_SPLICE_OUTPUT_ROOT": str(Path(directory) / "out"),
                                             "SPUR_SPLICE_SCRATCH_ROOT": str(Path(directory) / "scratch")}):
            root = write_waterbirds_fixture(Path(directory) / "data")
            path = scratch_cli.main(["--dataset", "waterbirds", "--data_folder", str(root), "--device", "cpu",
                                     "--arch", "vit_tiny", "--image_size", "32", "--patch_size", "8", "--epochs", "1",
                                     "--warmup_epochs", "0", "--batch_size", "8", "--num_workers", "0",
                                     "--rank_tokens_images", "4", "--no-save_checkpoint", "--attempt_id", "w"])
            record = json.loads(Path(path).read_text(encoding="utf-8"))
        self.assertTrue(record["training_set"]["biased"])
        self.assertEqual(record["training_set"]["images"], 48)
        self.assertEqual(record["probes"][-1]["val"]["balanced"]["fit_images"], 24)
        self.assertEqual(record["headline"]["split"], "val")


if __name__ == "__main__":
    unittest.main()
