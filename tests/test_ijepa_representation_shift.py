"""The representation-shift measures on known inputs, and the clean-versus-line run end to end on fake CIFAR-10."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from cospro.cli import ijepa_representation_shift as shift_cli
from cospro.data.spur_cifar10 import SpurCIFAR10Dataset
from cospro.evaluation import representation_shift as rs
from cospro.methods.partial_finetune import IJEPABackbone, PartialFineTune, trainable_state
from cospro.models.ijepa import IJEPAEncoder
try:
    from tests.test_finetune_ijepa_datasets import TINY, FakeCIFAR10
except ModuleNotFoundError:  # run as a script: the tests folder itself is on the path
    from test_finetune_ijepa_datasets import TINY, FakeCIFAR10


class MeasureTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(200, 16, generator=torch.Generator().manual_seed(0))

    def test_identical_sets_align_fully(self):
        self.assertAlmostEqual(rs.linear_cka(self.x, self.x), 1.0, places=6)
        neighbours = rs.nearest_neighbours(self.x, 5)
        self.assertEqual(rs.neighbour_overlap(neighbours, neighbours), 1.0)
        self.assertTrue(torch.allclose(rs.cosine_rows(self.x, self.x), torch.ones(200, dtype=torch.float64)))

    def test_neighbours_exclude_the_image_itself(self):
        neighbours = rs.nearest_neighbours(self.x, 3, chunk=7)
        self.assertFalse((neighbours == torch.arange(200).unsqueeze(1)).any())

    def test_a_fixed_vector_per_attribute_is_fully_common(self):
        attribute = torch.arange(200) % 4
        directions = torch.randn(4, 16)
        self.assertAlmostEqual(rs.explained_by_attribute(directions[attribute], attribute), 1.0, places=6)
        centred = self.x - self.x.mean(0)
        self.assertLess(rs.explained_by_attribute(centred, torch.zeros(200, dtype=torch.long)), 1e-6)

    def test_probe_subspace_holds_the_probe_directions(self):
        weight = torch.zeros(3, 16)
        weight[0, 0], weight[1, 1] = 1.0, 1.0
        parameters = {"weight": weight, "scale": torch.ones(16)}
        basis = rs.probe_subspace(parameters)
        self.assertEqual(tuple(basis.shape), (16, 2))
        inside = torch.zeros(1, 16)
        inside[0, 0] = 1.0
        outside = torch.zeros(1, 16)
        outside[0, 5] = 1.0
        self.assertAlmostEqual(rs.share_in_subspace(inside, basis), 1.0, places=6)
        self.assertAlmostEqual(rs.share_in_subspace(outside, basis), 0.0, places=6)

    def test_effective_rank_counts_equal_directions(self):
        x = torch.zeros(4, 8)
        for row in range(4):
            x[row, row] = 1.0
        # Centred, four orthogonal points span three equal directions.
        self.assertAlmostEqual(rs.effective_rank(x), 3.0, places=4)


class RenderTests(unittest.TestCase):
    def test_clean_render_has_no_line(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("cospro.data.spur_cifar10.datasets.CIFAR10", FakeCIFAR10):
            dataset = SpurCIFAR10Dataset(directory)
            clean = np.asarray(dataset.render(0, None))
            lined = np.asarray(dataset.get_input(0))
            source = np.asarray(dataset.train_dataset[0][0])
        np.testing.assert_array_equal(clean, source)
        self.assertTrue((clean[16] != lined[16]).any())
        self.assertTrue((clean[:, 16] != lined[:, 16]).any())
        off_lines = np.ones((32, 32), dtype=bool)
        off_lines[16, :] = off_lines[:, 16] = False
        np.testing.assert_array_equal(clean[off_lines], lined[off_lines])


class EndToEndTests(unittest.TestCase):
    def run_cli(self, directory: str, extra: list[str]) -> dict:
        with mock.patch("cospro.data.spur_cifar10.datasets.CIFAR10", FakeCIFAR10), \
                mock.patch.object(shift_cli, "build_ijepa_encoder", lambda model, ckpt: (self.encoder(), None)), \
                mock.patch.object(shift_cli, "IJEPA_SPECS", {"ijepa_vith14_in1k": TINY}), \
                mock.patch.object(shift_cli, "run_directory", lambda *args: Path(directory) / args[2]):
            path = shift_cli.main(["--data_folder", directory, "--device", "cpu", "--limit", "200",
                                   "--num_workers", "0", "--batch_size", "50", "--pairs", "500", *extra])
            return json.loads(Path(path).read_text())

    @staticmethod
    def encoder() -> IJEPAEncoder:
        torch.manual_seed(0)
        return IJEPAEncoder(TINY)

    def test_frozen_and_finetuned_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            frozen = self.run_cli(directory, [])
            model = PartialFineTune(IJEPABackbone(self.encoder()), 10, trainable_blocks=1)
            checkpoint = Path(directory) / "finetuned.pt"
            torch.save({"model": "ijepa_vith14_in1k", "trainable_blocks": 1,
                        "state_dict": trainable_state(model)}, checkpoint)
            finetuned = self.run_cli(directory, ["--finetuned", str(checkpoint)])
        self.assertEqual(frozen["arm"], "ijepa_vith14_in1k")
        self.assertEqual(finetuned["arm"], "ijepa_vith14_in1k_finetuned")
        self.assertEqual(len(frozen["per_color"]), 10)
        self.assertIn("class_probe", frozen["per_color"]["cat_color"])
        self.assertNotIn("finetuned_head", frozen["per_color"]["cat_color"])
        self.assertIn("finetuned_head", finetuned["per_color"]["dog_color"])
        self.assertIn("finetuned_head", finetuned["geometry"]["accuracy"])
        self.assertLessEqual(frozen["geometry"]["linear_cka"], 1.0 + 1e-9)
        self.assertEqual(frozen["images"], {"val": 200, "test": 200})


if __name__ == "__main__":
    unittest.main()
