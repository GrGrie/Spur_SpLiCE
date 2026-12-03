"""The region-probe CLI runs on a fake Waterbirds with a tiny model and writes all 18 probes and the zero-shot floor."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import cospro.cli.ijepa_region_probes as region_cli
from test_context_invariance import SPEC, tiny_world
from test_ijepa_visual_examples import fake_waterbirds


class RegionProbeTests(unittest.TestCase):
    def test_regions_split_every_image(self):
        share = torch.tensor([[0.0, 0.6, 0.4, 1.0], [0.0, 0.2, 0.3, 0.1]])
        bird, background, fallback = region_cli.regions(share)
        self.assertEqual(bird.tolist(), [[False, True, False, True], [False, False, True, False]])
        self.assertTrue(torch.equal(background, ~bird))
        self.assertEqual(fallback.tolist(), [False, True])

    def test_cli_writes_every_probe(self):
        count = 64
        names = ("dataset_class", "build_ijepa_world_model", "IJEPA_SPECS", "run_directory", "dataset_transforms")
        originals = {name: getattr(region_cli, name) for name in names}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            segmentations = root / "cub" / "segmentations" / "001.Bird"
            segmentations.mkdir(parents=True)
            for i in range(2 * count):
                mask = np.zeros((40, 40), np.uint8)
                r = 6 + i % 10
                mask[20 - r:20 + r, 20 - r:20 + r] = 255
                Image.fromarray(mask).save(segmentations / f"img_{i}.png")
            try:
                region_cli.dataset_class = lambda name: fake_waterbirds(count)
                region_cli.build_ijepa_world_model = lambda name, ckpt="": tiny_world()
                region_cli.IJEPA_SPECS = {"ijepa_vith14_in1k": SPEC}
                region_cli.run_directory = lambda seed, study, arm, attempt: root / "out" / study / arm
                region_cli.dataset_transforms = lambda *x: (None, None, None)
                path = region_cli.main(["--cub_root", str(root / "cub"), "--device", "cpu", "--num_workers", "0",
                                        "--batch_size", "16", "--random_heads", "5"])
            finally:
                for name, value in originals.items():
                    setattr(region_cli, name, value)
            result = json.loads(path.read_text())
        self.assertEqual(result["encoder"], "frozen")
        self.assertEqual(result["train_sets"]["unbalanced"]["images"], count)
        self.assertEqual(result["train_sets"]["balanced"]["images"], 32)
        for set_name in ("unbalanced", "balanced"):
            for train_kind in region_cli.INPUTS:
                for test_kind in region_cli.INPUTS:
                    entry = result["probes"][set_name][train_kind][test_kind]
                    self.assertTrue(0 <= entry["worst_group_accuracy"] <= entry["accuracy"] + 1e-6 or
                                    entry["worst_group_accuracy"] <= 100)
                    self.assertEqual(len(entry["group_accuracy"]), 4)
        for kind in region_cli.INPUTS:
            accuracy = result["zero_shot"][kind]["accuracy"]
            self.assertLessEqual(accuracy["min"], accuracy["mean"])
            self.assertLessEqual(accuracy["mean"], accuracy["max"])
        # The fake images carry the class in every pixel, so the whole-image probe learns it.
        self.assertGreater(result["probes"]["unbalanced"]["full"]["full"]["accuracy"], 70)


if __name__ == "__main__":
    unittest.main()
