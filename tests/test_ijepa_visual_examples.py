"""The visual-examples CLI runs on a fake Waterbirds with a tiny model and its maps add up."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import cospro.cli.ijepa_visual_examples as visuals_cli
from test_context_invariance import SPEC, tiny_world


def fake_waterbirds(count: int):
    y = torch.tensor([i % 2 for i in range(2 * count)])
    a = torch.tensor([(i // 2) % 2 for i in range(2 * count)])
    names = np.array([f"001.Bird/img_{i}.jpg" for i in range(2 * count)])

    class Subset(torch.utils.data.Dataset):
        def __init__(self, indices):
            self.indices = np.array(indices)

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            j = int(self.indices[i])
            generator = torch.Generator().manual_seed(j)
            image = torch.randn(3, 28, 28, generator=generator) + y[j] + 0.5 * a[j]
            return image, y[j], torch.tensor([a[j], y[j]])

    class FakeWaterbirds:
        image_size, mean, std = 28, (0, 0, 0), (1, 1, 1)
        _input_array = names

        def __init__(self, folder):
            pass

        def get_subset(self, split, transform=None):
            if split in ("train", "cb_train"):
                return Subset(range(count))
            if split == "ds_train":
                return Subset(range(32))
            return Subset(range(count, 2 * count))

    return FakeWaterbirds


class VisualExamplesTests(unittest.TestCase):
    def test_cli_writes_maps_that_average_to_the_image_score(self):
        count = 64
        names = ("dataset_class", "build_ijepa_world_model", "IJEPA_SPECS", "run_directory", "dataset_transforms")
        originals = {name: getattr(visuals_cli, name) for name in names}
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
                visuals_cli.dataset_class = lambda name: fake_waterbirds(count)
                visuals_cli.build_ijepa_world_model = lambda name, ckpt="": tiny_world()
                visuals_cli.IJEPA_SPECS = {"ijepa_vith14_in1k": SPEC}
                visuals_cli.run_directory = lambda seed, study, arm, attempt: root / "out" / study / arm
                visuals_cli.dataset_transforms = lambda *x: (None, None, None)
                path = visuals_cli.main(["--cub_root", str(root / "cub"), "--device", "cpu", "--num_workers", "0",
                                         "--batch_size", "16", "--blocks", "2,3", "--attention_blocks", "2",
                                         "--min_bird_patches", "1", "--surprise_draws", "2",
                                         "--grid_per_quartile", "3"])
            finally:
                for name, value in originals.items():
                    setattr(visuals_cli, name, value)
            result = json.loads(path.read_text())
            if os.environ.get("KEEP_VISUALS"):
                Path(os.environ["KEEP_VISUALS"]).write_text(path.read_text())
        self.assertEqual(result["blocks"], [2, 3, 4])
        self.assertEqual(len(result["examples"]), 8)
        self.assertEqual({entry["group"] for entry in result["examples"]}, set(result["group_names"]))
        for entry in result["examples"]:
            self.assertEqual(len(entry["bird_share"]), 16)
            self.assertEqual(set(entry["depth"]), {"2", "3", "4"})
            dilution = entry["dilution"]
            self.assertAlmostEqual(np.mean(dilution["biased_token_score"]), dilution["image_score"], places=2)
            self.assertAlmostEqual(dilution["bird_votes"] + dilution["background_votes"], dilution["image_score"],
                                   places=2)
            removed = [value for value in entry["mixing"]["class_bird_removed"] if value is not None]
            self.assertAlmostEqual(np.mean(removed), entry["mixing"]["image_score_bird_removed"], places=2)
            imagined = entry["predictor"]["imagined_score"]
            for share, value in zip(entry["bird_share"], imagined):
                self.assertEqual(value is not None, share >= 0.5)
            self.assertEqual(len(entry["signal"]["draws"]), 3)
            self.assertEqual(len(entry["mixing"]["attention"]["2"]["bird"]), 16)
            self.assertTrue(math.isclose(sum(entry["mixing"]["attention"]["2"]["bird"]), 1.0, abs_tol=1e-3))
        quartiles = result["area_grid"]["quartiles"]
        self.assertEqual(len(quartiles), 4)
        self.assertEqual(sum(quartile["images"] for quartile in quartiles), 32)
        self.assertTrue(all(len(quartile["examples"]) <= 3 for quartile in quartiles))


if __name__ == "__main__":
    unittest.main()
