"""finetune_ijepa runs on Spur-CIFAR10: ten classes, a hundred groups and 224-pixel encoder inputs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from cospro.cli import finetune_ijepa
from cospro.methods.partial_finetune import IJEPABackbone
from cospro.models.ijepa import IJEPAEncoder, IJEPASpec

TINY = IJEPASpec("tiny.pth.tar", image_size=28, patch_size=14, embed_dim=8, depth=2, num_heads=2)


class FakeCIFAR10:
    """torchvision.datasets.CIFAR10 with random 32-pixel images and cycling labels."""

    def __init__(self, root, train=True, download=False):
        count = 20000 if train else 3000
        rng = np.random.RandomState(0 if train else 1)
        self.pixels = rng.randint(0, 255, size=(count, 32, 32, 3), dtype=np.uint8)
        self.targets = [index % 10 for index in range(count)]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return Image.fromarray(self.pixels[index]), self.targets[index]


class FinetuneSpurCIFAR10Tests(unittest.TestCase):
    def test_group_names_follow_group_ids(self):
        dataset = mock.Mock(name="dataset")
        dataset.name = "spur_cifar10"
        dataset._metadata_fields = ["line_color", "y"]
        dataset._metadata_map = {"line_color": ["red", "blue"], "y": ["cat", "dog"]}
        self.assertEqual(finetune_ijepa.group_names(dataset),
                         ("cat with red", "cat with blue", "dog with red", "dog with blue"))

    def test_runs_end_to_end_on_spur_cifar10(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("cospro.data.spur_cifar10.datasets.CIFAR10", FakeCIFAR10), \
                mock.patch.object(finetune_ijepa, "build_backbone",
                                  lambda model, checkpoint: IJEPABackbone(IJEPAEncoder(TINY))), \
                mock.patch.object(finetune_ijepa, "input_size", lambda model: TINY.image_size), \
                mock.patch.object(finetune_ijepa, "run_directory",
                                  lambda *args: Path(directory) / "run"):
            path = finetune_ijepa.main([
                "--dataset", "spur_cifar10", "--data_folder", directory, "--device", "cpu",
                "--epochs", "2", "--report_last", "1", "--batch_size", "16", "--num_workers", "0",
                "--trainable_blocks", "1", "--final_test", "--no-save_checkpoint",
                "--train_split", "ds_train",
            ])
            payload = json.loads(Path(path).read_text())
        self.assertEqual(payload["config"]["num_classes"], 10)
        test = payload["final"]["dfr_head"]["test"]
        self.assertEqual(len(test["group_accuracy"]), 100)
        self.assertIn("cat with cat_pattern", test["group_accuracy"])
        self.assertIn("mean", payload["worst_group_accuracy"]["finetuned_head"])


if __name__ == "__main__":
    unittest.main()
