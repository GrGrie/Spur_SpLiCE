"""Continued I-JEPA pretraining with R1: the swap, the losses, the EMA and an end-to-end run on a tiny model."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import cospro.cli.ijepa_continued_pretraining as continued_cli
import cospro.cli.ijepa_diagnostics_round2 as round2_cli
from cospro.methods.context_invariance import (
    ContinuedIJEPA, apply_continued_state, dilate, invariance_loss, momentum_at, sample_masks, swap_regions,
)
from cospro.models.ijepa import IJEPAEncoder, IJEPAPredictor, IJEPASpec

SPEC = IJEPASpec("tiny", image_size=28, patch_size=7, embed_dim=16, depth=4, num_heads=2)


def tiny_world(seed: int = 0) -> tuple[IJEPAEncoder, IJEPAEncoder, IJEPAPredictor]:
    torch.manual_seed(seed)
    target, context = IJEPAEncoder(SPEC), IJEPAEncoder(SPEC)
    context.load_state_dict(target.state_dict())
    predictor = IJEPAPredictor(16, 16, 8, 2, 2)
    with torch.no_grad():
        for module in (target, context):
            module.pos_embed.normal_()
        context.pos_embed.copy_(target.pos_embed)
        predictor.predictor_pos_embed.normal_()
    return target, context, predictor


class SwapTests(unittest.TestCase):
    def test_swap_replaces_exactly_the_region(self):
        images = torch.arange(2 * 3 * 28 * 28, dtype=torch.float32).view(2, 3, 28, 28)
        region = torch.zeros(2, 16, dtype=torch.bool)
        region[0, 5] = True  # row 1, column 1 of the 4x4 grid
        swapped = swap_regions(images, region, torch.tensor([1, 0]), 7)
        torch.testing.assert_close(swapped[0, :, 7:14, 7:14], images[1, :, 7:14, 7:14])
        outside = torch.ones(28, 28, dtype=torch.bool)
        outside[7:14, 7:14] = False
        torch.testing.assert_close(swapped[0][:, outside], images[0][:, outside])
        torch.testing.assert_close(swapped[1], images[1])

    def test_dilate_grows_by_the_margin(self):
        region = torch.zeros(1, 25, dtype=torch.bool)
        region[0, 12] = True  # centre of a 5x5 grid
        self.assertEqual(int(dilate(region, 5, 0).sum()), 1)
        self.assertEqual(int(dilate(region, 5, 1).sum()), 9)
        self.assertEqual(int(dilate(region, 5, 2).sum()), 25)

    def test_invariance_loss_ignores_scale_and_masked_patches(self):
        torch.manual_seed(0)
        teacher = torch.randn(2, 16, 8)
        outside = torch.ones(2, 16, dtype=torch.bool)
        self.assertLess(float(invariance_loss(3 * teacher + 1, teacher, outside)), 1e-6)
        student = teacher.clone()
        student[:, :4] = torch.randn(2, 4, 8)
        outside[:, :4] = False
        self.assertLess(float(invariance_loss(student, teacher, outside)), 1e-6)
        self.assertGreater(float(invariance_loss(student, teacher, torch.ones_like(outside))), 0.01)

    def test_masks_have_the_expected_shapes(self):
        masks = sample_masks(3, 4, torch.Generator().manual_seed(0), (0.2, 0.5))
        self.assertEqual(tuple(masks["targets"].shape), (4, 3, 16))
        self.assertEqual(tuple(masks["context"].shape), (3, 16))
        self.assertTrue(masks["region"].any(dim=1).all())
        self.assertFalse((masks["context"] & masks["targets"].any(dim=0)).any())

    def test_target_blocks_are_configurable_and_the_default_stays_official(self):
        def draw(**options):
            return sample_masks(8, 16, torch.Generator().manual_seed(0), (0.2, 0.5), **options)

        official, explicit, six = draw(), draw(num_targets=4, placement="random"), draw(num_targets=6)
        blocks = torch.Generator().manual_seed(0)
        first = continued_cli.sample_masks.__globals__["block_masks"](16, blocks)[0]
        self.assertTrue(torch.equal(official["targets"][:, 0], first))
        for key in official:
            self.assertTrue(torch.equal(official[key], explicit[key]))
        self.assertEqual(tuple(six["targets"].shape), (6, 8, 256))
        self.assertTrue(six["targets"].any(dim=2).all())
        self.assertFalse((six["context"] & six["targets"].any(dim=0)).any())
        self.assertLess(int(six["context"].sum()), int(official["context"].sum()))


class ContinuedModelTests(unittest.TestCase):
    def test_only_the_tail_and_predictor_train_and_ema_moves_the_target(self):
        model = ContinuedIJEPA(*tiny_world(), trainable_blocks=2, gradient_checkpointing=True).train()
        trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        self.assertTrue(all(name.startswith(("context.blocks.2", "context.blocks.3", "context.norm", "predictor."))
                            for name in trainable))
        self.assertNotIn("predictor.predictor_pos_embed", trainable)
        images = torch.randn(4, 3, 28, 28)
        masks = sample_masks(4, 4, torch.Generator().manual_seed(1), (0.2, 0.5))
        targets = model.target_tokens(images)
        ijepa = model.ijepa_loss(images, masks, targets)
        inv, share = model.r1_loss(images, masks["region"], torch.roll(torch.arange(4), 1), 0, "target", targets)
        (ijepa + inv).backward()
        self.assertTrue(0 < share < 1)
        self.assertIsNotNone(model.context.blocks[3].mlp.fc1.weight.grad)
        self.assertIsNone(model.context.blocks[0].mlp.fc1.weight.grad)
        with torch.no_grad():
            model.context.blocks[3].mlp.fc1.weight.add_(1.0)
        before = model.target.blocks[3].mlp.fc1.weight.clone()
        frozen = model.target.blocks[0].mlp.fc1.weight.clone()
        model.update_target(0.5)
        torch.testing.assert_close(model.target.blocks[3].mlp.fc1.weight, before + 0.5)
        torch.testing.assert_close(model.target.blocks[0].mlp.fc1.weight, frozen)

    def test_self_teacher_gives_zero_loss_without_a_real_swap(self):
        model = ContinuedIJEPA(*tiny_world(), trainable_blocks=1).eval()
        images = torch.randn(2, 3, 28, 28)
        region = torch.zeros(2, 16, dtype=torch.bool)
        region[:, 0] = True
        loss, _ = model.r1_loss(images, region, torch.arange(2), 1, "self", model.target_tokens(images))
        self.assertLess(float(loss), 1e-6)

    def test_drop_mode_ignores_the_pixels_of_the_removed_region(self):
        model = ContinuedIJEPA(*tiny_world(), trainable_blocks=1).eval()
        torch.manual_seed(1)
        images = torch.randn(2, 3, 28, 28)
        region = torch.zeros(2, 16, dtype=torch.bool)
        region[:, 5] = True  # patch at row 1, column 1 of the 4x4 grid
        altered = images.clone()
        altered[:, :, 7:14, 7:14] = torch.randn(2, 3, 7, 7)
        teacher = model.target_tokens(images)
        loss, share = model.r1_loss(images, region, torch.arange(2), 0, "target", teacher, mode="drop")
        same, _ = model.r1_loss(altered, region, torch.arange(2), 0, "target", teacher, mode="drop")
        swapped, _ = model.r1_loss(altered, region, torch.tensor([1, 0]), 0, "target", teacher, mode="swap")
        self.assertAlmostEqual(share, 15 / 16)
        self.assertAlmostEqual(float(loss), float(same), places=6)
        self.assertNotAlmostEqual(float(loss), float(swapped), places=4)
        with self.assertRaises(ValueError):
            model.r1_loss(images, region, torch.arange(2), 0, "target", teacher, mode="blur")

    def test_representation_stats_detect_collapse(self):
        from cospro.methods.context_invariance import representation_stats

        torch.manual_seed(0)
        spread = representation_stats(torch.randn(8, 16, 32))
        collapsed = representation_stats(torch.ones(8, 16, 32) + 1e-4 * torch.randn(8, 16, 1))
        self.assertGreater(spread["token_rank"], 20)
        self.assertLess(collapsed["token_rank"], 1.5)
        self.assertLess(collapsed["token_std"], 1e-3)
        self.assertGreater(spread["image_std"], collapsed["image_std"])

    def test_saved_state_round_trips(self):
        model = ContinuedIJEPA(*tiny_world(), trainable_blocks=2)
        with torch.no_grad():
            model.context.blocks[3].attn.proj.weight.fill_(0.25)
            model.target.norm.bias.fill_(0.5)
            model.predictor.mask_token.fill_(0.125)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "continued.pt"
            torch.save({"model": "tiny", "state": model.trained_state()}, path)
            fresh = tiny_world()
            meta = apply_continued_state(fresh, path)
        self.assertEqual(meta, {"model": "tiny"})
        torch.testing.assert_close(fresh[1].blocks[3].attn.proj.weight, torch.full_like(fresh[1].blocks[3].attn.proj.weight, 0.25))
        torch.testing.assert_close(fresh[0].norm.bias, torch.full_like(fresh[0].norm.bias, 0.5))
        torch.testing.assert_close(fresh[2].mask_token, torch.full_like(fresh[2].mask_token, 0.125))

    def test_momentum_schedule(self):
        self.assertAlmostEqual(momentum_at(0, 100, 0.996, 1.0), 0.996)
        self.assertAlmostEqual(momentum_at(50, 100, 0.996, 1.0), 0.998)
        self.assertAlmostEqual(momentum_at(200, 100, 0.996, 1.0), 1.0)


class EndToEndTests(unittest.TestCase):
    """The CLI on a fake Waterbirds with a tiny model, then round 2 on its checkpoint."""

    def test_continued_pretraining_and_round2_on_its_checkpoint(self):
        count = 64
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
            metadata_array = torch.stack([a, y], dim=1)

            def __init__(self, folder):
                pass

            def get_subset(self, split, transform=None):
                if split in ("train", "cb_train"):
                    return Subset(range(count))
                if split == "ds_train":
                    return Subset(range(32))
                return Subset(range(count, 2 * count))

        originals = [(module, name, getattr(module, name)) for module in (continued_cli, round2_cli)
                     for name in ("dataset_class", "build_ijepa_world_model", "IJEPA_SPECS", "run_directory",
                                  "scratch_binary_directory", "dataset_transforms")
                     if hasattr(module, name)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            segmentations = root / "cub" / "segmentations" / "001.Bird"
            segmentations.mkdir(parents=True)
            for i in range(2 * count):
                mask = np.zeros((40, 40), np.uint8)
                r = 4 + i % 10
                mask[20 - r:20 + r, 20 - r:20 + r] = 255
                Image.fromarray(mask).save(segmentations / f"img_{i}.png")
            try:
                for module in (continued_cli, round2_cli):
                    module.dataset_class = lambda name: FakeWaterbirds
                    module.build_ijepa_world_model = lambda name, ckpt="": tiny_world()
                    module.IJEPA_SPECS = {"ijepa_vith14_in1k": SPEC}
                    module.run_directory = lambda seed, study, arm, attempt: root / "out" / study / arm
                continued_cli.scratch_binary_directory = lambda kind, identity: root / "scratch" / identity["arm"]
                round2_cli.dataset_transforms = lambda *x: (None, None, None)
                common = ["--cub_root", str(root / "cub"), "--device", "cpu", "--num_workers", "0"]
                path = continued_cli.main(common + ["--epochs", "2", "--batch_size", "8", "--eval_every", "1",
                                                    "--trainable_blocks", "2", "--eval_batch_size", "32",
                                                    "--inv_weight", "1.0"])
                result = json.loads(path.read_text())
                self.assertEqual(result["arm"], "ijepa_vith14_in1k_r1_w1")
                self.assertEqual([entry["epoch"] for entry in result["evaluations"]], [0, 1, 2])
                self.assertIn("class_from_background_alone", result["final"])
                self.assertTrue(all(np.isfinite(epoch["train"]["inv_loss"]) for epoch in result["history"]))
                checkpoint = Path(result["checkpoint"])
                self.assertTrue(checkpoint.exists())

                round2 = round2_cli.main(common + ["--continued", str(checkpoint), "--batch_size", "16",
                                                   "--surprise_images", "8", "--surprise_draws", "1",
                                                   "--example_blocks", "2,4", "--examples_per_group", "1"])
                self.assertEqual(round2.parent.name, "ijepa_vith14_in1k_r1_w1_waterbirds")
                report = json.loads(round2.read_text())
                self.assertEqual(report["continued"]["arm"], "ijepa_vith14_in1k_r1_w1")

                control = continued_cli.main(common + ["--epochs", "1", "--batch_size", "8", "--trainable_blocks", "1",
                                                       "--inv_weight", "0", "--inv_teacher", "self",
                                                       "--no-eval_start", "--no-save_checkpoint"])
                control = json.loads(control.read_text())
                self.assertEqual(control["arm"], "ijepa_vith14_in1k_r1_w0_self")
                self.assertIsNone(control["start"])
                self.assertIsNone(control["checkpoint"])
                self.assertGreater(control["history"][0]["train"]["inv_loss"], 0)  # measured, not trained

                dropped = continued_cli.main(common + ["--epochs", "1", "--batch_size", "8", "--trainable_blocks", "1",
                                                       "--inv_mode", "drop", "--no-eval_start",
                                                       "--no-save_checkpoint", "--stats_images", "16"])
                dropped = json.loads(dropped.read_text())
                self.assertEqual(dropped["arm"], "ijepa_vith14_in1k_r1_w1_drop")
                self.assertEqual(dropped["config"]["inv_margin"], 0)
                self.assertGreater(dropped["final"]["token_rank"], 1)
                self.assertTrue(np.isfinite(dropped["history"][0]["train"]["inv_loss"]))

                six = continued_cli.main(common + ["--epochs", "1", "--batch_size", "8", "--trainable_blocks", "1",
                                                   "--inv_weight", "0", "--inv_mode", "drop", "--num_targets", "6",
                                                   "--no-eval_start", "--stats_images", "16"])
                six = json.loads(six.read_text())
                self.assertEqual(six["arm"], "ijepa_vith14_in1k_r1_w0_drop_t6")
                self.assertEqual(six["config"]["num_targets"], 6)
                self.assertEqual(torch.load(six["checkpoint"], weights_only=False)["num_targets"], 6)
                self.assertTrue(0 < six["history"][0]["train"]["context_share"] < 1)
            finally:
                for module, name, value in originals:
                    setattr(module, name, value)


if __name__ == "__main__":
    unittest.main()
