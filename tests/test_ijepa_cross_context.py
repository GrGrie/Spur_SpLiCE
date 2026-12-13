"""Cross-context I-JEPA: edit geometry, matched arms, the gated blend and label-free training."""

from __future__ import annotations

import unittest

import torch
from torch.utils.data import DataLoader

from cospro.cli.ijepa_cross_context import ImagesOnly, arm_name, parse_args, train_step
from cospro.methods.cross_context import (
    EditPlan, apply_edit, cross_context_loss, gate_report, jepa_masks, plan_edits,
)
from test_ijepa_object_aware import tiny_world_model  # tests/ is on the path, as for pytest


def arguments(arm: str, *extra: str):
    return parse_args(["--arm", arm, "--device", "cpu", "--batch_size", "4", *extra])


def generators(seed: int = 0) -> tuple[torch.Generator, torch.Generator]:
    return torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 1)


class GeometryTests(unittest.TestCase):
    def test_edits_never_touch_the_protected_block_or_ring(self):
        mask_generator, edit_generator = generators()
        for _ in range(20):
            masks = jepa_masks(16, 16, mask_generator)
            plan = plan_edits(masks, 16, edit_generator)
            self.assertFalse(bool((plan.edited & plan.protected).any()))
            block = masks["targets"][plan.selected, torch.arange(16)]
            self.assertTrue(bool((plan.protected & block).sum(dim=1).eq(block.sum(dim=1)).all()))
            self.assertFalse(bool((plan.donors == torch.arange(16)).any()), "a donor is never the image itself")

    def test_protected_pixels_keep_their_values(self):
        images = torch.randn(4, 3, 28, 28)
        mask_generator, edit_generator = generators()
        plan = plan_edits(jepa_masks(4, 4, mask_generator), 4, edit_generator)
        edited = apply_edit(images, plan, patch_size=7)
        patches = lambda x: x.unfold(2, 7, 7).unfold(3, 7, 7).permute(0, 2, 3, 1, 4, 5).reshape(4, 16, -1)  # noqa: E731
        before, after = patches(images), patches(edited)
        torch.testing.assert_close(after[plan.protected], before[plan.protected])
        torch.testing.assert_close(after[~plan.edited], before[~plan.edited])
        torch.testing.assert_close(after[plan.edited], patches(images[plan.donors])[plan.edited])

    def test_gate_is_mostly_open_on_the_vit_h_grid(self):
        report = gate_report(grid=16, batches=10, batch=16)
        self.assertGreater(report["eligible_images"], 0.8)
        self.assertGreaterEqual(report["edit_share"], 0.1)


class LossTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_world_model()
        self.images = torch.randn(4, 3, 28, 28)
        mask_generator, edit_generator = generators()
        self.masks = jepa_masks(4, self.model.grid, mask_generator)
        self.plan = plan_edits(self.masks, self.model.grid, edit_generator, min_ring=1)
        self.edited = apply_edit(self.images, self.plan, self.model.patch_size)
        self.target = self.model.target_tokens(self.edited)
        self.original = self.model.target_tokens(self.images)

    def loss(self, original, alpha):
        torch.manual_seed(0)
        with torch.no_grad():
            return cross_context_loss(self.model, self.edited, self.masks, self.target, original, self.plan, alpha)

    def test_alpha_zero_is_the_edit_arm(self):
        torch.testing.assert_close(self.loss(self.original, 0.0)[0], self.loss(None, 0.0)[0])

    def test_blend_matches_the_formula(self):
        from cospro.evaluation.jepa_diagnostics import smooth_l1

        alpha = 0.5
        with torch.no_grad():
            tokens = self.model.context_tokens(self.edited, self.masks["context"])
            total, count = 0.0, 0.0
            for index, targets in enumerate(self.masks["targets"]):
                predicted = self.model.predictor(tokens, self.masks["context"], targets)
                same, cross = smooth_l1(predicted, self.target), smooth_l1(predicted, self.original)
                rows = (self.plan.selected == index) & self.plan.eligible
                per_patch = torch.where(rows[:, None], (1 - alpha) * same + alpha * cross, same)
                total += float((per_patch * targets).sum())
                count += float(targets.sum())
        self.assertAlmostEqual(float(self.loss(self.original, alpha)[0]), total / count, places=5)

    def test_blend_reaches_only_eligible_selected_targets(self):
        self.assertTrue(bool(self.plan.eligible.any()))
        base = self.loss(self.original, 0.5)[0]
        eligible_positions = torch.zeros(4, 16, dtype=torch.bool)
        for row in range(4):
            if self.plan.eligible[row]:
                eligible_positions[row] = self.masks["targets"][self.plan.selected[row], row]
        elsewhere = self.original.clone()
        elsewhere[~eligible_positions] += 10.0
        torch.testing.assert_close(self.loss(elsewhere, 0.5)[0], base)
        inside = self.original.clone()
        inside[eligible_positions] += torch.randn_like(inside[eligible_positions])
        self.assertNotAlmostEqual(float(self.loss(inside, 0.5)[0]), float(base), places=4)

    def test_ema_teacher_gets_no_gradient(self):
        loss, _ = cross_context_loss(self.model, self.edited, self.masks, self.target, self.original, self.plan, 0.5)
        loss.backward()
        self.assertTrue(all(parameter.grad is None for parameter in self.model.target.parameters()))
        self.assertIsNotNone(self.model.context.blocks[-1].attn.qkv.weight.grad)

    def test_no_op_edit_gives_the_finite_ordinary_loss(self):
        empty = EditPlan(self.plan.selected, self.plan.protected, torch.zeros(4, 16, dtype=torch.bool),
                         self.plan.donors, self.plan.ring_visible, torch.zeros(4, dtype=torch.bool),
                         torch.zeros(4, dtype=torch.bool), ["small_edit"] * 4)
        unchanged = apply_edit(self.images, empty, self.model.patch_size)
        torch.testing.assert_close(unchanged, self.images)
        targets = self.model.target_tokens(unchanged)
        with torch.no_grad():
            torch.manual_seed(0)
            loss, logs = cross_context_loss(self.model, unchanged, self.masks, targets, self.original, empty, 0.5)
            torch.manual_seed(0)
            plain = self.model.ijepa_loss(self.images, self.masks, self.original)
        self.assertTrue(bool(torch.isfinite(loss)))
        torch.testing.assert_close(loss, plain)
        self.assertEqual(logs["cross_patches"], 0.0)


class ArmTests(unittest.TestCase):
    def step(self, arm: str, *extra: str):
        model = tiny_world_model()
        mask_generator, edit_generator = generators()
        receipts: list = []
        loss, logs = train_step(model, torch.randn(4, 3, 28, 28, generator=torch.Generator().manual_seed(3)),
                                torch.tensor([10, 11, 12, 13]), mask_generator, edit_generator,
                                arguments(arm, *extra), receipts)
        return loss, logs, receipts[0], mask_generator.get_state(), edit_generator.get_state()

    def test_arms_share_masks_and_edit_and_cross_share_edits(self):
        plain, edit, cross = self.step("plain"), self.step("edit"), self.step("cross")
        self.assertEqual(plain[2]["masks"], edit[2]["masks"])
        self.assertEqual(edit[2]["masks"], cross[2]["masks"])
        for key in ("edits", "donors", "fallbacks"):
            self.assertEqual(edit[2][key], cross[2][key])
        torch.testing.assert_close(plain[3], cross[3])
        torch.testing.assert_close(edit[4], cross[4])
        self.assertTrue(all(donor in (10, 11, 12, 13) for donor in edit[2]["donors"]))

    def test_cross_at_alpha_zero_equals_edit(self):
        torch.manual_seed(0)
        edit = self.step("edit")[0]
        torch.manual_seed(0)
        cross = self.step("cross", "--cross_alpha", "0")[0]
        torch.testing.assert_close(edit, cross)

    def test_arm_names(self):
        self.assertEqual(arm_name(arguments("plain")), "ijepa_vith14_in1k_waterbirds_plain")
        self.assertEqual(arm_name(arguments("cross")), "ijepa_vith14_in1k_waterbirds_cross_a0.5")

    def test_image_only_batches_train_without_metadata(self):
        class NoLabels:
            def get_input(self, index):
                return torch.full((3, 28, 28), float(index))

            def __getitem__(self, index):
                raise AssertionError("labels and metadata must not be read")

        class Subset:
            dataset, indices = NoLabels(), [5, 6, 7, 8]

        loader = DataLoader(ImagesOnly(Subset(), lambda image: image), batch_size=4)
        images, positions = next(iter(loader))
        self.assertEqual(positions.tolist(), [0, 1, 2, 3])
        model = tiny_world_model()
        mask_generator, edit_generator = generators()
        loss, logs = train_step(model, images, positions, mask_generator, edit_generator, arguments("cross"))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertIn("eligible_images", logs)


if __name__ == "__main__":
    unittest.main()
