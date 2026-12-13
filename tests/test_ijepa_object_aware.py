"""Object-aware terms of continued I-JEPA pretraining: R1 reversed, spread, R2 weights and R3 composites."""

from __future__ import annotations

import copy
import unittest

import torch

from cospro.cli.ijepa_continued_pretraining import arm_name, parse_args, train_step_losses
from cospro.evaluation.jepa_diagnostics import pca_whiten
from cospro.methods.context_invariance import ContinuedIJEPA, sample_masks
from cospro.methods.object_aware import (
    derangement, foreground_mask, object_scores, object_weights, recombine, spread_loss, spread_reference,
)
from cospro.models.ijepa import IJEPAEncoder, IJEPAPredictor, IJEPASpec


def tiny_world_model() -> ContinuedIJEPA:
    torch.manual_seed(0)
    context = IJEPAEncoder(IJEPASpec("tiny", image_size=28, patch_size=7, embed_dim=16, depth=3, num_heads=2))
    predictor = IJEPAPredictor(num_patches=16, embed_dim=16, predictor_dim=8, depth=2, num_heads=2)
    with torch.no_grad():
        context.pos_embed.normal_()
        predictor.predictor_pos_embed.normal_()
        predictor.mask_token.normal_()
    return ContinuedIJEPA(copy.deepcopy(context), context, predictor, trainable_blocks=1,
                          gradient_checkpointing=False)


def arguments(*extra: str):
    return parse_args(["--device", "cpu", "--batch_size", "4", *extra])


class ObjectAwareTermTests(unittest.TestCase):
    def test_weights_have_mean_one_and_favour_high_scores(self):
        scores = torch.randn(3, 16)
        weights = object_weights(scores, 1.0)
        torch.testing.assert_close(weights.mean(dim=1), torch.ones(3))
        self.assertTrue(bool((weights.argmax(dim=1) == scores.argmax(dim=1)).all()))
        torch.testing.assert_close(object_weights(scores, 0.0), torch.ones(3, 16))

    def test_derangement_has_no_fixed_point(self):
        generator = torch.Generator().manual_seed(0)
        for count in (2, 3, 8, 32):
            partner = derangement(count, generator)
            self.assertEqual(sorted(partner.tolist()), list(range(count)))
            self.assertFalse(bool((partner == torch.arange(count)).any()))

    def test_recombine_keeps_both_objects_and_swaps_shared_background(self):
        images = torch.stack([torch.full((3, 28, 28), float(index)) for index in range(2)])
        foreground = torch.zeros(2, 16, dtype=torch.bool)
        foreground[0, 5], foreground[1, 6] = True, True
        partner = torch.tensor([1, 0])
        composite, replaced = recombine(images, foreground, torch.tensor([True, False]), partner, patch_size=7)
        self.assertFalse(bool(replaced[1].any()), "an unused image stays as it is")
        self.assertFalse(bool(replaced[0, 5]) or bool(replaced[0, 6]), "neither object is overwritten")
        self.assertEqual(int(replaced[0].sum()), 14)
        patches = composite[0, 0].unfold(0, 7, 7).unfold(1, 7, 7).reshape(16, -1)[:, 0]
        torch.testing.assert_close(patches, torch.where(replaced[0], 1.0, 0.0))
        torch.testing.assert_close(composite[1], images[1])
        _, replaced = recombine(images, foreground, torch.tensor([True, True]), partner, patch_size=7, replace="all")
        self.assertEqual(int(replaced[0].sum()), 15, "full strength also replaces the partner's object region")
        self.assertFalse(bool(replaced[0, 5]))

    def test_foreground_grows_by_the_margin(self):
        scores = torch.zeros(1, 16)
        scores[0, 5] = 5.0
        self.assertEqual(int(foreground_mask(scores, 1 / 16, grid=4, margin=0).sum()), 1)
        self.assertEqual(int(foreground_mask(scores, 1 / 16, grid=4, margin=1).sum()), 9)
        self.assertEqual(object_scores(torch.randn(2, 16, 8), 4, "centre").shape, (2, 16))

    def test_spread_is_zero_at_the_reference_and_positive_after_collapse(self):
        torch.manual_seed(0)
        tokens = torch.randn(4, 64, 16)
        reference = spread_reference([tokens], max_tokens=10_000)
        loss, _ = spread_loss(tokens, reference, max_tokens=10_000)
        self.assertLess(float(loss), 1e-5)
        collapsed = tokens[..., :1] * torch.randn(16) + 0.05 * tokens
        loss, parts = spread_loss(collapsed, reference, max_tokens=10_000)
        self.assertGreater(parts["spread_covariance"], 1.0)
        self.assertGreater(float(loss), 1.0)

    def test_whitening_gives_uncorrelated_training_features(self):
        torch.manual_seed(0)
        train = torch.randn(500, 6) @ torch.randn(6, 6)
        whitened, other = pca_whiten(train, train[:10], shrinkage=0.0)
        covariance = torch.cov(whitened.T.double())
        torch.testing.assert_close(covariance, torch.eye(6, dtype=torch.float64), atol=1e-3, rtol=0)
        torch.testing.assert_close(other, whitened[:10])


class WorldModelTests(unittest.TestCase):
    def test_uniform_weights_leave_the_ijepa_loss_unchanged(self):
        model = tiny_world_model()
        images = torch.randn(2, 3, 28, 28)
        masks = sample_masks(2, model.grid, torch.Generator().manual_seed(0), (0.2, 0.5))
        targets = model.target_tokens(images)
        with torch.no_grad():
            plain = model.ijepa_loss(images, masks, targets)
            weighted = model.ijepa_loss(images, masks, targets, torch.ones(2, 16))
        torch.testing.assert_close(plain, weighted)

    def test_reverse_invariance_trains_only_the_context_tail(self):
        model = tiny_world_model()
        region = torch.zeros(2, 16, dtype=torch.bool)
        region[:, :4] = True
        loss, share, student = model.reverse_invariance_loss(torch.randn(2, 3, 28, 28), region, 0, "target")
        self.assertAlmostEqual(share, 0.75)
        self.assertEqual(student.shape, (2, 16, 16))
        loss.backward()
        self.assertIsNotNone(model.context.blocks[-1].mlp.fc1.weight.grad)
        self.assertIsNone(model.context.blocks[0].mlp.fc1.weight.grad)
        self.assertTrue(all(parameter.grad is None for parameter in model.target.parameters()))

    def test_every_arm_takes_a_training_step(self):
        arms = {
            "control": ("--inv_weight", "0", "--inv_mode", "drop"),
            "r1rev": ("--inv_weight", "1", "--inv_direction", "reverse", "--spread_weight", "1"),
            "r2": ("--inv_weight", "0", "--r2_score", "border_contrast"),
            "r3": ("--inv_weight", "0", "--r3_prob", "1", "--r3_fraction", "0.2"),
            "all": ("--inv_weight", "1", "--inv_direction", "reverse", "--spread_weight", "1",
                    "--r2_score", "border_contrast", "--r3_prob", "0.5"),
        }
        images = torch.randn(4, 3, 28, 28)
        for name, flags in arms.items():
            with self.subTest(arm=name):
                model = tiny_world_model()
                args = arguments(*flags)
                reference = spread_reference([model.context_tokens(images).detach()])
                loss, logs = train_step_losses(model, images, torch.Generator().manual_seed(0), reference, args)
                self.assertTrue(bool(torch.isfinite(loss)))
                loss.backward()
                self.assertIn("ijepa_loss", logs)
                if name in ("r1rev", "all"):
                    self.assertIn("spread_loss", logs)
                if name == "r3":
                    self.assertGreater(logs["r3_replaced"], 0)


class ArmNameTests(unittest.TestCase):
    def test_forward_r1_keeps_its_names(self):
        self.assertEqual(arm_name(arguments("--inv_weight", "0", "--inv_mode", "drop")),
                         "ijepa_vith14_in1k_r1_w0_drop")
        self.assertEqual(arm_name(arguments("--inv_weight", "1")), "ijepa_vith14_in1k_r1_w1")

    def test_object_aware_arms_name_their_terms(self):
        self.assertEqual(arm_name(arguments("--inv_direction", "reverse", "--inv_weight", "0.3",
                                            "--spread_weight", "1")),
                         "ijepa_vith14_in1k_r1rev0.3_spread1")
        self.assertEqual(arm_name(arguments("--inv_weight", "0", "--r2_score", "centre")),
                         "ijepa_vith14_in1k_r2ctr1")
        self.assertEqual(arm_name(arguments("--inv_weight", "0", "--r3_prob", "0.5")),
                         "ijepa_vith14_in1k_r3bc0.5")
        self.assertEqual(arm_name(arguments("--inv_weight", "0", "--r3_prob", "1", "--r3_replace", "all")),
                         "ijepa_vith14_in1k_r3bc1all")


if __name__ == "__main__":
    unittest.main()
