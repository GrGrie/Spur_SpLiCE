"""The I-JEPA predictor matches the official formulation and the diagnostic measurements add up."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cospro.data.cub_masks import load_masks, patch_foreground
from cospro.evaluation.jepa_diagnostics import (
    attention_mixing, attention_rows, auroc, binned_error, block_masks, border_contrast, border_patches,
    centre_prior, layer_tokens, mask_iou, patch_auroc, pca_foreground, region_evidence, smooth_l1, surprise_map,
    top_fraction, weighted_pool,
)
from cospro.models.ijepa import IJEPAEncoder, IJEPAPredictor, IJEPASpec


def tiny_encoder() -> IJEPAEncoder:
    torch.manual_seed(0)
    encoder = IJEPAEncoder(IJEPASpec("tiny", image_size=28, patch_size=7, embed_dim=16, depth=3, num_heads=2))
    with torch.no_grad():
        encoder.pos_embed.normal_()
    return encoder.eval()


def tiny_predictor() -> IJEPAPredictor:
    torch.manual_seed(1)
    predictor = IJEPAPredictor(num_patches=16, embed_dim=16, predictor_dim=8, depth=2, num_heads=2)
    with torch.no_grad():
        predictor.predictor_pos_embed.normal_()
        predictor.mask_token.normal_()
    return predictor.eval()


class PredictorTests(unittest.TestCase):
    def test_masked_predictor_matches_the_official_gather(self):
        predictor = tiny_predictor()
        tokens = torch.randn(2, 16, 16)
        context = torch.zeros(2, 16, dtype=torch.bool)
        targets = torch.zeros(2, 16, dtype=torch.bool)
        context[0, :8], targets[0, 10:13] = True, True
        context[1, 4:], targets[1, :3] = True, True
        with torch.no_grad():
            masked = predictor(tokens, context, targets)
            for row in range(2):
                position = predictor.predictor_pos_embed[0]
                x = predictor.predictor_embed(tokens[row, context[row]]) + position[context[row]]
                queries = predictor.mask_token[0] + position[targets[row]]
                sequence = torch.cat([x, queries])[None]
                for block in predictor.predictor_blocks:
                    sequence = block(sequence)
                official = predictor.predictor_proj(predictor.predictor_norm(sequence[:, len(x):]))
                torch.testing.assert_close(masked[row, targets[row]], official[0], atol=1e-5, rtol=1e-5)

    def test_predictor_rebuilds_from_its_state(self):
        predictor = tiny_predictor()
        rebuilt = IJEPAPredictor.from_state(predictor.state_dict(), num_heads=2)
        self.assertEqual(len(rebuilt.predictor_blocks), 2)
        for (name, value), other in zip(predictor.state_dict().items(), rebuilt.state_dict().values()):
            torch.testing.assert_close(value, other, msg=name)


class MeasurementTests(unittest.TestCase):
    def test_layer_tokens_end_with_the_encoder_output(self):
        encoder = tiny_encoder()
        images = torch.randn(2, 3, 28, 28)
        with torch.no_grad():
            tokens = layer_tokens(encoder, images, [1, 3])
            torch.testing.assert_close(tokens[3], encoder.patch_tokens(images))
        self.assertEqual(set(tokens), {1, 3})

    def test_pools_split_the_mean_and_evidence_adds_up(self):
        tokens = torch.randn(3, 16, 5)
        share = torch.rand(3, 16)
        bird, rest = weighted_pool(tokens, share), weighted_pool(tokens, 1 - share)
        area = share.mean(dim=1, keepdim=True)
        torch.testing.assert_close(area * bird + (1 - area) * rest, tokens.mean(dim=1), atol=1e-5, rtol=1e-5)
        direction, centre, sign = torch.randn(5), torch.randn(5), torch.tensor([1.0, -1.0, 1.0])
        parts = region_evidence(direction, bird - centre, rest - centre, area[:, 0], sign)
        torch.testing.assert_close(parts[0] + parts[1], ((tokens.mean(dim=1) - centre) @ direction) * sign,
                                   atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(weighted_pool(tokens, torch.zeros(3, 16)), tokens.mean(dim=1))

    def test_attention_mass_and_area_shares(self):
        encoder = tiny_encoder()
        share = torch.zeros(2, 16)
        share[0, :4] = 1.0
        share[1, :] = 1.0  # no background: NaN
        with torch.no_grad():
            stats = attention_mixing(encoder, torch.randn(2, 3, 28, 28), share)
        self.assertEqual(tuple(stats.shape), (3, 2, 4))
        self.assertTrue(((stats[:, 0, :2] >= 0) & (stats[:, 0, :2] <= 1)).all())
        torch.testing.assert_close(stats[:, 0, 2], torch.full((3,), 0.75))
        self.assertTrue(torch.isnan(stats[:, 1, 0]).all())

    def test_block_masks_follow_the_official_sizes(self):
        generator = torch.Generator().manual_seed(0)
        for _ in range(20):
            targets, context = block_masks(16, generator)
            self.assertEqual(tuple(targets.shape), (4, 256))
            for target in targets:
                self.assertTrue(256 * 0.1 <= int(target.sum()) <= 256 * 0.25)
            self.assertFalse((context & targets.any(dim=0)).any())
            self.assertGreater(int(context.sum()), 0)

    def test_smooth_l1_is_zero_for_the_normed_target(self):
        target = torch.randn(2, 4, 8)
        normed = torch.nn.functional.layer_norm(target, (8,))
        torch.testing.assert_close(smooth_l1(normed, target), torch.zeros(2, 4))

    def test_auroc_and_bins(self):
        self.assertEqual(auroc(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([0, 0, 1, 1])), 1.0)
        self.assertEqual(auroc(torch.tensor([1.0, 1.0]), torch.tensor([0, 1])), 0.5)
        bins = binned_error(torch.tensor([1, 1, 0, 0]), torch.tensor([0.1, 0.2, 0.3, 0.4]), bins=2)
        self.assertEqual([entry["error"] for entry in bins], [100.0, 0.0])


class RoundTwoTests(unittest.TestCase):
    def foreground_tokens(self):
        torch.manual_seed(0)
        grid = 6
        truth = torch.zeros(3, grid, grid, dtype=torch.bool)
        truth[:, 2:4, 2:5] = True
        truth = truth.flatten(1)
        tokens = 0.1 * torch.randn(3, grid * grid, 8)
        tokens[truth] += torch.tensor([3.0] + [0.0] * 7)
        tokens[~truth] += torch.tensor([0.0, 1.0] + [0.0] * 6)
        return grid, tokens, truth

    def test_label_free_scores_find_a_distinct_object(self):
        grid, tokens, truth = self.foreground_tokens()
        for score in (border_contrast(tokens, grid), pca_foreground(tokens, grid)):
            self.assertTrue((patch_auroc(score, truth, ~truth) > 0.99).all())
            torch.testing.assert_close(score.mean(dim=1), torch.zeros(3), atol=1e-5, rtol=0)
            self.assertTrue((mask_iou(top_fraction(score, truth.float().mean().item()), truth) > 0.99).all())
        self.assertEqual(int(border_patches(grid).sum()), 20)
        centre = centre_prior(grid, 2)
        self.assertEqual(tuple(centre.shape), (2, 36))
        self.assertTrue((centre[:, border_patches(grid)].max() < centre[:, ~border_patches(grid)].max()).item())

    def test_patch_auroc_matches_the_image_auroc(self):
        torch.manual_seed(1)
        scores = torch.randn(4, 16)
        positive = torch.rand(4, 16) > 0.6
        negative = ~positive
        negative[0] = False  # no negative patch: NaN
        per_image = patch_auroc(scores, positive, negative, chunk=3)
        self.assertTrue(torch.isnan(per_image[0]))
        for row in range(1, 4):
            keep = positive[row] | negative[row]
            self.assertAlmostEqual(float(per_image[row]), auroc(scores[row][keep], positive[row][keep]), places=5)

    def test_top_fraction_and_iou(self):
        scores = torch.arange(10.0)[None]
        top = top_fraction(scores, 0.3)
        self.assertEqual(top.nonzero()[:, 1].tolist(), [7, 8, 9])
        truth = torch.zeros(1, 10, dtype=torch.bool)
        truth[0, 8:] = True
        self.assertAlmostEqual(float(mask_iou(top, truth)), 2 / 3, places=6)
        self.assertTrue(torch.isnan(mask_iou(top, torch.zeros_like(truth))).all())

    def test_attention_rows_are_distributions(self):
        encoder = tiny_encoder()
        queries = torch.tensor([[0, 5], [15, 3]])
        with torch.no_grad():
            rows = attention_rows(encoder, torch.randn(2, 3, 28, 28), queries, [1, 3])
        self.assertEqual(tuple(rows.shape), (2, 2, 2, 16))
        torch.testing.assert_close(rows.sum(dim=-1), torch.ones(2, 2, 2), atol=1e-5, rtol=0)

    def test_surprise_map_covers_targets(self):
        encoder, predictor = tiny_encoder(), tiny_predictor()
        images = torch.randn(2, 3, 28, 28)
        with torch.no_grad():
            tokens = encoder.patch_tokens(images)
            maps = surprise_map(encoder, predictor, images, tokens, torch.Generator().manual_seed(0), draws=3)
        self.assertEqual(tuple(maps.shape), (2, 16))
        finite = torch.isfinite(maps)
        self.assertTrue(finite.any())
        self.assertTrue((maps[finite] >= 0).all())

    def test_binned_error_takes_shared_edges(self):
        bins = binned_error(torch.tensor([1, 0, 1]), torch.tensor([0.1, 0.5, 0.9]),
                            edges=torch.tensor([0.0, 0.2, 0.6, 1.0], dtype=torch.float64))
        self.assertEqual([entry["images"] for entry in bins], [1, 1, 1])
        self.assertEqual([entry["error"] for entry in bins], [100.0, 0.0, 100.0])


class MaskTests(unittest.TestCase):
    def test_patch_foreground_and_loading(self):
        mask = np.zeros((40, 40), dtype=bool)
        mask[:20, :20] = True
        share = patch_foreground(mask, 28, 4)
        self.assertAlmostEqual(float(share.mean()), 0.25, places=2)
        self.assertEqual(float(share[0]), 1.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "001.Bird" / "bird_1.png"
            path.parent.mkdir()
            Image.fromarray((mask * 255).astype(np.uint8)).save(path)
            shares, missing = load_masks(Path(folder), ["001.Bird/bird_1.jpg", "001.Bird/none.jpg"], 28, 4)
        self.assertEqual(missing, 1)
        torch.testing.assert_close(shares[0], share)
        self.assertEqual(float(shares[1].sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
