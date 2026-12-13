"""Corrected probe protocol: randomized quota draws, species coverage, unstandardized probes and pairing."""

from __future__ import annotations

import csv
import unittest
from argparse import Namespace
from pathlib import Path

import torch

from cospro.cli.ijepa_continued_pretraining import parse_args, protocol_headline, train_step_losses
from cospro.cli.ijepa_reprobe import encode, readout_features
from cospro.data.base import class_balanced_indices
from cospro.evaluation.logistic_probe import fit_logistic_probe
from cospro.evaluation.probe_protocol import (
    first_rows, fit_and_score, group_ids, probe_protocols, random_rows, scaled_quotas, species_coverage, summarize,
)
from cospro.methods.object_aware import spread_reference

METADATA = Path(__file__).resolve().parents[1] / "datasets" / "waterbirds" / "metadata.csv"


def sorted_toy(counts=(40, 6, 4, 20)) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Rows sorted by species, as the Waterbirds metadata: class, background and species per row."""

    labels, background, species = [], [], []
    for group, count in enumerate(counts):
        for row in range(count):
            labels.append(group // 2)
            background.append(group % 2)
            species.append(f"c{group // 2}_s{row % 10:02d}")
    order = sorted(range(len(species)), key=lambda i: species[i])
    return (torch.tensor([labels[i] for i in order]), torch.tensor([background[i] for i in order]),
            [species[i] for i in order])


class ProtocolTests(unittest.TestCase):
    def test_first_rows_reproduce_the_legacy_class_balanced_subset(self):
        labels, background, _ = sorted_toy()
        legacy = class_balanced_indices(labels, background, torch.ones_like(labels, dtype=torch.bool))
        groups = group_ids(labels, background)
        quotas = torch.bincount(groups[legacy], minlength=4).tolist()
        torch.testing.assert_close(first_rows(groups, quotas), legacy)

    def test_random_rows_keep_quotas_and_cover_more_species(self):
        labels, background, species = sorted_toy()
        groups = group_ids(labels, background)
        quotas = [8, 2, 2, 8]
        first = first_rows(groups, quotas)
        draw = random_rows(groups, quotas, torch.Generator().manual_seed(0))
        self.assertEqual(torch.bincount(groups[draw], minlength=4).tolist(), quotas)
        self.assertGreater(len(species_coverage(species, labels, draw)[0]),
                           len(species_coverage(species, labels, first)[0]))

    def test_protocols_share_draws_and_scale_the_biased_quotas(self):
        self.assertEqual(scaled_quotas([1057, 56, 56, 1057], 224), [106, 6, 6, 106])
        labels, background, _ = sorted_toy()
        groups = group_ids(labels, background)
        legacy = {"cb": first_rows(groups, [8, 2, 2, 8]), "ds": first_rows(groups, [4, 4, 4, 4])}
        one, two = probe_protocols(groups, legacy, draws=3), probe_protocols(groups, legacy, draws=3)
        self.assertEqual(set(one), {"full_train", "legacy_cb", "random_cb", "legacy_ds", "random_ds",
                                    "random_small_biased"})
        for name in one:
            for a, b in zip(one[name], two[name]):
                torch.testing.assert_close(a, b)
        self.assertEqual([len(rows) for rows in one["random_small_biased"]], [16, 16, 16])

    def test_species_breakdown_and_summary(self):
        torch.manual_seed(0)
        labels, background, species = sorted_toy()
        features = torch.randn(len(labels), 5) + 2 * labels[:, None].float()
        groups = group_ids(labels, background)
        rows = first_rows(groups, [8, 2, 2, 8])
        result = fit_and_score(features, labels, rows, features, labels, groups, 1e-3,
                               train_species=species, eval_species=species)
        for group in map(str, range(4)):
            entry = result["species"][group]
            self.assertEqual(entry["seen"]["n"] + entry["unseen"]["n"], int((groups == int(group)).sum()))
        summary = summarize([result, result])
        self.assertEqual(summary["worst_group_accuracy"]["std"], 0.0)
        self.assertIn("species", summary)

    def test_unstandardized_probe_keeps_the_feature_scale(self):
        x = torch.randn(40, 3)
        y = (x[:, 0] > 0).long()
        parameters: dict = {}
        _, info = fit_logistic_probe(x, y, x, y, num_classes=2, parameters=parameters, standardize=False,
                                     verbose=False)
        self.assertEqual(info["normalization"], "none")
        torch.testing.assert_close(parameters["scale"], torch.ones(3, dtype=torch.float64))

    @unittest.skipUnless(METADATA.is_file(), "Waterbirds metadata not present")
    def test_legacy_biased_probe_misses_land_bird_species(self):
        with METADATA.open(encoding="utf-8") as handle:
            rows = [row for row in csv.DictReader(handle) if row["split"] == "0"]
        labels = torch.tensor([int(row["y"]) for row in rows])
        background = torch.tensor([int(row["place"]) for row in rows])
        species = [row["img_filename"].split("/")[0] for row in rows]
        groups = group_ids(labels, background)
        legacy = first_rows(groups, [1057, 56, 56, 1057])
        self.assertEqual([len(s) for s in species_coverage(species, labels, legacy)], [47, 46])
        draw = random_rows(groups, [1057, 56, 56, 1057], torch.Generator().manual_seed(0))
        self.assertGreaterEqual(len(species_coverage(species, labels, draw)[0]), 150)


class ReprobeTests(unittest.TestCase):
    def test_encode_gives_every_readout(self):
        from test_ijepa_object_aware import tiny_world_model  # tests/ is on the path, as for pytest

        encoder = tiny_world_model().target
        subset = [(torch.randn(3, 28, 28), torch.tensor(index % 2), torch.tensor([index % 2, index % 2]))
                  for index in range(6)]
        args = Namespace(batch_size=4, num_workers=0, device="cpu")
        features = encode(encoder, subset, args, pools=2)
        for key in ("mean", "bc10", "bc20", "centre10", "centre20", "soft_bc", "random10/0", "random10/1"):
            self.assertEqual(features[key].shape, (6, 16), key)
        self.assertEqual(len(readout_features(features, features, "random10", 2, 0.1)), 2)
        (white, _, standardize), = readout_features(features, features, "whitened", 2, 0.1)
        self.assertFalse(standardize)
        self.assertTrue(readout_features(features, features, "whitened_std", 2, 0.1)[0][2])


class PairingTests(unittest.TestCase):
    def test_recombination_leaves_the_mask_stream_of_the_control(self):
        from test_ijepa_object_aware import tiny_world_model  # tests/ is on the path, as for pytest

        images = torch.randn(4, 3, 28, 28)
        states = []
        receipts = []
        for flags in (("--inv_weight", "0", "--inv_mode", "drop"), ("--inv_weight", "0", "--r3_prob", "1")):
            model = tiny_world_model()
            args = parse_args(["--device", "cpu", "--batch_size", "4", *flags])
            masks, mix = torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)
            receipt: dict = {}
            reference = spread_reference([model.context_tokens(images).detach()])
            train_step_losses(model, images, masks, reference, args, mix, receipt)
            states.append(masks.get_state())
            receipts.append(receipt)
        torch.testing.assert_close(states[0], states[1])
        self.assertEqual(receipts[0]["mask_sha256"], receipts[1]["mask_sha256"])
        self.assertIn("donors", receipts[1])

    def test_protocol_headline_is_flat(self):
        entry = {"worst_group_accuracy": {"mean": 50.0, "std": 1.0}}
        protocols = {readout: {"full_train": entry, "random_cb": entry} for readout in ("mean", "bc10")}
        flat = protocol_headline(protocols)
        self.assertEqual(flat["wga_full_train"], 50.0)
        self.assertEqual(flat["border_contrast_wga_random_cb_std"], 1.0)


if __name__ == "__main__":
    unittest.main()
