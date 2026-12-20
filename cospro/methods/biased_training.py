"""The self-supervised I-JEPA training set is the biased ``train`` split as it is.

The supervisor's protocol: I-JEPA pretrains on the biased dataset (the spurious attribute follows the class on
most images), never on a group-balanced subset. Group balance belongs only to the linear head of the probe
protocol. ``training_set_record`` describes the rows a run trains on and raises unless they are exactly the
full ``train`` split; ``require_biased`` raises unless the share of aligned images (spurious attribute value =
class index, as Spur-CIFAR10 colours and Waterbirds backgrounds are coded) reaches the dataset's bias.
"""

from __future__ import annotations

import numpy as np
import torch

SSL_TRAIN_SPLIT = "train"


class UnbiasedTrainingSet(ValueError):
    pass


def training_set_record(dataset, ids: np.ndarray, spurious: np.ndarray | None = None) -> dict:
    """Size, aligned share and (attribute, class) counts of the training rows ``ids``.

    ``spurious`` overrides the dataset's spurious attribute per row (the drawn overlay of a CIFAR control
    arm); by default it is the metadata column ``spurious_metadata_index``.
    """

    ids = np.asarray(ids, dtype=np.int64)
    expected = np.sort(np.asarray(dataset.get_subset(SSL_TRAIN_SPLIT).indices, dtype=np.int64))
    if len(ids) != len(expected) or not np.array_equal(np.sort(ids), expected):
        raise UnbiasedTrainingSet(f"SSL training rows are not the full {SSL_TRAIN_SPLIT!r} split "
                                  f"({len(ids)} rows, split has {len(expected)}).")
    index = torch.as_tensor(ids)
    labels = dataset.metadata_array[index, dataset.target_metadata_index].numpy().astype(np.int64)
    if spurious is None:
        spurious = dataset.metadata_array[index, dataset.spurious_metadata_index].numpy()
    spurious = np.asarray(spurious, dtype=np.int64)
    num_labels, num_values = int(labels.max()) + 1, int(spurious.max()) + 1
    counts = np.zeros((num_values, num_labels), dtype=np.int64)
    np.add.at(counts, (spurious, labels), 1)
    present = counts[counts > 0]
    return {"split": SSL_TRAIN_SPLIT, "images": int(len(ids)),
            "aligned_share": round(float((spurious == labels).mean()), 4),
            "group_counts_attribute_by_class": counts.tolist(),
            "smallest_group": int(present.min()), "largest_group": int(present.max()),
            "group_balanced": False}


def require_biased(record: dict, minimum_aligned_share: float) -> dict:
    """``record`` marked biased, or ``UnbiasedTrainingSet`` when its aligned share is below the minimum."""

    if record["aligned_share"] < minimum_aligned_share:
        raise UnbiasedTrainingSet(f"aligned share {record['aligned_share']} of the SSL training set is below "
                                  f"{minimum_aligned_share}: I-JEPA must pretrain on the biased train split.")
    return record | {"biased": True, "minimum_aligned_share": minimum_aligned_share}
