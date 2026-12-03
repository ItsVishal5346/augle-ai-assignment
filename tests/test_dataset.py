from copy import deepcopy

import pytest
import torch
from torch.utils.data import DataLoader

from collect_and_annotate import too_similar
from dataset import ArmDataset, collate, split_originals
from validation import checked_report, validate


def test_coco_validation(sample):
    data, _, raw = sample
    assert checked_report(data, raw, None)["indexed_annotations"] == 2
    bad = deepcopy(data)
    bad["annotations"].append(
        dict(id=1, image_id=-1, category_id=2, bbox=[-1, 5, 0, 3], area=20, iscrowd=0)
    )
    errors = {e["reason"] for e in validate(bad)}
    assert {
        "duplicate ID in annotations",
        "area mismatch",
        "degenerate bbox",
        "missing category reference",
        "missing image reference",
    } <= errors
    bad["annotations"][0]["bbox"] = [-1, 0, 20, 16]
    assert any(e["reason"] == "out-of-bounds bbox" for e in validate(bad))
    bad["images"][0]["height"] += 1
    with pytest.raises(ValueError):
        checked_report(bad, raw, None)


def test_batch_and_epoch(sample):
    _, path, raw = sample
    ds = ArmDataset(path, raw, [1, 2], 64)
    batch, targets = next(iter(DataLoader(ds, 2, collate_fn=collate)))
    assert batch.shape == (2, 3, 64, 64)
    assert batch[0, 0, 20, 15] == 1 and batch[0, 2, 20, 15] == 0
    assert targets[0]["area"].tolist() == [320, 64]
    assert targets[1]["boxes"].shape == (0, 4)
    train = ArmDataset(path, raw, [1], 64, train=True)
    first = train[0][0]
    assert torch.equal(first, train[0][0])
    train.epoch = 2
    assert not torch.equal(first, train[0][0])


def test_original_groups_never_leak(sample):
    data, _, _ = sample
    rows = data["images"]
    rows[0]["dhash"], rows[1]["dhash"] = "0000", "0001"
    rows[1]["sha256"], rows[2]["sha256"] = "same", "same"
    folds = split_originals(rows, 10)
    assert split_originals(list(reversed(rows)), 10) == folds
    assert sorted(sum(folds.values(), [])) == list(range(1, 7))
    assert any({1, 2, 3} <= set(fold) for fold in folds.values())
    assert too_similar("ffff", ["fffe"], 1)
    assert not too_similar("ffff", ["0000"], 1)
