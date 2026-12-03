"""Reproduce a second CPU epoch across a process-equivalent reload."""

import numpy as np
import pytest
import torch
from PIL import Image

from common import config, write
from train import train


def test_resume_matches_uninterrupted_and_fingerprints_legacy_coco(sample):
    data, path, raw = sample
    data["annotations"] = []
    rng = np.random.default_rng(7)
    for row in data["images"]:
        # Legacy COCO has no provenance hashes. Distinct originals must be hashed at load.
        Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(
            raw / row["file_name"]
        )
        data["annotations"].append(
            dict(
                id=row["id"],
                image_id=row["id"],
                category_id=1,
                bbox=[8, 4, 24, 30],
                area=720,
                iscrowd=0,
            )
        )
    write(path, data)
    cfg = config()
    cfg["training"].update(size=64, batch_size=2, epochs=1)
    train(path, raw, raw / "resume", cfg, "cpu", False)
    cfg["training"]["epochs"] = 2
    train(path, raw, raw / "resume", cfg, "cpu", True)
    train(path, raw, raw / "straight", cfg, "cpu", False)

    def checkpoint(folder):
        return torch.load(raw / folder / "models" / "checkpoints" / "latest.pt", weights_only=True)

    a, b = checkpoint("resume"), checkpoint("straight")
    assert a["identity"] == b["identity"] and len(a["history"]) == 2
    assert all(torch.equal(weight, b["model"][key]) for key, weight in a["model"].items())
    assert a["history"][1]["validation"] == b["history"][1]["validation"]
    cfg["training"]["lr"] *= 2
    with pytest.raises(ValueError, match="another dataset"):
        train(path, raw, raw / "resume", cfg, "cpu", True)
