"""Small deterministic, explicitly synthetic fixtures for unit tests."""

import json

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def sample(tmp_path):
    rows = []
    for idx in range(1, 7):
        pixels = np.zeros((48, 64, 3), np.uint8)
        pixels[8:24, 10:30, 0] = 255
        name = f"{idx}.png"
        Image.fromarray(pixels).save(tmp_path / name)
        rows.append(dict(id=idx, file_name=name, width=64, height=48))
    annotations = [
        dict(id=i, image_id=1, category_id=1, bbox=b, area=b[2] * b[3], iscrowd=0)
        for i, b in enumerate([[10, 8, 20, 16], [36, 18, 8, 8]], 1)
    ]
    data = dict(
        info={},
        licenses=[],
        images=rows,
        annotations=annotations,
        categories=[dict(id=1, name="industrial robotic arm")],
    )
    path = tmp_path / "instances.json"
    path.write_text(json.dumps(data))
    return data, path, tmp_path
