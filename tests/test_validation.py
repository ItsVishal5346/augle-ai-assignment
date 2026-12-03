import pytest

from validation import validate


@pytest.mark.parametrize("value", [None, "x", [1, 2], [1, 2, float("nan"), 4], [True, 2, 3, 4]])
def test_malformed_boxes(sample, value):
    data, _, _ = sample
    data["annotations"][0]["bbox"] = value
    assert any(e["reason"] == "malformed bbox" for e in validate(data))


def test_invalid_dimensions_and_reference_types(sample):
    data, _, _ = sample
    data["images"][0]["width"] = -2
    data["annotations"][0]["image_id"] = []
    reasons = {e["reason"] for e in validate(data)}
    assert {"invalid dimensions", "missing image reference"} <= reasons
