import cv2
import numpy as np
import pytest

from dataset import letterbox, transform, translation, xywh_to_xyxy


def run(matrix, box=(2, 3, 5, 7), **kwargs):
    pixels = np.zeros((10, 10, 3), np.uint8)
    pixels[3:7, 2:5] = 255
    return transform(pixels, np.array([box]), matrix, 10, **kwargs)


@pytest.mark.parametrize(
    "shape, expected", [((20, 20), [0, 0, 10, 10]), ((20, 10), [0, 2.5, 10, 7.5])]
)
def test_resize_letterbox(shape, expected):
    w, h = shape
    _, boxes, _ = run(letterbox(w, h, 10), (0, 0, w, h))
    np.testing.assert_allclose(boxes[0], expected)


@pytest.mark.parametrize(
    "matrix, expected",
    [
        (translation(10, 0) @ np.diag([-1, 1, 1]), [5, 3, 8, 7]),
        (np.vstack([cv2.getRotationMatrix2D((5, 5), 90, 1), [0, 0, 1]]), [3, 5, 7, 8]),
        (translation(2, -1), [4, 2, 7, 6]),
        (translation(-3, 0), [0, 3, 2, 7]),
    ],
)
def test_geometry_and_pixel_agreement(matrix, expected):
    pixels, boxes, keep = run(matrix)
    np.testing.assert_allclose(boxes[0], expected, atol=1e-5)
    y, x = np.where(pixels[:, :, 0] == 255)
    assert [x.min(), y.min(), x.max() + 1, y.max() + 1] == expected
    assert keep.tolist() == [0]


def test_visibility_area_and_empty():
    assert run(translation(-3, 0), min_visibility=0.7)[1].shape == (0, 4)
    assert run(np.eye(3), min_area=13)[1].shape == (0, 4)
    assert run(translation(-20, 0))[1].shape == (0, 4)
    assert xywh_to_xyxy([]).shape == (0, 4)
    np.testing.assert_equal(xywh_to_xyxy([[2, 3, 3, 4]]), [[2, 3, 5, 7]])
