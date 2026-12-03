"""Edge-coordinate geometry, original-image splits and COCO detection batches."""

import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from common import read


def xywh_to_xyxy(boxes) -> np.ndarray:
    result = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    result[:, 2:] += result[:, :2]
    return result


def translation(x: float, y: float) -> np.ndarray:
    return np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])


def letterbox(width: int, height: int, side: int) -> np.ndarray:
    scale = min(side / width, side / height)
    return translation((side - width * scale) / 2, (side - height * scale) / 2) @ np.diag(
        [scale, scale, 1]
    )


def augmentation(side: int, rng: np.random.Generator) -> np.ndarray:
    flip = translation(side, 0) @ np.diag([-1.0, 1.0, 1.0]) if rng.random() < 0.5 else np.eye(3)
    matrix = cv2.getRotationMatrix2D(
        (side / 2, side / 2), rng.uniform(-12, 12), rng.uniform(0.85, 1.15)
    )
    dx, dy = rng.uniform(-0.08, 0.08, 2) * side
    return translation(dx, dy) @ np.vstack((matrix, [0, 0, 1])) @ flip


def transform(
    image: np.ndarray,
    boxes: np.ndarray,
    matrix: np.ndarray,
    side: int,
    min_area: float = 0.0,
    min_visibility: float = 0.0,
) -> tuple:
    """Warp pixels and clip transformed rectangles as polygons before enclosing them."""
    # COCO edges surround pixels. OpenCV assigns integer coordinates to pixel centers.
    pixels = translation(-0.5, -0.5) @ matrix @ translation(0.5, 0.5)
    frame = cv2.warpAffine(
        image,
        pixels[:2],
        (side, side),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    viewport = np.array([[0, 0], [side, 0], [side, side], [0, side]], np.float32)
    transformed, keep = [], []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]])
        polygon = np.ascontiguousarray(corners @ matrix[:2].T, dtype=np.float32)
        full_area = cv2.contourArea(polygon)
        if full_area <= 0:
            continue
        visible, clipped = cv2.intersectConvexConvex(polygon, viewport)
        if clipped is None or visible <= 0 or visible / full_area + 1e-6 < min_visibility:
            continue
        points = clipped.reshape(-1, 2).clip(0, side)
        lower, upper = points.min(0), points.max(0)
        area = np.prod(upper - lower)
        if area > 0 and area >= min_area:
            transformed.append([*lower, *upper])
            keep.append(i)
    return frame, np.asarray(transformed, np.float32).reshape(-1, 4), np.asarray(keep, dtype=int)


def split_originals(images: list, seed: int, radius: int = 5) -> dict:
    """Group exact/perceptual duplicates transitively before seeded group allocation."""
    images = sorted(images, key=lambda row: row["id"])
    parent = list(range(len(images)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(images):
        for j in range(i):
            other = images[j]
            exact = row.get("sha256") and row["sha256"] == other.get("sha256")
            near = (
                "dhash" in row
                and "dhash" in other
                and (int(row["dhash"], 16) ^ int(other["dhash"], 16)).bit_count() <= radius
            )
            same_series = row.get("scene") and row["scene"] == other.get("scene")
            if exact or near or same_series:
                parent[root(i)] = root(j)
    groups = defaultdict(list)
    for i, row in enumerate(images):
        groups[root(i)].append(row["id"])
    groups = list(groups.values())
    if len(groups) < 3:
        raise ValueError("Need three independent original-image groups")
    random.Random(seed).shuffle(groups)
    folds = {"train": [], "validation": [], "test": []}
    counts = np.asarray([0.70, 0.15, 0.15]) * len(images)
    # Give each fold one group first, then fill the largest relative shortfall.
    for i, group in enumerate(groups):
        index = (
            i if i < 3 else int(np.argmax(1 - np.array([len(v) for v in folds.values()]) / counts))
        )
        folds[list(folds)[index]].extend(group)
    return {k: sorted(v) for k, v in folds.items()}


class ArmDataset(Dataset):
    def __init__(
        self,
        coco_path: Path,
        raw: Path,
        ids: list[int],
        side: int,
        train: bool = False,
        seed: int = 37,
        min_area: float = 9.0,
        min_visibility: float = 0.3,
    ):
        data = read(coco_path)
        records = {row["id"]: row for row in data["images"]}
        self.images = [records[idx] for idx in ids]
        self.annotations = defaultdict(list)
        for row in data["annotations"]:
            self.annotations[row["image_id"]].append(row)
        self.raw, self.side, self.train = raw, side, train
        self.seed, self.epoch = seed, 0
        self.min_area, self.min_visibility = min_area, min_visibility

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple:
        row = self.images[index]
        bgr = cv2.imdecode(
            np.fromfile(self.raw / row["file_name"], dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if bgr is None or bgr.shape[:2] != (row["height"], row["width"]):
            raise ValueError(f"Missing image or inconsistent dimensions: {row['file_name']}")
        matrix = letterbox(row["width"], row["height"], self.side)
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, row["id"]])
            matrix = augmentation(self.side, rng) @ matrix
        annotations = self.annotations[row["id"]]
        boxes = xywh_to_xyxy([a["bbox"] for a in annotations])
        frame, boxes, keep = transform(
            bgr,
            boxes,
            matrix,
            self.side,
            self.min_area if self.train else 0.0,
            self.min_visibility if self.train else 0.0,
        )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        labels = [annotations[i]["category_id"] for i in keep]
        target = dict(
            boxes=torch.from_numpy(boxes),
            labels=torch.tensor(labels, dtype=torch.int64),
            area=torch.from_numpy((boxes[:, 2:] - boxes[:, :2]).prod(1)),
            image_id=row["id"],
        )
        return tensor, target


def collate(samples: list) -> tuple:
    images, targets = zip(*samples)
    return torch.stack(images), list(targets)


def draw_sample(image: torch.Tensor, boxes, color=(64, 245, 145)) -> np.ndarray:
    frame = np.ascontiguousarray(image.detach().cpu().permute(1, 2, 0).mul(255).byte().numpy())
    for box in boxes:
        x1, y1, x2, y2 = map(float, box)
        cv2.rectangle(
            frame,
            (int(np.floor(x1)), int(np.floor(y1))),
            (int(np.ceil(x2)) - 1, int(np.ceil(y2)) - 1),
            color,
            2,
        )
    return frame


def preview() -> None:
    from PIL import Image
    from common import COCO, DATA, OUTPUT, config

    cfg = config()
    ids = list(dict.fromkeys(a["image_id"] for a in read(COCO)["annotations"]))[:6]
    if not ids:
        raise ValueError("No annotated images to preview")
    datasets = [
        ArmDataset(
            COCO, DATA / "raw", ids, cfg["training"]["size"], train=enabled, seed=cfg["seed"]
        )
        for enabled in (False, True)
    ]
    destination = OUTPUT / "augmentations"
    destination.mkdir(parents=True, exist_ok=True)
    for i, idx in enumerate(ids):
        pair = []
        for ds in datasets:
            frame, target = ds[i]
            pair.append(draw_sample(frame, target["boxes"]))
        Image.fromarray(np.concatenate(pair, axis=1)).save(destination / f"{idx}.jpg")
    print(f"Saved {len(ids)} before/after pairs to {destination}")


if __name__ == "__main__":
    preview()
