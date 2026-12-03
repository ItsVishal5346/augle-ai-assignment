"""Check this project's box-only COCO contract before indexing or training."""

import contextlib
import io
import math
from collections import Counter
from pathlib import Path

from PIL import Image

from common import DATA, write


def number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate(coco: dict, raw: Path | None = None) -> list[dict]:
    errors = []

    def error(message, image=None, annotation=None):
        errors.append(dict(reason=message, image_id=image, annotation_id=annotation))

    if not isinstance(coco, dict) or not isinstance(coco.get("info"), dict):
        error("missing or invalid info")
    if not isinstance(coco, dict):
        return errors
    tables = {}
    for key in ("images", "annotations", "categories", "licenses"):
        records = coco.get(key)
        tables[key] = {}
        if not isinstance(records, list):
            error("missing or invalid table " + key)
            continue
        for row in records:
            if not isinstance(row, dict) or type(row.get("id")) is not int:
                error("invalid record ID in " + key)
                continue
            idx = row["id"]
            if idx in tables[key]:
                error(
                    "duplicate ID in " + key,
                    idx if key == "images" else row.get("image_id"),
                    idx if key == "annotations" else None,
                )
            tables[key][idx] = row
    for category in tables["categories"].values():
        if not isinstance(category.get("name"), str) or not category["name"].strip():
            error("invalid category name")
    filenames = set()
    for idx, row in tables["images"].items():
        name = row.get("file_name")
        if not isinstance(name, str) or not name or Path(name).name != name or name in filenames:
            error("invalid or repeated file_name", idx)
            continue
        filenames.add(name)
        if any(type(row.get(k)) is not int or row[k] <= 0 for k in ("width", "height")):
            error("invalid dimensions", idx)
        if "license" in row and (
            type(row["license"]) is not int or row["license"] not in tables["licenses"]
        ):
            error("unknown license", idx)
        if raw is not None:
            try:
                with Image.open(raw / name) as image:
                    if image.size != (row.get("width"), row.get("height")):
                        error("file dimensions disagree", idx)
                    image.verify()
            except (OSError, SyntaxError, ValueError):
                error("missing or unreadable image", idx)
    for row in coco.get("annotations", []) if isinstance(coco.get("annotations"), list) else []:
        if not isinstance(row, dict):
            continue
        idx, aid, cat = row.get("image_id"), row.get("id"), row.get("category_id")
        img = tables["images"].get(idx) if type(idx) is int else None
        if img is None:
            error("missing image reference", idx, aid)
        if type(cat) is not int or cat not in tables["categories"]:
            error("missing category reference", idx, aid)
        if type(row.get("iscrowd")) is not int or row["iscrowd"] != 0:
            error("expected non-crowd annotation", idx, aid)
        box = row.get("bbox")
        if not isinstance(box, list) or len(box) != 4 or not all(number(v) for v in box):
            error("malformed bbox", idx, aid)
            continue
        x, y, w, h = box
        if w <= 0 or h <= 0:
            error("degenerate bbox", idx, aid)
        if img and all(number(img.get(k)) for k in ("width", "height")):
            if min(x, y) < 0 or x + w > img["width"] + 1e-5 or y + h > img["height"] + 1e-5:
                error("out-of-bounds bbox", idx, aid)
        if not number(row.get("area")) or not math.isclose(
            row["area"], w * h, rel_tol=1e-6, abs_tol=1e-5
        ):
            error("area mismatch", idx, aid)
    return errors


def summary(coco: dict) -> dict:
    images, boxes = coco["images"], coco["annotations"]
    counts = Counter(a["category_id"] for a in boxes)
    covered = len({a["image_id"] for a in boxes})

    def stats(values):
        return (
            dict(min=min(values), max=max(values), mean=sum(values) / len(values))
            if values
            else dict(min=None, max=None, mean=None)
        )

    return dict(
        images=len(images),
        annotations=len(boxes),
        images_with_boxes=covered,
        empty_images=len(images) - covered,
        coverage=covered / len(images) if images else None,
        categories=[
            dict(id=c["id"], name=c["name"], annotations=counts[c["id"]])
            for c in coco["categories"]
        ],
        width=stats([i["width"] for i in images]),
        height=stats([i["height"] for i in images]),
        bbox_area=stats([a["bbox"][2] * a["bbox"][3] for a in boxes]),
    )


def checked_report(coco: dict, raw: Path, destination: Path | None = DATA / "annotations") -> dict:
    from pycocotools.coco import COCO

    errors = validate(coco, raw)
    result = dict(valid=not errors, errors=errors)
    if not errors:
        api = COCO()
        api.dataset = coco
        with contextlib.redirect_stdout(io.StringIO()):
            api.createIndex()
        result["indexed_images"] = len(api.getImgIds())
        result["indexed_annotations"] = len(api.getAnnIds())
    if destination:
        write(destination / "validation.json", result)
    if errors:
        raise ValueError(f"COCO validation failed: {errors[:5]}")
    if destination:
        write(destination / "summary.json", summary(coco))
    return result
