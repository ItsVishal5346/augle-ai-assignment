"""COCO AP and single-class score-threshold metrics in the evaluation frame."""

import contextlib
import io

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou


def evaluate_records(records: list, side: int, threshold: float) -> dict:
    images, annotations, detections = [], [], []
    tp = fp = fn = 0
    matched_iou = []
    for target, (boxes, scores) in records:
        idx = target["image_id"]
        images.append(dict(id=idx, width=side, height=side))
        truth = target["boxes"].cpu()
        for x, y, x2, y2 in truth.tolist():
            annotations.append(
                dict(
                    id=len(annotations) + 1,
                    image_id=idx,
                    category_id=1,
                    bbox=[x, y, x2 - x, y2 - y],
                    area=(x2 - x) * (y2 - y),
                    iscrowd=0,
                )
            )
        used = torch.zeros(len(truth), dtype=torch.bool)
        for i in scores.argsort(descending=True, stable=True):
            x, y, x2, y2 = boxes[i].tolist()
            detections.append(
                dict(
                    image_id=idx, category_id=1, bbox=[x, y, x2 - x, y2 - y], score=float(scores[i])
                )
            )
            if scores[i] < threshold:
                continue
            if (~used).any():
                overlap = box_iou(boxes[i : i + 1], truth)[0].masked_fill(used, -1)
                value, best = overlap.max(0)
                if value >= 0.5:
                    used[best] = True
                    tp += 1
                    matched_iou.append(float(value))
                    continue
            fp += 1
        fn += int((~used).sum())
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    ap = ap50 = None
    if annotations:
        ap = ap50 = 0.0
        if detections:
            with contextlib.redirect_stdout(io.StringIO()):
                gt = COCO()
                gt.dataset = dict(
                    info={},
                    images=images,
                    annotations=annotations,
                    categories=[dict(id=1, name="industrial robotic arm")],
                )
                gt.createIndex()
                evaluator = COCOeval(gt, gt.loadRes(detections), "bbox")
                evaluator.evaluate()
                evaluator.accumulate()
                evaluator.summarize()
                ap, ap50 = map(float, evaluator.stats[:2])
    return dict(
        map=ap,
        map50=ap50,
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        matched_iou=sum(matched_iou) / len(matched_iou) if matched_iou else None,
        tp=tp,
        fp=fp,
        fn=fn,
        score_threshold=threshold,
    )
