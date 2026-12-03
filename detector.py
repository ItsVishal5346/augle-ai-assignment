"""Single-class, two-slot grid detector initialized from scratch."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import generalized_box_iou_loss, nms


def conv(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU()
    )


class Residual(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.path = nn.Sequential(
            conv(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return F.silu(x + self.path(x))


class ArmDetector(nn.Module):
    slots = 2

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 16, 2), conv(16, 24, 2), conv(24, 40, 2), Residual(40))
        self.local = nn.Sequential(conv(40, 64, 2), Residual(64))
        self.context = nn.Sequential(conv(64, 96, 2), Residual(96))
        self.fuse = conv(64 + 96, 64)
        self.head = nn.Conv2d(64, self.slots * 5, 1)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        # Initial center in each cell. Small and large slots start at different scales.
        with torch.no_grad():
            biases = self.head.bias.view(self.slots, 5)
            biases[:, 0] = -2.2
            for i, prior in enumerate((0.22, 0.60)):
                biases[i, 3:] = math.log(prior / (1 - prior))

    def forward(self, images):
        local = self.local(self.stem(images))
        context = F.interpolate(self.context(local), size=local.shape[-2:], mode="nearest")
        raw = self.head(self.fuse(torch.cat([local, context], dim=1)))
        b, _, h, w = raw.shape
        return raw.view(b, self.slots, 5, h, w).permute(0, 3, 4, 1, 2)


def decode_boxes(prediction: torch.Tensor) -> torch.Tensor:
    """Decode to normalized xyxy, preserving out-of-frame extents for the training loss."""
    _, h, w, _, _ = prediction.shape
    y, x = torch.meshgrid(
        torch.arange(h, device=prediction.device),
        torch.arange(w, device=prediction.device),
        indexing="ij",
    )
    grid = torch.stack((x, y), -1).unsqueeze(2)
    centers = (grid + prediction[..., 1:3].sigmoid()) / prediction.new_tensor([w, h])
    half = prediction[..., 3:5].sigmoid() / 2
    return torch.cat((centers - half, centers + half), -1)


def assign(targets: list, shape, side: int, device) -> tuple:
    batch, h, w, slots, _ = shape
    mask = torch.zeros((batch, h, w, slots), dtype=torch.bool)
    desired = torch.zeros((*mask.shape, 4))
    dropped = 0
    for i, target in enumerate(targets):
        boxes = target["boxes"].detach().cpu() / side
        # Small objects get first choice when several centers collide.
        order = (boxes[:, 2:] - boxes[:, :2]).prod(1).argsort(stable=True)
        for box in boxes[order]:
            cx, cy = (box[:2] + box[2:]) / 2
            col, row = min(w - 1, int(cx * w)), min(h - 1, int(cy * h))
            scale = float((box[2:] - box[:2]).prod().sqrt())
            choices = sorted(range(slots), key=lambda k: abs(scale - (0.22, 0.60)[k]))
            for slot in choices:
                if not mask[i, row, col, slot]:
                    mask[i, row, col, slot] = True
                    desired[i, row, col, slot] = box
                    break
            else:
                dropped += 1
    return mask.to(device), desired.to(device), dropped


def detection_loss(prediction, targets, side):
    mask, desired, dropped = assign(targets, prediction.shape, side, prediction.device)
    logits = prediction[..., 0]
    zero = prediction.sum() * 0.0
    positives = logits[mask]
    negatives = logits[~mask]
    pos = (
        (F.softplus(-positives) * (1 - positives.sigmoid()).square()).mean()
        if positives.numel()
        else zero
    )
    if negatives.numel():
        negative_losses = F.softplus(negatives) * negatives.sigmoid().square()
        count = min(negatives.numel(), max(16, 3 * positives.numel()))
        neg = negative_losses.topk(count).values.mean()
    else:
        neg = zero
    obj = pos + neg
    if positives.numel():
        actual = decode_boxes(prediction)[mask]
        box = generalized_box_iou_loss(actual, desired[mask], reduction="mean")
        reg = F.smooth_l1_loss(actual, desired[mask], beta=0.05)
    else:
        box, reg = zero, zero
    return {"loss": obj + 2 * box + reg, "objectness": obj, "giou": box, "smooth_l1": reg}, dropped


@torch.no_grad()
def detect(output, side, floor=0.001, overlap=0.5):
    boxes = decode_boxes(output).reshape(len(output), -1, 4).clamp(0, 1) * side
    scores = output[..., 0].sigmoid().reshape(len(output), -1)
    predictions = []
    for rects, confidence in zip(boxes, scores):
        keep = (confidence >= floor) & (rects[:, 2:] > rects[:, :2]).all(1)
        rects, confidence = rects[keep], confidence[keep]
        selected = nms(rects, confidence, overlap)[:100]
        predictions.append((rects[selected].cpu(), confidence[selected].cpu()))
    return predictions
