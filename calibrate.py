"""Select a reporting threshold on validation data and apply it once to the test fold."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import COCO, DATA, ROOT, digest, read, write
from dataset import ArmDataset, draw_sample
from detector import ArmDetector, detect
from evaluation import evaluate_records
from train import loader


@torch.inference_mode()
def predict(model, dataset, batch):
    records = []
    for images, targets in loader(dataset, batch, 0):
        records.extend(zip(targets, detect(model(images), dataset.side)))
    return records


def calibrate(root: Path) -> dict:
    cfg = read(root / "logs" / "training_config.json")
    folds = read(root / "data" / "splits" / "ids.json")
    spec = cfg["training"]
    checkpoint = torch.load(
        root / "models" / "checkpoints" / "best.pt", map_location="cpu", weights_only=True
    )
    identity = digest(
        [read(COCO), folds, {k: v for k, v in spec.items() if k != "epochs"}, cfg["seed"]]
    )
    if checkpoint["identity"] != identity or set(folds["validation"]) & set(folds["test"]):
        raise ValueError("Checkpoint identity or split isolation failed")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = ArmDetector().eval()
    model.load_state_dict(checkpoint["model"])
    side = spec["size"]
    validation = ArmDataset(COCO, DATA / "raw", folds["validation"], side)
    comparisons = []
    val_records = predict(model, validation, spec["batch_size"])
    for percentage in range(25, 96, 5):
        metrics = evaluate_records(val_records, side, percentage / 100)
        comparisons.append(
            {k: metrics[k] for k in ("score_threshold", "f1", "precision", "recall")}
        )
    selected = max(comparisons, key=lambda row: (row["f1"], row["score_threshold"]))
    threshold = selected["score_threshold"]
    test = ArmDataset(COCO, DATA / "raw", folds["test"], side)
    records = predict(model, test, spec["batch_size"])
    result = dict(
        identity=identity,
        best_epoch=checkpoint["epoch"],
        device="cpu",
        selected_on="validation",
        criterion="highest F1, then highest score threshold",
        validation=comparisons,
        selected=selected,
        preset_test=evaluate_records(records, side, spec["score_threshold"]),
        test=evaluate_records(records, side, threshold),
    )
    write(root / "logs" / "operating_point.json", result)
    rows = []
    for i, (target, (boxes, scores)) in enumerate(records[:4]):
        image, _ = test[i]
        rows.append(
            np.concatenate(
                [
                    draw_sample(image, target["boxes"]),
                    draw_sample(image, boxes[scores >= threshold], (255, 146, 48)),
                ],
                axis=1,
            )
        )
    Image.fromarray(np.concatenate(rows, axis=0)).save(
        root / "outputs" / "predictions" / "calibrated.jpg"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    print(calibrate(args.run_dir)["test"])
