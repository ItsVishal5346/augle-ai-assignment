"""Replay cross-artifact checks against a completed local reference run."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from audit_tools import AuditData
from collect_and_annotate import too_similar
from common import COCO, DATA, ROOT, config, digest, read, write
from dataset import ArmDataset, split_originals
from detector import ArmDetector
from retrieval import documents
from train import loader, one_epoch
from validation import checked_report, summary


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root: Path) -> dict:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    cfg = read(root / "logs" / "training_config.json")
    spec = cfg["training"]
    originals, coco = read(DATA / "manifest.json"), read(COCO)
    require(len(originals) >= config()["collection"]["target"], "Collection target not reached")
    require(len(originals) == len(coco["images"]), "Manifest/COCO count mismatch")
    ids = [row["id"] for row in originals]
    require(len(set(ids)) == len(ids), "Repeated original image ID")
    require(len({r["sha256"] for r in originals}) == len(ids), "Repeated JPEG checksum")
    require(len({r["source"] for r in originals}) == len(ids), "Repeated source page")
    require(set(ids) == {r["id"] for r in coco["images"]}, "Manifest/COCO ID mismatch")
    images = {r["id"]: r for r in coco["images"]}
    rejected = {int(k) for k in read(DATA / "review_exclusions.json")}
    require(not rejected.intersection(ids), "Rejected image entered the dataset")
    for i, row in enumerate(originals):
        name = row["file_name"]
        require(
            row["source"] and row["license_name"] and row["artist"],
            f"Missing attribution for {name}",
        )
        require(
            all(
                row[k] == images[row["id"]][k]
                for k in ("file_name", "sha256", "width", "height", "dhash")
            ),
            f"COCO provenance mismatch for {name}",
        )
        require(
            not too_similar(
                row["dhash"],
                (r["dhash"] for r in originals[:i]),
                cfg["collection"]["hash_distance"],
            ),
            f"Near duplicate {name}",
        )
        image_path = DATA / "raw" / name
        require(
            hashlib.sha256(image_path.read_bytes()).hexdigest() == row["sha256"], f"Changed {name}"
        )
        with Image.open(image_path) as image:
            require(
                image.size == (row["width"], row["height"]), f"Wrong manifest dimensions for {name}"
            )
            require(
                min(image.size) >= cfg["collection"]["min_short"]
                and max(image.size) >= cfg["collection"]["min_long"],
                f"Undersize {name}",
            )
    indexed = checked_report(coco, DATA / "raw", None)
    require(indexed["valid"] and not indexed["errors"], "Invalid COCO data")
    require(read(COCO.with_name("validation.json")) == indexed, "Stale validation report")
    require(read(COCO.with_name("summary.json")) == summary(coco), "Stale summary")
    folds = read(root / "data" / "splits" / "ids.json")
    expected = split_originals(coco["images"], cfg["seed"], cfg["collection"]["hash_distance"])
    require(folds == expected, "Stored split differs from deterministic grouped split")
    require(
        sorted(sum(folds.values(), [])) == sorted(ids),
        "Originals missing or duplicated across splits",
    )
    identity = digest([coco, folds, {k: v for k, v in spec.items() if k != "epochs"}, cfg["seed"]])
    require(identity == cfg["identity"], "Run fingerprint mismatch")
    audit = AuditData(COCO, root / "logs")
    epochs = [row["epoch"] for row in audit.epochs]
    require(epochs == list(range(1, len(epochs) + 1)) and epochs, "Epoch history incomplete")
    for row in audit.epochs:
        for phase in ("train", "validation"):
            require(
                all(x is None or math.isfinite(x) for x in row[phase].values()),
                "Non-finite history",
            )
    latest = torch.load(
        root / "models" / "checkpoints" / "latest.pt", map_location="cpu", weights_only=True
    )
    best = torch.load(
        root / "models" / "checkpoints" / "best.pt", map_location="cpu", weights_only=True
    )
    require(latest["identity"] == best["identity"] == identity, "Wrong checkpoint fingerprint")
    require(latest["history"] == audit.epochs, "Checkpoint and JSONL history differ")
    require(
        audit.training_metrics()["best_epoch"] == best["epoch"],
        "Best checkpoint selection mismatch",
    )
    events = EventAccumulator(
        str(root / "logs" / "tensorboard"), size_guidance={"images": 0, "scalars": 0}
    )
    events.Reload()
    for tag in (
        "train/loss",
        "validation/loss",
        "validation/map",
        "validation/map50",
        "lr",
        "seconds",
    ):
        require(
            [e.step for e in events.Scalars(tag)] == epochs, f"Missing TensorBoard scalar {tag}"
        )
    for tag in ("train/augmented", "validation/truth_prediction"):
        require([e.step for e in events.Images(tag)] == epochs, f"Missing TensorBoard image {tag}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = ArmDetector()
    model.load_state_dict(best["model"])
    require(
        sum(p.numel() for p in model.parameters()) == cfg["parameters"], "Parameter count mismatch"
    )
    test = ArmDataset(COCO, DATA / "raw", folds["test"], spec["size"])
    replay, _ = one_epoch(model, loader(test, spec["batch_size"], cfg["seed"]), "cpu", spec)
    recorded = read(root / "logs" / "test_metrics.json")["test"]
    calibration = read(root / "logs" / "operating_point.json")
    require(
        calibration["identity"] == identity
        and calibration["best_epoch"] == best["epoch"]
        and calibration["device"] == "cpu"
        and calibration["selected_on"] == "validation",
        "Calibration provenance mismatch",
    )
    require(
        calibration["selected"]
        == max(calibration["validation"], key=lambda r: (r["f1"], r["score_threshold"])),
        "Validation threshold selection mismatch",
    )
    for key, value in calibration["preset_test"].items():
        require(replay[key] == value, f"Held-out CPU reference mismatch for {key}")
    # Compare aggregates across backends and thresholded counts within a backend.
    for key in ("map", "map50", "loss"):
        require(
            math.isclose(replay[key], recorded[key], rel_tol=2e-4, abs_tol=2e-4),
            f"Held-out CPU replay mismatch for {key}: {replay[key]} vs {recorded[key]}",
        )
    device = cfg["device"]
    original_replay = replay if device == "cpu" else None
    if device.startswith("cuda") and torch.cuda.is_available():
        original_replay, _ = one_epoch(
            model.to(device), loader(test, spec["batch_size"], cfg["seed"]), device, spec
        )
    if original_replay is not None:
        for key, value in recorded.items():
            require(
                original_replay[key] == value
                if key in ("tp", "fp", "fn", "score_threshold", "unassigned_boxes")
                else math.isclose(original_replay[key], value, rel_tol=1e-6, abs_tol=1e-7),
                f"Held-out original device mismatch for {key}",
            )
    docs = documents(audit)
    meta = read(root / "vector_store" / "records.json")
    require(meta["documents"] == docs, "Stale retrieval documents")
    require(meta["key"] == digest([cfg["audit"]["revision"], docs]), "Wrong index fingerprint")
    index_hash = hashlib.sha256((root / "vector_store" / "records.faiss").read_bytes()).hexdigest()
    require(meta["sha256"] == index_hash, "Changed FAISS index")
    by_ref = {d["ref"]: d for d in docs}
    tools = []
    for i, name in enumerate(("find_small_bounding_boxes", "analyze_class_imbalance"), 1):
        trace = read(root / "outputs" / "audit_reports" / f"demo-{i}.json")
        require(trace["retrieved"] and trace["answer"], "Incomplete demo transcript")
        for result in trace["retrieved"]:
            require(
                by_ref.get(result["ref"]) == {k: v for k, v in result.items() if k != "similarity"},
                "Transcript cites a stale retrieved record",
            )
        matches = [c for c in trace["calls"] if c["tool"] == name]
        require(bool(matches), f"Missing native call {name}")
        for call in trace["calls"]:
            if "error" in call["output"]:
                continue
            require(
                call["output"] == audit.call(call["tool"], call["arguments"]),
                f"Stale tool result {call['tool']}",
            )
        if i == 1:
            result = matches[-1]["output"]
            require(
                result["relative_threshold"] == 0.02 and result["absolute_threshold"] == 0,
                "Small box demo arguments do not match the question",
            )
        tools.append(name)
    return dict(
        images=len(ids),
        annotations=len(coco["annotations"]),
        coco_validation=indexed,
        split_sizes={k: len(v) for k, v in folds.items()},
        epochs=len(epochs),
        parameters=cfg["parameters"],
        best_epoch=best["epoch"],
        cpu_test_replay=replay,
        recorded_device=device,
        recorded_device_replay=original_replay,
        verified_tools=tools,
        indexed_documents=len(docs),
        checked_image_events=2 * len(epochs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    report = verify(args.run_dir)
    write(args.run_dir / "outputs" / "audit_reports" / "repository_audit.json", report)
    print(json.dumps(report, indent=2))
