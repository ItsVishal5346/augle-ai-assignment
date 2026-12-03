"""Manually train, checkpoint and evaluate the custom industrial arm detector."""

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from common import COCO, DATA, ROOT, config, device_for, digest, read, write
from dataset import ArmDataset, collate, draw_sample, split_originals
from detector import ArmDetector, detect, detection_loss
from evaluation import evaluate_records
from validation import checked_report


def loader(dataset, batch: int, seed: int) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch, shuffle=dataset.train, collate_fn=collate, generator=gen
    )


def one_epoch(model, batches, device, spec, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals, examples, dropped, records = Counter(), 0, 0, []
    preview = None
    with torch.set_grad_enabled(training):
        for images, targets in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(images.to(device))
            losses, conflicts = detection_loss(output, targets, spec["size"])
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError("Non-finite detector objective")
            if training:
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
            else:
                predictions = detect(output, spec["size"])
                records.extend(zip(targets, predictions))
            if preview is None:
                frame = draw_sample(images[0], targets[0]["boxes"])
                if not training:
                    boxes, scores = predictions[0]
                    predicted = draw_sample(
                        images[0], boxes[scores >= spec["score_threshold"]], (255, 146, 48)
                    )
                    frame = np.concatenate([frame, predicted], axis=1)
                preview = frame
            for key, tensor in losses.items():
                totals[key] += float(tensor.detach()) * len(images)
            examples += len(images)
            dropped += conflicts
    if not examples:
        raise ValueError("Empty split")
    values = {k: v / examples for k, v in totals.items()}
    values["unassigned_boxes"] = dropped
    if not training:
        values.update(evaluate_records(records, spec["size"], spec["score_threshold"]))
    return values, preview


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def save_history(path: Path, history: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in history), encoding="utf-8"
    )
    os.replace(temp, path)


def curves(history, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    epochs = [x["epoch"] for x in history]
    for phase in ("train", "validation"):
        axes[0].plot(epochs, [x[phase]["loss"] for x in history], label=phase)
    for key in ("map", "map50", "f1"):
        axes[1].plot(epochs, [x["validation"][key] for x in history], label=key)
    for ax, title in zip(axes, ("Detection loss", "Validation metrics")):
        ax.set(xlabel="Epoch", title=title)
        ax.legend()
        ax.grid(alpha=0.2)
    axes[1].set_ylim(0, 1)
    fig.savefig(directory / "curves.png", dpi=140)
    plt.close(fig)


def train(coco_path: Path, raw: Path, root: Path, cfg: dict, device_name: str, resume: bool):
    spec, seed = cfg["training"], cfg["seed"]
    if (
        spec["size"] < 64
        or spec["size"] % 32
        or min(spec["epochs"], spec["batch_size"], spec["patience"]) < 1
    ):
        raise ValueError(
            "Use a size >=64 divisible by 32, positive epochs, batch size and patience"
        )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = device_for(device_name)
    data = read(coco_path)
    checked_report(data, raw, None)
    if [c["id"] for c in data["categories"]] != [1]:
        raise ValueError("This detector expects the single COCO category ID 1")
    for row in data["images"]:
        path = raw / row["file_name"]
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if row.setdefault("sha256", checksum) != checksum:
            raise ValueError(f"Image checksum changed: {row['file_name']}")
        if "dhash" not in row:
            from collect_and_annotate import dhash

            with Image.open(path) as original:
                row["dhash"] = dhash(original)
    splits = split_originals(data["images"], seed, cfg["collection"]["hash_distance"])
    datasets = {
        key: ArmDataset(
            coco_path,
            raw,
            ids,
            spec["size"],
            key == "train",
            seed,
            spec["min_area"],
            spec["min_visibility"],
        )
        for key, ids in splits.items()
    }
    for key in ("train", "validation", "test"):
        if not any(datasets[key].annotations[idx] for idx in splits[key]):
            raise ValueError(f"No positive objects in {key}. Review the input data and split.")
    logs, output = root / "logs", root / "outputs"
    checkpoint = root / "models" / "checkpoints" / "latest.pt"
    best = checkpoint.with_name("best.pt")
    history_path = logs / "training_metrics.jsonl"
    if checkpoint.exists() and not resume:
        raise FileExistsError("Existing run. Use --resume or a distinct --run-dir.")
    identity = digest([data, splits, {k: v for k, v in spec.items() if k != "epochs"}, seed])
    model = ArmDetector().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    history, stale, best_key, best_weights, best_epoch = [], 0, (-1.0, -float("inf")), None, 0
    if resume:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if identity != state["identity"]:
            raise ValueError(
                "Checkpoint belongs to another dataset, split or training configuration"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, stale, best_key = state["history"], state["stale"], state["best_key"]
        best_epoch, best_weights = state["best_epoch"], state["best_weights"]
        save_history(history_path, history)
    if len(history) > spec["epochs"]:
        raise ValueError("Requested epoch count precedes the saved checkpoint")
    write(root / "data" / "splits" / "ids.json", splits)
    write(
        logs / "training_config.json",
        dict(
            **cfg,
            device=str(device),
            identity=identity,
            parameters=sum(p.numel() for p in model.parameters()),
        ),
    )
    for folder in ("predictions", "augmentations"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    with SummaryWriter(
        log_dir=str(logs / "tensorboard"), purge_step=len(history) + 1 if resume else None
    ) as writer:
        for epoch in range(len(history) + 1, spec["epochs"] + 1):
            if stale >= spec["patience"]:
                break
            start = time.perf_counter()
            datasets["train"].epoch = epoch
            lr = optimizer.param_groups[0]["lr"]
            values, image = one_epoch(
                model,
                loader(datasets["train"], spec["batch_size"], seed + epoch),
                device,
                spec,
                optimizer,
            )
            val, comparison = one_epoch(
                model, loader(datasets["validation"], spec["batch_size"], seed), device, spec
            )
            scheduler.step(val["loss"])
            key = (val["map"], -val["loss"])
            if key > best_key:
                best_key, best_epoch, stale = key, epoch, 0
                best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            row = dict(
                epoch=epoch,
                lr=lr,
                seconds=time.perf_counter() - start,
                train=values,
                validation=val,
            )
            history.append(row)
            for phase in ("train", "validation"):
                for name, value in row[phase].items():
                    if value is not None:
                        writer.add_scalar(f"{phase}/{name}", value, epoch)
            for name in ("lr", "seconds"):
                writer.add_scalar(name, row[name], epoch)
            for name, array, folder in (
                ("train/augmented", image, "augmentations"),
                ("validation/truth_prediction", comparison, "predictions"),
            ):
                writer.add_image(name, array, epoch, dataformats="HWC")
                Image.fromarray(array).save(output / folder / f"epoch-{epoch:03d}.jpg")
            state = dict(
                identity=identity,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                history=history,
                stale=stale,
                best_epoch=best_epoch,
                best_weights=best_weights,
                best_key=best_key,
            )
            save_state(checkpoint, state)
            if best_epoch == epoch:
                save_state(best, dict(model=best_weights, epoch=best_epoch, identity=identity))
            save_history(history_path, history)
            writer.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
    save_state(best, dict(model=best_weights, epoch=best_epoch, identity=identity))
    model.load_state_dict(best_weights)
    test, comparison = one_epoch(
        model, loader(datasets["test"], spec["batch_size"], seed), device, spec
    )
    Image.fromarray(comparison).save(output / "predictions" / "held-out.jpg")
    result = dict(
        best_epoch=best_epoch, epochs_run=len(history), test_images=len(splits["test"]), test=test
    )
    write(logs / "test_metrics.json", result)
    curves(history, output)
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, default=COCO)
    parser.add_argument("--images", type=Path, default=DATA / "raw")
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--size", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    for key in ("epochs", "batch_size", "size"):
        if getattr(args, key) is not None:
            cfg["training"][key] = getattr(args, key)
    from filelock import FileLock

    args.run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.run_dir / "training.lock"), timeout=0):
        train(args.coco, args.images, args.run_dir, cfg, args.device, args.resume)


if __name__ == "__main__":
    main()
