"""Exact whole-dataset calculations available to the local language model."""

import json
from pathlib import Path

from common import read
from validation import number, summary, validate


def schema(name, description, properties=None):
    return dict(
        type="function",
        function=dict(
            name=name,
            description=description
            if properties
            else description + " Takes zero arguments. Pass {}.",
            parameters=dict(
                type="object", properties=properties or {}, required=[], additionalProperties=False
            ),
        ),
    )


TOOLS = [
    schema(
        "find_small_bounding_boxes",
        "Find boxes below a fraction of image area or absolute pixel area.",
        {
            "relative_threshold": dict(
                type="number",
                minimum=0,
                maximum=1,
                default=0.01,
                description="Fraction of source-image area, e.g. 0.01 for one percent.",
            ),
            "absolute_threshold": dict(
                type="number",
                minimum=0,
                default=0,
                description="Area in square pixels. Zero disables this criterion.",
            ),
        },
    ),
    schema(
        "analyze_class_imbalance",
        "Compute exact per-class counts, proportions and imbalance status.",
    ),
    schema(
        "validate_annotations",
        "Check COCO records, references, areas and bounds; identify invalid IDs.",
    ),
    schema(
        "analyze_training_metrics",
        "Find best validation epoch, loss changes and evidence of divergence.",
    ),
    schema(
        "dataset_summary",
        "Count all images, annotations, coverage, categories, dimensions and box areas.",
    ),
]


class AuditData:
    def __init__(self, coco: Path, logdir: Path):
        self.coco_path, self.logdir = coco, logdir
        self.coco = read(coco)
        metrics = logdir / "training_metrics.jsonl"
        self.epochs = (
            [
                json.loads(row)
                for row in metrics.read_text(encoding="utf-8").splitlines()
                if row.strip()
            ]
            if metrics.exists()
            else []
        )

    def call(self, name: str, arguments: dict) -> dict:
        specs = {
            entry["function"]["name"]: entry["function"]["parameters"]["properties"]
            for entry in TOOLS
        }
        if name not in specs:
            raise ValueError("Unknown tool")
        if not isinstance(arguments, dict) or set(arguments) - specs[name].keys():
            if not specs[name]:
                raise ValueError(
                    f"Retry {name} with exactly an empty JSON object {{}}. The dataset is already open."
                )
            raise ValueError(f"Allowed arguments for {name}: {sorted(specs[name])}")
        for key, value in arguments.items():
            spec = specs[name][key]
            if (
                not number(value)
                or value < spec["minimum"]
                or value > spec.get("maximum", float("inf"))
            ):
                raise ValueError(f"Invalid numerical argument {key}")
        if name == "analyze_training_metrics":
            return self.training_metrics()
        errors = validate(self.coco)
        if name == "validate_annotations" or errors:
            return dict(
                source=self.coco_path.name, valid=not errors, issue_count=len(errors), issues=errors
            )
        base = dict(source=self.coco_path.name)
        if name == "dataset_summary":
            return {**base, **summary(self.coco)}
        if name == "analyze_class_imbalance":
            stats = summary(self.coco)
            counts = [c["annotations"] for c in stats["categories"]]
            for category in stats["categories"]:
                category["proportion"] = (
                    category["annotations"] / stats["annotations"] if stats["annotations"] else None
                )
            applicable = len(counts) >= 2 and sum(counts) > 0
            return dict(
                **base,
                categories=stats["categories"],
                category_count=len(counts),
                applicable=applicable,
                conclusion="Class imbalance is not applicable to a single category."
                if len(counts) == 1
                else None,
                imbalanced=(max(counts) > 2 * min(counts)) if applicable else None,
                criterion="largest count exceeds twice the smallest",
                total_annotations=sum(counts),
            )
        relative = arguments.get("relative_threshold", 0.01)
        absolute = arguments.get("absolute_threshold", 0.0)
        images = {row["id"]: row for row in self.coco["images"]}
        matches = []
        for a in self.coco["annotations"]:
            image = images[a["image_id"]]
            area = a["bbox"][2] * a["bbox"][3]
            fraction = area / (image["width"] * image["height"])
            if area < absolute or fraction < relative:
                matches.append(
                    dict(
                        image_id=a["image_id"],
                        annotation_id=a["id"],
                        area_px2=area,
                        fraction=fraction,
                    )
                )
        return dict(
            **base,
            relative_threshold=relative,
            absolute_threshold=absolute,
            matches=len(matches),
            total_annotations=len(self.coco["annotations"]),
            affected_images=len({m["image_id"] for m in matches}),
            boxes=sorted(matches, key=lambda row: row["fraction"]),
        )

    def training_metrics(self) -> dict:
        base = dict(source="training_metrics.jsonl", epochs=len(self.epochs))
        if not self.epochs:
            return {**base, "status": "No logged training epochs"}
        best = max(self.epochs, key=lambda e: (e["validation"]["map"], -e["validation"]["loss"]))
        first, last = self.epochs[0], self.epochs[-1]

        def delta(phase):
            return last[phase]["loss"] - first[phase]["loss"]

        divergent = [
            b["epoch"]
            for a, b in zip(self.epochs, self.epochs[1:])
            if b["train"]["loss"] < a["train"]["loss"]
            and b["validation"]["loss"] > a["validation"]["loss"]
        ]
        return dict(
            **base,
            best_epoch=best["epoch"],
            best_validation_map=best["validation"]["map"],
            train_loss_change=delta("train"),
            validation_loss_change=delta("validation"),
            divergent_epochs=divergent,
            interpretation="A one-epoch divergence is only a warning signal.",
        )
