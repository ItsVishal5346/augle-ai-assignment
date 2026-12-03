"""Shared project paths, configuration and crash-safe file output."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MANIFEST = DATA / "manifest.json"
COCO = DATA / "annotations" / "instances.json"
LOGS = ROOT / "logs"
OUTPUT = ROOT / "outputs"


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def config(path: Path | None = None) -> dict:
    # JSON is a subset of YAML 1.2.
    return read(path or ROOT / "config.yaml")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf-8"
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        tmp = Path(handle.name)
    os.replace(tmp, path)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def device_for(name: str):
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)
