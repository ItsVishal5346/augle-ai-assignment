"""Semantic records, masked mean sentence embeddings and persistent cosine retrieval."""

import hashlib
import json
from pathlib import Path

import faiss
import numpy as np

from common import digest, read, write


def documents(data):
    docs = []

    def add(source, kind, body, **keys):
        ref = source + "#" + kind + "".join(f"/{v}" for v in keys.values())
        topic = {
            "annotation": "Detected robotic arm bounding box, pixel area and confidence",
            "categories": "Class distribution and annotation counts",
            "train": "Training loss and optimization",
            "validation": "Validation performance, loss, precision, recall and mean average precision",
            "bbox_area": "Bounding box size statistics, smallest and largest box areas",
        }.get(kind, kind)
        docs.append(
            dict(
                ref=ref,
                source=source,
                record_type=kind,
                **keys,
                text=f"{topic} " + json.dumps(body, ensure_ascii=False, sort_keys=True),
            )
        )

    coco, source = data.coco, data.coco_path.name
    images = {
        i["id"]: i
        for i in coco.get("images", [])
        if isinstance(i, dict) and type(i.get("id")) is int
    }
    names = {
        c["id"]: c.get("name")
        for c in coco.get("categories", [])
        if isinstance(c, dict) and type(c.get("id")) is int
    }
    for idx, img in images.items():
        add(
            source,
            "image",
            {k: img.get(k) for k in ("file_name", "width", "height", "scene")},
            image_id=idx,
        )
    for a in coco.get("annotations", []):
        if not isinstance(a, dict):
            continue
        img = images.get(a.get("image_id"), {}) if type(a.get("image_id")) is int else {}
        category = names.get(a.get("category_id")) if type(a.get("category_id")) is int else None
        add(
            source,
            "annotation",
            dict(
                **{k: a.get(k) for k in ("bbox", "area", "score")},
                category=category,
                image=img.get("file_name"),
                width=img.get("width"),
                height=img.get("height"),
            ),
            annotation_id=a.get("id"),
            image_id=a.get("image_id"),
            category_id=a.get("category_id"),
        )
    for epoch in data.epochs:
        add(
            "training_metrics.jsonl",
            "schedule",
            {k: epoch.get(k) for k in ("lr", "seconds")},
            epoch=epoch["epoch"],
        )
        for phase in ("train", "validation"):
            add("training_metrics.jsonl", phase, epoch[phase], epoch=epoch["epoch"])
    for path in (
        data.coco_path.with_name("summary.json"),
        data.coco_path.with_name("validation.json"),
        data.logdir / "training_config.json",
        data.logdir / "test_metrics.json",
        data.logdir / "operating_point.json",
    ):
        if path.exists():
            for key, value in read(path).items():
                if isinstance(value, list) and len(value) > 12:
                    for i in range(0, len(value), 12):
                        add(path.name, key, value[i : i + 12], offset=i)
                else:
                    add(path.name, key, value)
    if not docs:
        add(source, "dataset", {"description": "Empty dataset"})
    return docs


class Embedder:
    def __init__(self, settings: dict):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from common import ROOT

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        cached = ROOT / ".cache" / settings["revision"]
        local = (cached / "model.safetensors").is_file()
        source = str(cached) if local else settings["model"]
        options = {"local_files_only": True} if local else {"revision": settings["revision"]}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.model = AutoModel.from_pretrained(source, **options).eval()

    def __call__(self, texts):
        import torch

        batches = []
        with torch.inference_mode():
            for i in range(0, len(texts), 32):
                inputs = self.tokenizer(
                    texts[i : i + 32],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                states = self.model(**inputs).last_hidden_state
                mask = inputs.attention_mask.unsqueeze(-1)
                batches.append(((states * mask).sum(1) / mask.sum(1).clamp_min(1)).numpy())
        return np.ascontiguousarray(np.vstack(batches), dtype=np.float32)


class Store:
    def __init__(self, docs, embed, directory: Path, revision: str):
        self.docs, self.embed = docs, embed
        key = digest([revision, docs])
        directory.mkdir(parents=True, exist_ok=True)
        path, meta = directory / "records.faiss", directory / "records.json"
        if path.exists() and meta.exists():
            previous = read(meta)
            if (
                previous["key"] == key
                and hashlib.sha256(path.read_bytes()).hexdigest() == previous["sha256"]
            ):
                self.index = faiss.read_index(str(path))
                return
        vectors = embed([doc["ref"] + " " + doc["text"] for doc in docs])
        faiss.normalize_L2(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        temporary = path.with_suffix(".tmp")
        faiss.write_index(self.index, str(temporary))
        temporary.replace(path)
        write(
            meta,
            dict(key=key, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), documents=docs),
        )

    def search(self, question: str, top_k: int):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query = self.embed([question])
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, min(top_k, len(self.docs)))
        return [
            dict(**self.docs[int(i)], similarity=float(s)) for i, s in zip(indices[0], scores[0])
        ]
