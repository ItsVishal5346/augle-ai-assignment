import json

import numpy as np
import pytest

from audit_tools import AuditData
from llm_auditor import ask, grounded_numbers
from retrieval import Store, documents


def test_exact_tools(sample):
    data, path, raw = sample
    audit = AuditData(path, raw)
    small = audit.call("find_small_bounding_boxes", {"relative_threshold": 0.03})
    assert small["matches"] == 1 and small["boxes"][0]["area_px2"] == 64
    assert audit.call("dataset_summary", {})["empty_images"] == 5
    assert audit.call("analyze_class_imbalance", {})["applicable"] is False
    assert audit.call("analyze_training_metrics", {})["epochs"] == 0
    assert audit.call("validate_annotations", {})["valid"]
    data["annotations"][0]["area"] = 0
    path.write_text(json.dumps(data))
    assert AuditData(path, raw).call("validate_annotations", {})["issues"][0]["annotation_id"] == 1
    for tool, args in [
        ("exec", {}),
        ("find_small_bounding_boxes", {"relative_threshold": True}),
        ("dataset_summary", {"path": "/"}),
        ("find_small_bounding_boxes", {"absolute_threshold": -1}),
    ]:
        with pytest.raises(ValueError):
            audit.call(tool, args)


def test_training_analysis(sample):
    _, path, raw = sample
    rows = [
        dict(epoch=i, train={"loss": 3 - i}, validation={"loss": 1 + i, "map": 0.1 * i})
        for i in (1, 2)
    ]
    (raw / "training_metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
    stats = AuditData(path, raw).call("analyze_training_metrics", {})
    assert stats["best_epoch"] == 2 and stats["divergent_epochs"] == [2]
    assert stats["train_loss_change"] == -1


def test_vector_store_persistence_and_tool_protocol(sample):
    _, path, raw = sample
    audit = AuditData(path, raw)
    docs = documents(audit)

    def embeddings(texts):
        return np.asarray(
            [[float("annotation" in t), float("annotation" not in t)] for t in texts],
            dtype=np.float32,
        )

    store = Store(docs, embeddings, raw / "index", "test-encoder")
    loaded = Store(docs, embeddings, raw / "index", "test-encoder")
    assert loaded.search("annotation", 1)[0]["record_type"] == "annotation"
    replies = iter(
        [
            dict(
                role="assistant",
                content="",
                tool_calls=[dict(function=dict(name="dataset_summary", arguments={}))],
            ),
            dict(role="assistant", content="There are 6 images according to instances.json."),
        ]
    )

    def chat(messages, tools):
        if len(messages) > 2:
            assert messages[-1]["role"] == "tool"
            assert json.loads(messages[-1]["content"])["images"] == 6
        assert len(tools) == (5 if len(messages) == 2 else 0)
        return next(replies)

    trace = ask("Count images", audit, store, 1, chat)
    assert trace["calls"][0]["output"]["images"] == 6 and trace["sources"]
    assert grounded_numbers("2.1%", '{"fraction":0.0208}')
    assert not grounded_numbers("There are 999 images.", "six images")
