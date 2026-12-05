import numpy as np

from seci_data.graph_gpu_model import (
    AFFECT_LABELS, MAX_ACTORS, RELATION_TYPES, _best_binary_threshold,
    build_graph_arrays, graph_text,
)


def _graph():
    return {
        "clip_id": "000000",
        "scene": [{"span": [0, 5], "description": "两个人在交谈", "confidence": "high"}],
        "characters": [
            {"character_id": "c1", "description": "左侧人物", "presence": [[0, 5]], "evidence": [],
             "affect": [{"span": [0, 5], "label": "joy", "intensity": 3,
                         "confidence": "high", "evidence": "微笑"}]},
            {"character_id": "c2", "description": "右侧人物", "presence": [[1, 5]], "evidence": [],
             "affect": [{"span": [1, 5], "label": "neutral", "intensity": 0,
                         "confidence": "medium", "evidence": "表情平静"}]},
        ],
        "speech_segments": [{"span": [1, 4], "speaker": "c1", "language": "zh",
                             "transcript": "你好", "confidence": "high"}],
        "relations": [{"span": [1, 4], "source": "c1", "target": "c2",
                       "type": "communication", "value": "说话", "confidence": "high",
                       "evidence": "面对对方说话"}],
        "uncertainties": [],
    }


def test_build_graph_arrays_preserves_slots_time_and_direction():
    graph = _graph()
    arrays = build_graph_arrays({"000000": graph}, np.ones((1, 4), dtype=np.float32), ["000000"])
    assert arrays["node_count"].tolist() == [2]
    assert arrays["presence"].shape == (1, MAX_ACTORS, 5)
    assert arrays["presence"][0, 1].tolist() == [0, 1, 1, 1, 1]
    assert arrays["affect"][0, 0, 0, AFFECT_LABELS.index("joy")] == 1
    assert arrays["intensity"][0, 0, 0] == 3
    assert arrays["relation"][0, 0, 1, 2, RELATION_TYPES.index("communication")] == 1
    assert arrays["relation"][0, 1, 0].sum() == 0
    assert arrays["speech"][0].tolist() == [0, 1, 1, 1, 0]


def test_graph_text_contains_graph_semantics():
    text = graph_text(_graph())
    for token in ("两个人在交谈", "joy", "你好", "communication", "面对对方说话"):
        assert token in text


def test_threshold_tuning_uses_validation_labels():
    probability = np.asarray([0.10, 0.20, 0.35, 0.40])
    truth = np.asarray([0, 0, 1, 1])
    assert _best_binary_threshold(probability, truth) == 0.25


def test_graph_reference_fingerprints_loaded_bytes_and_rejects_mismatch(tmp_path):
    import hashlib
    import json
    import pytest
    from seci_data.graph_gpu_model import load_graph_reference, load_graph_targets

    graph = _graph()
    path = tmp_path / "test.jsonl"
    row = json.dumps({"clip_id": "000000", "graph": graph}).encode() + b"\n\n"
    path.write_bytes(row)
    graphs, ref = load_graph_reference(path)
    assert graphs == load_graph_targets(path) == {"000000": graph}
    assert ref == {"clips": 1, "release": "custom", "path": str(path.resolve()),
                   "sha256": hashlib.sha256(row).hexdigest()}
    with pytest.raises(ValueError, match="expected graph reference v2"):
        load_graph_reference(path, "v2")
