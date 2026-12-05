import numpy as np
import torch

from seci_data.graph_transformer_model import (
    balanced_validation_score,
    balanced_grouped_batch_indices,
    consensus_view,
    cross_subject_graph_consistency,
    grouped_batch_indices,
    input_dependence_loss,
    restore_prediction_order,
    worst_modality_dependence_loss,
)


def test_grouped_batches_keep_viewers_together():
    metadata = [
        {"video_id": "000000"}, {"video_id": "000001"},
        {"video_id": "000000"}, {"video_id": "000001"},
    ]
    batches = grouped_batch_indices(np.arange(4), metadata, 3, False)
    assert batches == [[0, 2], [1, 3]]


def test_restore_prediction_order_matches_requested_indices():
    grouped = {"score": np.asarray([[10], [30], [20], [40]])}
    restored = restore_prediction_order(
        grouped, produced_indices=np.asarray([0, 2, 1, 3]),
        requested_indices=np.asarray([0, 1, 2, 3]),
    )
    assert restored["score"].reshape(-1).tolist() == [10, 20, 30, 40]


def test_consensus_view_averages_subject_predictions():
    output = {"semantic": np.asarray([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0]])}
    target = {"node_count": np.asarray([1, 1, 2])}
    averaged, unique_target, ids = consensus_view(
        output, target, ["000000", "000000", "000001"]
    )
    assert ids == ["000000", "000001"]
    assert averaged["semantic"].tolist() == [[2.0, 0.0], [0.0, 2.0]]
    assert unique_target["node_count"].tolist() == [1, 2]


def _consistency_outputs(offset=0.0):
    return {
        "node_count": torch.tensor([[1.0, 0.0], [1.0 + offset, -offset]]),
        "presence": torch.zeros(2, 1, 1),
        "affect": torch.zeros(2, 1, 1, 2),
        "edge": torch.zeros(2, 1, 1, 1),
        "relation": torch.zeros(2, 1, 1, 1, 2),
        "speech": torch.zeros(2, 1),
    }


def test_graph_consistency_is_zero_for_matching_viewers():
    loss = cross_subject_graph_consistency(
        _consistency_outputs(), torch.tensor([3, 3])
    )
    assert float(loss) == 0.0


def test_graph_consistency_penalizes_disagreeing_viewers():
    loss = cross_subject_graph_consistency(
        _consistency_outputs(offset=2.0), torch.tensor([3, 3])
    )
    assert float(loss) > 0.0


def test_balanced_sampling_preserves_groups_and_upsamples_rare_clip():
    count = 100
    metadata = [{"video_id": f"{index:06d}"} for index in range(count)]
    affect = np.zeros((count, 6, 5, 14), dtype=bool)
    relation = np.zeros((count, 6, 6, 5, 9), dtype=bool)
    affect[:, 0, 0, 0] = True
    affect[-1, 0, 0, 1] = True
    batches = balanced_grouped_batch_indices(
        np.arange(count), metadata, 200, np.arange(count),
        {"affect": affect, "relation": relation}, seed=7, power=0.5, cap=4.0,
    )
    sampled = [index for batch in batches for index in batch]
    assert len(sampled) == count
    assert sampled.count(count - 1) > 1
    assert sampled == [
        index for batch in balanced_grouped_batch_indices(
            np.arange(count), metadata, 200, np.arange(count),
            {"affect": affect, "relation": relation}, seed=7,
            power=0.5, cap=4.0,
        ) for index in batch
    ]


def _dependence_fixture(correct_gain=0.0):
    target = {
        "node_count": torch.tensor([1]),
        "presence": torch.ones(1, 6, 5),
        "affect_mask": torch.zeros(1, 6, 5),
        "affect": torch.zeros(1, 6, 5, 14),
        "relation": torch.zeros(1, 6, 6, 5, 9),
    }
    target["affect_mask"][0, 0, 0] = 1
    target["affect"][0, 0, 0, 2] = 1
    target["relation"][0, 0, 1, 0, 3] = 1
    zero = {
        "node_count": torch.zeros(1, 7),
        "affect": torch.zeros(1, 6, 5, 14),
        "edge": torch.zeros(1, 6, 6, 5),
        "relation": torch.zeros(1, 6, 6, 5, 9),
    }
    actual = {key: value.clone() for key, value in zero.items()}
    actual["node_count"][0, 1] += correct_gain
    actual["affect"][0, 0, 0, 2] += correct_gain
    actual["relation"][0, 0, 1, 0, 3] += correct_gain
    return actual, zero, target


def test_input_dependence_rewards_correct_evidence_gain():
    flat = input_dependence_loss(*_dependence_fixture(0.0))
    improved = input_dependence_loss(*_dependence_fixture(1.0))
    assert improved < flat


def test_worst_modality_dependence_penalizes_an_ignored_modality():
    actual, _, target = _dependence_fixture(1.0)
    ignored = {key: value.clone() for key, value in actual.items()}
    useful, _, _ = _dependence_fixture(0.4)
    loss = worst_modality_dependence_loss(
        actual, [ignored, useful], target, margin=0.1
    )
    ignored_loss = input_dependence_loss(actual, ignored, target, margin=0.1)
    assert torch.allclose(loss, ignored_loss)


def test_balanced_validation_score_rewards_correct_categories():
    actual, _, target = _dependence_fixture(4.0)
    target_np = {
        key: value.numpy() for key, value in target.items()
        if key in {"affect", "affect_mask", "presence", "relation"}
    }
    correct = {key: actual[key].numpy() for key in ("affect", "edge", "relation")}
    wrong = {key: np.zeros_like(value) for key, value in correct.items()}
    wrong["affect"][0, 0, 0, 0] = 4
    wrong["relation"][0, 0, 1, 0, 0] = 4
    assert balanced_validation_score(correct, target_np)[0] > balanced_validation_score(wrong, target_np)[0]
