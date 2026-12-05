from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from seci_data.generation_adapter import (  # noqa: E402
    BrainSemanticAdapter,
    NeuroSECIConditioner,
    ProbabilisticGraphAdapter,
    condition_dropout_mask,
)
from seci_data.graph_gpu_model import AFFECT_LABELS, MAX_ACTORS, RELATION_TYPES, TIME_BINS  # noqa: E402


def _posterior(batch: int = 2) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(19)
    node_count = torch.softmax(torch.randn(batch, MAX_ACTORS + 1, generator=generator), dim=-1)
    presence = torch.rand(batch, MAX_ACTORS, TIME_BINS, generator=generator)
    affect = torch.softmax(
        torch.randn(batch, MAX_ACTORS, TIME_BINS, len(AFFECT_LABELS), generator=generator),
        dim=-1,
    )
    intensity = torch.rand(batch, MAX_ACTORS, TIME_BINS, generator=generator)
    edge = torch.rand(batch, MAX_ACTORS, MAX_ACTORS, TIME_BINS, generator=generator)
    relation = torch.softmax(
        torch.randn(
            batch, MAX_ACTORS, MAX_ACTORS, TIME_BINS, len(RELATION_TYPES),
            generator=generator,
        ),
        dim=-1,
    )
    speech = torch.rand(batch, TIME_BINS, generator=generator)
    reliability = torch.softmax(torch.randn(batch, 2, generator=generator), dim=-1)
    return {
        "node_count": node_count,
        "presence": presence,
        "affect": affect,
        "intensity": intensity,
        "edge": edge,
        "relation": relation,
        "speech": speech,
        "modality_reliability": reliability,
    }


def _permute_actors(posterior: dict[str, torch.Tensor], permutation: torch.Tensor):
    result = {key: value.clone() for key, value in posterior.items()}
    for key in ("presence", "affect", "intensity"):
        result[key] = result[key][:, permutation]
    for key in ("edge", "relation"):
        result[key] = result[key][:, permutation][:, :, permutation]
    return result


def test_conditioner_produces_cogvideox_width_tokens_and_masks() -> None:
    conditioner = NeuroSECIConditioner(
        brain_dim=16,
        conditioning_dim=64,
        internal_dim=32,
        brain_token_count=4,
        heads=4,
        layers=1,
        max_sequence_length=226,
    ).eval()
    output = conditioner(torch.randn(2, 16), _posterior())
    expected_pairs = MAX_ACTORS * (MAX_ACTORS - 1) * TIME_BINS
    expected_tokens = 4 + MAX_ACTORS * TIME_BINS + expected_pairs
    assert output.embeddings.shape == (2, expected_tokens, 64)
    assert output.attention_mask.shape == (2, expected_tokens)
    assert output.attention_mask.dtype == torch.bool
    assert output.attention_mask.all()
    assert output.token_type_ids.tolist() == (
        [0] * 4 + [1] * (MAX_ACTORS * TIME_BINS) + [2] * expected_pairs
    )


def test_graph_adapter_keeps_directed_source_and_target_distinct() -> None:
    torch.manual_seed(3)
    adapter = ProbabilisticGraphAdapter(
        conditioning_dim=48, internal_dim=24, heads=4, layers=1
    ).eval()
    posterior = _posterior(batch=1)
    posterior["presence"].zero_()
    posterior["presence"][:, 0] = 1.0
    output = adapter(posterior)
    assert not torch.allclose(output.pair_tokens[:, 0, 1], output.pair_tokens[:, 1, 0])
    assert not output.pair_mask[:, 0, 0].any()
    assert output.pair_mask[:, 0, 1].all()


def test_graph_adapter_propagates_distributional_uncertainty() -> None:
    torch.manual_seed(7)
    adapter = ProbabilisticGraphAdapter(
        conditioning_dim=48, internal_dim=24, heads=4, layers=1
    ).eval()
    confident = _posterior(batch=1)
    uncertain = {key: value.clone() for key, value in confident.items()}
    confident["affect"][:, 0, 0].zero_()
    confident["affect"][:, 0, 0, 0] = 1.0
    uncertain["affect"][:, 0, 0].fill_(1.0 / len(AFFECT_LABELS))
    left = adapter(confident).actor_tokens[:, 0, 0]
    right = adapter(uncertain).actor_tokens[:, 0, 0]
    assert not torch.allclose(left, right)


def test_graph_adapter_is_actor_permutation_equivariant() -> None:
    torch.manual_seed(11)
    adapter = ProbabilisticGraphAdapter(
        conditioning_dim=32, internal_dim=24, heads=4, layers=1, dropout=0.0
    ).eval()
    posterior = _posterior(batch=1)
    permutation = torch.tensor([2, 0, 1, 5, 3, 4])
    original = adapter(posterior)
    permuted = adapter(_permute_actors(posterior, permutation))
    torch.testing.assert_close(permuted.actor_tokens, original.actor_tokens[:, permutation])
    torch.testing.assert_close(
        permuted.pair_tokens,
        original.pair_tokens[:, permutation][:, :, permutation],
    )


def test_condition_dropout_is_seeded_and_boundary_safe() -> None:
    assert not condition_dropout_mask(8, 0.0, seed=1).any()
    assert condition_dropout_mask(8, 1.0, seed=1).all()
    first = condition_dropout_mask(32, 0.5, seed=17)
    second = condition_dropout_mask(32, 0.5, seed=17)
    different = condition_dropout_mask(32, 0.5, seed=18)
    assert torch.equal(first, second)
    assert not torch.equal(first, different)
    with pytest.raises(ValueError, match="dropout_probability"):
        condition_dropout_mask(8, 1.1, seed=1)


def test_gradients_reach_every_adapter_parameter_and_not_frozen_inputs() -> None:
    torch.manual_seed(23)
    conditioner = NeuroSECIConditioner(
        brain_dim=16,
        conditioning_dim=32,
        internal_dim=24,
        brain_token_count=4,
        heads=4,
        layers=1,
        max_sequence_length=226,
    )
    upstream = torch.nn.Linear(5, 16)
    upstream.requires_grad_(False)
    brain = upstream(torch.randn(2, 5))
    output = conditioner(
        brain,
        _posterior(),
        drop_mask=torch.tensor([False, True]),
    )
    output.embeddings.square().mean().backward()
    missing = [name for name, parameter in conditioner.named_parameters() if parameter.grad is None]
    assert not missing
    assert all(parameter.grad is None for parameter in upstream.parameters())


def test_inference_interface_rejects_caption_fields() -> None:
    conditioner = NeuroSECIConditioner(
        brain_dim=16,
        conditioning_dim=32,
        internal_dim=24,
        brain_token_count=4,
        heads=4,
        layers=1,
        max_sequence_length=226,
    )
    with pytest.raises(ValueError, match="caption inputs are prohibited"):
        conditioner(
            torch.randn(2, 16),
            _posterior(),
            caption_embedding=torch.randn(2, 8, 32),
        )
