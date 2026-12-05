from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from seci_data.cogvideox_conditioning import (  # noqa: E402
    DEFAULT_JOINT_ATTENTION_LORA_TARGETS,
    assert_diffusers_compatibility,
    assert_matched_trainable_budgets,
    attach_matched_cross_attention_lora,
    condition_forward_inputs,
    freeze_base_weights,
    prepare_cogvideox_rotary_embeddings,
    trainable_parameter_manifest,
)
from seci_data.generation_adapter import ConditionTokens  # noqa: E402


class FakeAttention(nn.Module):
    def __init__(self, width: int = 16) -> None:
        super().__init__()
        self.to_q = nn.Linear(width, width, bias=False)
        self.to_k = nn.Linear(width, width, bias=False)
        self.to_v = nn.Linear(width, width, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(width, width, bias=False), nn.Dropout(0.0)])


class FakeBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn1 = FakeAttention()
        self.ff = nn.Linear(16, 16)


class FakeCogVideoXTransformer(nn.Module):
    def __init__(self, blocks: int = 2) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList([FakeBlock() for _ in range(blocks)])
        self.proj_out = nn.Linear(16, 16)

    def forward(self, value):
        return self.proj_out(value)


def _condition_tokens(mask_value: bool = True) -> ConditionTokens:
    return ConditionTokens(
        embeddings=torch.randn(2, 12, 16),
        attention_mask=torch.full((2, 12), mask_value, dtype=torch.bool),
        token_type_ids=torch.tensor([0] * 4 + [1] * 4 + [2] * 4),
        drop_mask=torch.tensor([False, True]),
    )


def test_freeze_base_and_attach_only_exact_joint_attention_lora_targets() -> None:
    model = FakeCogVideoXTransformer()
    freeze_base_weights(model)
    assert all(not parameter.requires_grad for parameter in model.parameters())
    attach_matched_cross_attention_lora(model, rank=4, alpha=8)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert trainable
    assert all("lora_" in name for name in trainable)
    assert not any("ff" in name or "proj_out" in name for name in trainable)
    for block_index in range(2):
        for target in DEFAULT_JOINT_ATTENTION_LORA_TARGETS:
            prefix = f"transformer_blocks.{block_index}.attn1.{target}"
            assert any(name.startswith(prefix) for name in trainable), prefix


def test_full_and_no_cycle_have_exactly_matched_trainable_budgets() -> None:
    full = FakeCogVideoXTransformer()
    no_cycle = deepcopy(full)
    for model in (full, no_cycle):
        freeze_base_weights(model)
        attach_matched_cross_attention_lora(model, rank=2, alpha=4)
    full_manifest = trainable_parameter_manifest(full)
    no_cycle_manifest = trainable_parameter_manifest(no_cycle)
    assert_matched_trainable_budgets(full_manifest, no_cycle_manifest)
    assert full_manifest["trainable_parameters"] == no_cycle_manifest["trainable_parameters"]

    no_cycle.extra = nn.Parameter(torch.zeros(1))
    with pytest.raises(ValueError, match="trainable parameter budgets differ"):
        assert_matched_trainable_budgets(
            full_manifest, trainable_parameter_manifest(no_cycle)
        )


def test_condition_forward_inputs_inject_embeddings_without_text_encoder() -> None:
    tokens = _condition_tokens()
    inputs = condition_forward_inputs(tokens, expected_width=16)
    assert set(inputs) == {"encoder_hidden_states"}
    assert inputs["encoder_hidden_states"] is tokens.embeddings
    assert not any("prompt" in key or "text" in key for key in inputs)


def test_condition_forward_inputs_zero_pads_fixed_cogvideox_text_length() -> None:
    tokens = _condition_tokens()
    inputs = condition_forward_inputs(tokens, expected_width=16, expected_length=20)
    assert inputs["encoder_hidden_states"].shape == (2, 20, 16)
    torch.testing.assert_close(inputs["encoder_hidden_states"][:, :12], tokens.embeddings)
    assert not inputs["encoder_hidden_states"][:, 12:].any()
    with pytest.raises(ValueError, match="sequence length"):
        condition_forward_inputs(tokens, expected_width=16, expected_length=8)


def test_condition_forward_inputs_reject_padding_and_wrong_width() -> None:
    with pytest.raises(ValueError, match="masked condition tokens"):
        condition_forward_inputs(_condition_tokens(mask_value=False), expected_width=16)
    with pytest.raises(ValueError, match="conditioning width"):
        condition_forward_inputs(_condition_tokens(), expected_width=32)


def test_diffusers_version_gate_fails_closed() -> None:
    assert_diffusers_compatibility("0.35.2")
    with pytest.raises(RuntimeError, match="unsupported Diffusers version"):
        assert_diffusers_compatibility("0.30.0")
    with pytest.raises(RuntimeError, match="unsupported Diffusers version"):
        assert_diffusers_compatibility("0.36.0")


def test_rotary_embeddings_follow_5b_latent_grid_and_2b_disables_them() -> None:
    transformer = SimpleNamespace(
        config=SimpleNamespace(
            use_rotary_positional_embeddings=False,
            patch_size=2,
            patch_size_t=None,
            sample_height=60,
            sample_width=90,
            attention_head_dim=64,
        )
    )
    assert prepare_cogvideox_rotary_embeddings(
        transformer,
        latent_frames=13,
        latent_height=60,
        latent_width=90,
        device=torch.device("cpu"),
    ) is None
    transformer.config.use_rotary_positional_embeddings = True
    cosine, sine = prepare_cogvideox_rotary_embeddings(
        transformer,
        latent_frames=13,
        latent_height=60,
        latent_width=90,
        device=torch.device("cpu"),
    )
    assert cosine.shape == sine.shape
    assert cosine.shape[0] == 13 * 30 * 45
