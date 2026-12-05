from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from seci_data.graph_gpu_model import AFFECT_LABELS, MAX_ACTORS, RELATION_TYPES, TIME_BINS  # noqa: E402
from seci_data.latent_graph_critic import (  # noqa: E402
    LatentGraphCritic,
    build_frozen_critic_checkpoint,
    critic_loss,
    load_frozen_critic_checkpoint,
    zero_latent_diagnostics,
)


def _model() -> torch.nn.Module:
    torch.manual_seed(5)
    return LatentGraphCritic(
        latent_channels=16,
        hidden_dim=32,
        spatial_channels=16,
        temporal_layers=1,
        heads=4,
        relation_rank=12,
        dropout=0.0,
    )


def _targets(batch: int = 2) -> dict[str, torch.Tensor]:
    presence = torch.zeros(batch, MAX_ACTORS, TIME_BINS)
    presence[:, :2] = 1.0
    affect = torch.zeros(batch, MAX_ACTORS, TIME_BINS, len(AFFECT_LABELS))
    affect[:, 0, :, 1] = 1.0
    affect_mask = torch.zeros(batch, MAX_ACTORS, TIME_BINS, dtype=torch.bool)
    affect_mask[:, 0] = True
    relation = torch.zeros(
        batch, MAX_ACTORS, MAX_ACTORS, TIME_BINS, len(RELATION_TYPES)
    )
    relation[:, 0, 1, :, 2] = 1.0
    relation_mask = torch.zeros(
        batch, MAX_ACTORS, MAX_ACTORS, TIME_BINS, dtype=torch.bool
    )
    relation_mask[:, 0, 1] = True
    return {
        "node_count": torch.full((batch,), 2, dtype=torch.long),
        "presence": presence,
        "affect": affect,
        "affect_mask": affect_mask,
        "intensity": torch.full((batch, MAX_ACTORS, TIME_BINS), 0.6),
        "intensity_mask": affect_mask.clone(),
        "edge": relation.any(dim=-1).float(),
        "relation": relation,
        "relation_mask": relation_mask,
        "speech": torch.zeros(batch, TIME_BINS),
        "speech_mask": torch.ones(batch, TIME_BINS, dtype=torch.bool),
    }


def test_critic_output_axes_preserve_actors_direction_and_five_bins() -> None:
    model = _model().eval()
    output = model(torch.randn(2, 16, 13, 16, 24))
    assert output["node_count"].shape == (2, MAX_ACTORS + 1)
    assert output["presence"].shape == (2, MAX_ACTORS, TIME_BINS)
    assert output["affect"].shape == (2, MAX_ACTORS, TIME_BINS, len(AFFECT_LABELS))
    assert output["intensity"].shape == (2, MAX_ACTORS, TIME_BINS)
    assert output["edge"].shape == (2, MAX_ACTORS, MAX_ACTORS, TIME_BINS)
    assert output["relation"].shape == (
        2, MAX_ACTORS, MAX_ACTORS, TIME_BINS, len(RELATION_TYPES)
    )
    assert output["speech"].shape == (2, TIME_BINS)
    assert not torch.allclose(output["relation"][:, 0, 1], output["relation"][:, 1, 0])


def test_critic_loss_masks_unsupported_affect_and_relation_labels() -> None:
    model = _model().eval()
    output = model(torch.randn(2, 16, 13, 16, 24))
    targets = _targets()
    base = critic_loss(output, targets)

    changed = {key: value.clone() for key, value in targets.items()}
    changed["affect"][:, 5, :, 0] = 1.0
    changed["relation"][:, 4, 5, :, 0] = 1.0
    masked = critic_loss(output, changed)
    torch.testing.assert_close(base.total, masked.total)
    assert set(base.components) == {
        "node_count", "presence", "affect", "intensity", "edge", "relation", "speech"
    }
    assert all(torch.isfinite(value) for value in base.components.values())


def test_empty_optional_masks_have_finite_zero_components() -> None:
    output = _model()(torch.randn(1, 16, 13, 8, 8))
    targets = _targets(batch=1)
    for key in ("affect_mask", "intensity_mask", "relation_mask", "speech_mask"):
        targets[key].zero_()
    loss = critic_loss(output, targets)
    assert loss.components["affect"].item() == 0.0
    assert loss.components["intensity"].item() == 0.0
    assert loss.components["relation"].item() == 0.0
    assert loss.components["speech"].item() == 0.0
    assert torch.isfinite(loss.total)


def test_zero_latent_diagnostics_are_finite_and_report_zero_input() -> None:
    diagnostics = zero_latent_diagnostics(
        _model().eval(), latent_shape=(16, 13, 8, 8), batch_size=2, device="cpu"
    )
    assert diagnostics["input_abs_mean"] == 0.0
    assert diagnostics["finite"] is True
    assert diagnostics["prediction_abs_mean"] > 0.0


def test_checkpoint_requires_split_and_vae_identity_and_loads_frozen() -> None:
    model = _model()
    checkpoint = build_frozen_critic_checkpoint(
        model,
        split_contract_sha256="a" * 64,
        vae_snapshot_sha256="b" * 64,
        validation_metrics={"relation_macro_f1": 0.2, "affect_top1_macro_f1": 0.3},
        prior_metrics={"relation_macro_f1": 0.1, "affect_top1_macro_f1": 0.2},
        architecture=model.architecture_config,
    )
    restored = load_frozen_critic_checkpoint(
        checkpoint,
        expected_split_contract_sha256="a" * 64,
        expected_vae_snapshot_sha256="b" * 64,
    )
    assert not restored.training
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    with pytest.raises(ValueError, match="split contract"):
        load_frozen_critic_checkpoint(
            checkpoint,
            expected_split_contract_sha256="c" * 64,
            expected_vae_snapshot_sha256="b" * 64,
        )


def test_checkpoint_refuses_to_freeze_a_critic_that_does_not_beat_priors() -> None:
    model = _model()
    with pytest.raises(ValueError, match="must beat validation priors"):
        build_frozen_critic_checkpoint(
            model,
            split_contract_sha256="a" * 64,
            vae_snapshot_sha256="b" * 64,
            validation_metrics={"relation_macro_f1": 0.1, "affect_top1_macro_f1": 0.3},
            prior_metrics={"relation_macro_f1": 0.1, "affect_top1_macro_f1": 0.2},
            architecture=model.architecture_config,
        )
