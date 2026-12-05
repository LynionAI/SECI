"""Numerically explicit objectives and controls for closed-loop CogVideoX training."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .graph_gpu_model import MAX_ACTORS


def _alpha_view(alpha_cumprod: torch.Tensor | float, value: torch.Tensor) -> torch.Tensor:
    alpha = torch.as_tensor(alpha_cumprod, dtype=value.dtype, device=value.device)
    if alpha.ndim == 0:
        alpha = alpha.expand(value.shape[0])
    if alpha.ndim != 1 or alpha.shape[0] != value.shape[0]:
        raise ValueError(
            "alpha_cumprod must be scalar or contain one value per batch element"
        )
    if not bool(((alpha > 0.0) & (alpha <= 1.0)).all().item()):
        raise ValueError("alpha_cumprod must lie in (0, 1]")
    return alpha.reshape(alpha.shape[0], *([1] * (value.ndim - 1)))


def valid_training_timesteps(alpha_cumprod: torch.Tensor) -> torch.Tensor:
    """Return scheduler indices whose cumulative alpha is finite and strictly positive."""

    value = torch.as_tensor(alpha_cumprod)
    if value.ndim != 1 or value.numel() == 0:
        raise ValueError("alpha_cumprod must be a non-empty one-dimensional tensor")
    mask = torch.isfinite(value) & (value > 0.0) & (value <= 1.0)
    indices = torch.nonzero(mask, as_tuple=False).flatten()
    if indices.numel() == 0:
        raise ValueError("scheduler has no valid positive-alpha training timesteps")
    return indices


def diffusion_target(
    clean_latent: torch.Tensor,
    noise: torch.Tensor,
    alpha_cumprod: torch.Tensor | float,
    *,
    prediction_type: str,
) -> torch.Tensor:
    """Return the exact scheduler training target for epsilon or velocity prediction."""

    if clean_latent.shape != noise.shape:
        raise ValueError("clean latent and noise shapes must match")
    if prediction_type == "epsilon":
        return noise
    if prediction_type != "v_prediction":
        raise ValueError(f"unsupported prediction_type: {prediction_type!r}")
    alpha = _alpha_view(alpha_cumprod, clean_latent)
    return alpha.sqrt() * noise - (1.0 - alpha).sqrt() * clean_latent


def predict_clean_latent(
    noisy_latent: torch.Tensor,
    model_output: torch.Tensor,
    alpha_cumprod: torch.Tensor | float,
    *,
    prediction_type: str,
) -> torch.Tensor:
    """Recover x0 from a noisy latent and the model's scheduler-space output."""

    if noisy_latent.shape != model_output.shape:
        raise ValueError("noisy latent and model output shapes must match")
    alpha = _alpha_view(alpha_cumprod, noisy_latent)
    if prediction_type == "v_prediction":
        return alpha.sqrt() * noisy_latent - (1.0 - alpha).sqrt() * model_output
    if prediction_type == "epsilon":
        return (noisy_latent - (1.0 - alpha).sqrt() * model_output) / alpha.sqrt()
    raise ValueError(f"unsupported prediction_type: {prediction_type!r}")


def _soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    stopped = target.detach().to(device=logits.device, dtype=torch.float32)
    return -(stopped * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)


def _off_diagonal_mask(reference: torch.Tensor) -> torch.Tensor:
    diagonal = torch.eye(MAX_ACTORS, dtype=torch.bool, device=reference.device)
    return ~diagonal[None, :, :, None]


def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    weight = weight.detach().to(device=value.device, dtype=value.dtype)
    denominator = weight.sum().clamp_min(torch.finfo(value.dtype).eps)
    return (value * weight).sum() / denominator


def soft_graph_cycle_components(
    outputs: Mapping[str, torch.Tensor], targets: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Distill a stopped probabilistic NeuroSECI graph through the frozen critic."""

    required = {
        "node_count", "presence", "affect", "intensity", "edge", "relation", "speech"
    }
    missing_outputs = required - set(outputs)
    missing_targets = required - set(targets)
    if missing_outputs or missing_targets:
        raise ValueError(
            f"graph cycle fields missing: outputs={sorted(missing_outputs)}, "
            f"targets={sorted(missing_targets)}"
        )
    target = {
        name: targets[name].detach().to(device=outputs[name].device, dtype=torch.float32)
        for name in required
    }
    components: dict[str, torch.Tensor] = {}
    components["node_count"] = _soft_cross_entropy(
        outputs["node_count"], target["node_count"]
    ).mean()
    components["presence"] = F.binary_cross_entropy_with_logits(
        outputs["presence"].float(), target["presence"]
    )
    affect_loss = _soft_cross_entropy(outputs["affect"], target["affect"])
    components["affect"] = _weighted_mean(affect_loss, target["presence"])
    intensity_loss = F.smooth_l1_loss(
        outputs["intensity"].float().sigmoid(), target["intensity"], reduction="none"
    )
    components["intensity"] = _weighted_mean(intensity_loss, target["presence"])
    pair_mask = _off_diagonal_mask(target["edge"]).expand_as(target["edge"])
    edge_loss = F.binary_cross_entropy_with_logits(
        outputs["edge"].float(), target["edge"], reduction="none"
    )
    components["edge"] = edge_loss[pair_mask].mean()
    relation_loss = _soft_cross_entropy(outputs["relation"], target["relation"])
    relation_weight = target["edge"] * pair_mask.to(dtype=target["edge"].dtype)
    components["relation"] = _weighted_mean(relation_loss, relation_weight)
    components["speech"] = F.binary_cross_entropy_with_logits(
        outputs["speech"].float(), target["speech"]
    )
    return components


@dataclass(frozen=True, slots=True)
class ClosedLoopObjective:
    total: torch.Tensor
    components: Mapping[str, torch.Tensor]


def closed_loop_objective(
    *,
    model_output: torch.Tensor,
    diffusion_target_value: torch.Tensor,
    predicted_clean_latent: torch.Tensor,
    critic: nn.Module | None,
    graph_targets: Mapping[str, torch.Tensor] | None,
    cycle_weight: float,
    semantic_prediction: torch.Tensor | None = None,
    semantic_target: torch.Tensor | None = None,
    semantic_weight: float = 0.0,
    cross_subject_values: torch.Tensor | None = None,
    cross_subject_index_pairs: Sequence[tuple[int, int]] = (),
    cross_subject_weight: float = 0.0,
    regularized_parameters: Sequence[torch.Tensor] = (),
    regularization_weight: float = 0.0,
) -> ClosedLoopObjective:
    """Compute separately logged matched objectives for Full and No-cycle systems."""

    for name, weight in (
        ("cycle", cycle_weight),
        ("semantic", semantic_weight),
        ("cross_subject", cross_subject_weight),
        ("regularization", regularization_weight),
    ):
        if weight < 0:
            raise ValueError(f"{name} weight must be non-negative")
    diffusion = F.mse_loss(model_output.float(), diffusion_target_value.float())
    zero = diffusion.new_zeros(())
    components: dict[str, torch.Tensor] = {"diffusion": diffusion}

    if cycle_weight == 0.0:
        cycle = zero
    else:
        if critic is None or graph_targets is None:
            raise ValueError("positive cycle weight requires critic and graph targets")
        trainable = [name for name, value in critic.named_parameters() if value.requires_grad]
        if trainable:
            raise ValueError(f"cycle critic must be frozen: {trainable[:5]}")
        try:
            critic_parameter = next(critic.parameters())
        except StopIteration:
            critic_input = predicted_clean_latent
        else:
            critic_input = predicted_clean_latent.to(dtype=critic_parameter.dtype)
        critic_outputs = critic(critic_input)
        cycle_parts = soft_graph_cycle_components(critic_outputs, graph_targets)
        for name, value in cycle_parts.items():
            components[f"cycle_{name}"] = value
        cycle = sum(cycle_parts.values())
    components["cycle"] = cycle

    if semantic_weight == 0.0:
        semantic = zero
    else:
        if semantic_prediction is None or semantic_target is None:
            raise ValueError("positive semantic weight requires prediction and target")
        semantic = F.mse_loss(semantic_prediction.float(), semantic_target.detach().float())
    components["semantic"] = semantic

    if cross_subject_weight == 0.0 or not cross_subject_index_pairs:
        cross_subject = zero
    else:
        if cross_subject_values is None:
            raise ValueError("cross-subject pairs require cross_subject_values")
        pair_losses = [
            F.mse_loss(
                cross_subject_values[left].float(), cross_subject_values[right].float()
            )
            for left, right in cross_subject_index_pairs
        ]
        cross_subject = torch.stack(pair_losses).mean()
    components["cross_subject"] = cross_subject

    if regularization_weight == 0.0 or not regularized_parameters:
        regularization = zero
    else:
        regularization = torch.stack(
            [parameter.float().square().mean() for parameter in regularized_parameters]
        ).mean()
    components["regularization"] = regularization
    total = (
        diffusion
        + cycle_weight * cycle
        + semantic_weight * semantic
        + cross_subject_weight * cross_subject
        + regularization_weight * regularization
    )
    return ClosedLoopObjective(total=total, components=components)


def cross_subject_pairs(
    clip_ids: Sequence[str], subject_ids: Sequence[str]
) -> tuple[tuple[int, int], ...]:
    """Return stable adjacent within-clip pairs with linear batch complexity."""

    if len(clip_ids) != len(subject_ids):
        raise ValueError("clip_ids and subject_ids must have equal length")
    grouped: dict[str, list[int]] = {}
    for index, clip_id in enumerate(clip_ids):
        grouped.setdefault(str(clip_id), []).append(index)
    pairs: list[tuple[int, int]] = []
    for clip_id in sorted(grouped):
        indices = grouped[clip_id]
        for left, right in zip(indices, indices[1:]):
            if str(subject_ids[left]) != str(subject_ids[right]):
                pairs.append((left, right))
    return tuple(pairs)


def caption_training_payload(
    split: str, captions: Sequence[str] | None
) -> tuple[str, ...] | None:
    """Allow optional caption distillation on train only and fail closed elsewhere."""

    if split not in {"train", "validation", "test"}:
        raise ValueError(f"invalid split: {split!r}")
    if split != "train" and captions is not None:
        raise ValueError(f"captions are prohibited for {split} examples")
    if captions is None:
        return None
    return tuple(str(caption) for caption in captions)


def deterministic_one_subject_indices(
    clip_ids: Sequence[str], subject_ids: Sequence[str]
) -> tuple[int, ...]:
    """Choose one stable subject observation per clip for validation and inference."""

    if len(clip_ids) != len(subject_ids):
        raise ValueError("clip_ids and subject_ids must have equal length")
    grouped: dict[str, list[tuple[str, int]]] = {}
    for index, (clip_id, subject_id) in enumerate(zip(clip_ids, subject_ids)):
        grouped.setdefault(str(clip_id), []).append((str(subject_id), index))
    return tuple(min(grouped[clip_id])[1] for clip_id in sorted(grouped))


def validation_selection_score(
    metrics: Mapping[str, float], *, cycle_weight: float
) -> float:
    """Return the preregistered validation objective without consulting test data."""

    if cycle_weight < 0:
        raise ValueError("cycle_weight must be non-negative")
    if "diffusion" not in metrics:
        raise ValueError("validation metrics require diffusion")
    if cycle_weight > 0 and "cycle" not in metrics:
        raise ValueError("positive cycle_weight requires a validation cycle metric")
    score = float(metrics["diffusion"]) + cycle_weight * float(metrics.get("cycle", 0.0))
    if not math.isfinite(score):
        raise ValueError("validation selection score must be finite")
    return score


def validation_is_improvement(score: float, best_score: float | None) -> bool:
    """Use strict minimization so an equal later checkpoint cannot replace the first."""

    if not math.isfinite(score):
        raise ValueError("validation score must be finite")
    return best_score is None or score < best_score


def assert_resume_identity(
    expected: Mapping[str, Any], candidate: Mapping[str, Any]
) -> None:
    """Reject partial, stale, or differently scheduled training checkpoints."""

    fields = sorted(set(expected) | set(candidate))
    mismatched = [field for field in fields if expected.get(field) != candidate.get(field)]
    if mismatched:
        raise ValueError(f"resume identity mismatch: {', '.join(mismatched)}")
