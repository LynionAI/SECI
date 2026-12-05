"""Frozen temporal graph critic for clean CogVideoX video latents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .graph_gpu_model import AFFECT_LABELS, MAX_ACTORS, RELATION_TYPES, TIME_BINS


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class LatentGraphCritic(nn.Module):
    """Predict a five-bin SECI graph from a clean VAE latent video."""

    def __init__(
        self,
        latent_channels: int = 16,
        hidden_dim: int = 256,
        spatial_channels: int = 96,
        temporal_layers: int = 3,
        heads: int = 8,
        relation_rank: int = 96,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if min(
            latent_channels, hidden_dim, spatial_channels, temporal_layers, heads, relation_rank
        ) <= 0:
            raise ValueError("critic dimensions must be positive")
        self.architecture_config = {
            "latent_channels": latent_channels,
            "hidden_dim": hidden_dim,
            "spatial_channels": spatial_channels,
            "temporal_layers": temporal_layers,
            "heads": heads,
            "relation_rank": relation_rank,
            "dropout": dropout,
        }
        groups = min(8, spatial_channels)
        hidden_groups = min(8, hidden_dim)
        self.spatial = nn.Sequential(
            nn.Conv3d(latent_channels, spatial_channels, 3, padding=1),
            nn.GroupNorm(groups, spatial_channels),
            nn.SiLU(),
            nn.Conv3d(
                spatial_channels, hidden_dim, 3, stride=(1, 2, 2), padding=1
            ),
            nn.GroupNorm(hidden_groups, hidden_dim),
            nn.SiLU(),
            nn.Conv3d(hidden_dim, hidden_dim, 3, stride=(1, 2, 2), padding=1),
            nn.GroupNorm(hidden_groups, hidden_dim),
            nn.SiLU(),
        )
        self.temporal_position = nn.Parameter(torch.randn(1, 64, hidden_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            hidden_dim,
            heads,
            hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(
            layer, temporal_layers, norm=nn.LayerNorm(hidden_dim)
        )
        self.actor_queries = nn.Parameter(torch.randn(1, MAX_ACTORS, hidden_dim) * 0.02)
        self.actor_time = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU()
        )
        self.node_count = nn.Linear(hidden_dim, MAX_ACTORS + 1)
        self.presence = nn.Linear(hidden_dim, 1)
        self.affect = nn.Linear(hidden_dim, len(AFFECT_LABELS))
        self.intensity = nn.Linear(hidden_dim, 1)
        self.speech = nn.Linear(hidden_dim, 1)
        self.relation_source = nn.Linear(hidden_dim, relation_rank)
        self.relation_target = nn.Linear(hidden_dim, relation_rank)
        self.edge = nn.Linear(relation_rank, 1)
        self.relation = nn.Linear(relation_rank, len(RELATION_TYPES))

    def forward(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        if latent.ndim != 5 or latent.shape[1] != self.architecture_config["latent_channels"]:
            raise ValueError(
                f"latent must have shape (batch, {self.architecture_config['latent_channels']}, "
                f"time, height, width), found {tuple(latent.shape)}"
            )
        value = self.spatial(latent).mean(dim=(-1, -2)).transpose(1, 2)
        if value.shape[1] > self.temporal_position.shape[1]:
            raise ValueError("latent temporal length exceeds critic position capacity")
        value = self.temporal(value + self.temporal_position[:, : value.shape[1]])
        global_value = value.mean(dim=1)
        time_value = F.interpolate(
            value.transpose(1, 2), size=TIME_BINS, mode="linear", align_corners=True
        ).transpose(1, 2)
        actor = self.actor_queries.expand(latent.shape[0], -1, -1)
        actor_time = self.actor_time(actor[:, :, None, :] + time_value[:, None, :, :])
        source = self.relation_source(actor_time)
        target = self.relation_target(actor_time)
        pair = torch.tanh(source[:, :, None, :, :] + target[:, None, :, :, :])
        return {
            "node_count": self.node_count(global_value),
            "presence": self.presence(actor_time).squeeze(-1),
            "affect": self.affect(actor_time),
            "intensity": self.intensity(actor_time).squeeze(-1),
            "edge": self.edge(pair).squeeze(-1),
            "relation": self.relation(pair),
            "speech": self.speech(time_value).squeeze(-1),
            "latent_embedding": F.normalize(global_value, dim=-1),
        }


@dataclass(frozen=True, slots=True)
class CriticLoss:
    total: torch.Tensor
    components: Mapping[str, torch.Tensor]


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=torch.bool, device=value.device)
    if not mask.any():
        return value.sum() * 0.0
    return value[mask].mean()


def critic_loss(
    outputs: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    *,
    weights: Mapping[str, float] | None = None,
) -> CriticLoss:
    """Compute factorized graph losses with explicit support masks."""

    required_outputs = {"node_count", "presence", "affect", "intensity", "edge", "relation", "speech"}
    required_targets = {
        "node_count", "presence", "affect", "affect_mask", "intensity", "intensity_mask",
        "edge", "relation", "relation_mask", "speech", "speech_mask",
    }
    if missing := required_outputs - set(outputs):
        raise ValueError(f"critic outputs missing: {sorted(missing)}")
    if missing := required_targets - set(targets):
        raise ValueError(f"critic targets missing: {sorted(missing)}")
    device = outputs["node_count"].device
    target = {key: value.to(device) for key, value in targets.items()}
    components: dict[str, torch.Tensor] = {}
    components["node_count"] = F.cross_entropy(outputs["node_count"], target["node_count"].long())
    components["presence"] = F.binary_cross_entropy_with_logits(
        outputs["presence"], target["presence"].float()
    )
    affect_loss = F.cross_entropy(
        outputs["affect"].reshape(-1, len(AFFECT_LABELS)),
        target["affect"].argmax(dim=-1).reshape(-1).long(),
        reduction="none",
    ).reshape_as(target["affect_mask"])
    components["affect"] = _masked_mean(affect_loss, target["affect_mask"])
    intensity_loss = F.smooth_l1_loss(
        outputs["intensity"].sigmoid(), target["intensity"].float(), reduction="none"
    )
    components["intensity"] = _masked_mean(
        intensity_loss, target["intensity_mask"]
    )
    actor_present = target["presence"].bool()
    pair_mask = actor_present[:, :, None, :] & actor_present[:, None, :, :]
    pair_mask &= ~torch.eye(
        MAX_ACTORS, dtype=torch.bool, device=device
    )[None, :, :, None]
    edge_loss = F.binary_cross_entropy_with_logits(
        outputs["edge"], target["edge"].float(), reduction="none"
    )
    components["edge"] = _masked_mean(edge_loss, pair_mask)
    relation_loss = F.cross_entropy(
        outputs["relation"].reshape(-1, len(RELATION_TYPES)),
        target["relation"].argmax(dim=-1).reshape(-1).long(),
        reduction="none",
    ).reshape_as(target["relation_mask"])
    components["relation"] = _masked_mean(
        relation_loss, target["relation_mask"]
    )
    speech_loss = F.binary_cross_entropy_with_logits(
        outputs["speech"], target["speech"].float(), reduction="none"
    )
    components["speech"] = _masked_mean(speech_loss, target["speech_mask"])
    coefficient = {key: 1.0 for key in components}
    if weights is not None:
        unknown = set(weights) - set(components)
        if unknown:
            raise ValueError(f"unknown critic loss weights: {sorted(unknown)}")
        coefficient.update({key: float(value) for key, value in weights.items()})
    total = sum(coefficient[key] * value for key, value in components.items())
    return CriticLoss(total=total, components=components)


def zero_latent_diagnostics(
    model: LatentGraphCritic,
    latent_shape: tuple[int, int, int, int] = (16, 13, 60, 90),
    *,
    batch_size: int = 2,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Measure finite outputs on a zero video latent to expose prior-only behavior."""

    parameter = next(model.parameters())
    latent = torch.zeros(
        batch_size, *latent_shape, dtype=parameter.dtype, device=device
    )
    was_training = model.training
    model.eval()
    with torch.no_grad():
        outputs = model(latent)
    if was_training:
        model.train()
    finite = all(torch.isfinite(value).all().item() for value in outputs.values())
    prediction_abs_mean = torch.stack(
        [value.float().abs().mean() for value in outputs.values()]
    ).mean()
    return {
        "input_abs_mean": float(latent.abs().mean().item()),
        "finite": bool(finite),
        "prediction_abs_mean": float(prediction_abs_mean.item()),
        "presence_probability_mean": float(outputs["presence"].sigmoid().mean().item()),
        "edge_probability_mean": float(outputs["edge"].sigmoid().mean().item()),
        "latent_embedding_std": float(outputs["latent_embedding"].std().item()),
    }


def _require_sha256(value: str, name: str) -> None:
    if not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def build_frozen_critic_checkpoint(
    model: LatentGraphCritic,
    *,
    split_contract_sha256: str,
    vae_snapshot_sha256: str,
    validation_metrics: Mapping[str, float],
    prior_metrics: Mapping[str, float],
    architecture: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a checkpoint only after every registered validation metric beats its prior."""

    _require_sha256(split_contract_sha256, "split_contract_sha256")
    _require_sha256(vae_snapshot_sha256, "vae_snapshot_sha256")
    if not prior_metrics:
        raise ValueError("prior_metrics may not be empty")
    missing = set(prior_metrics) - set(validation_metrics)
    if missing:
        raise ValueError(f"validation metrics missing prior keys: {sorted(missing)}")
    failed = {
        key: (float(validation_metrics[key]), float(prior))
        for key, prior in prior_metrics.items()
        if float(validation_metrics[key]) <= float(prior)
    }
    if failed:
        raise ValueError(f"critic must beat validation priors before freezing: {failed}")
    architecture_value = dict(architecture or model.architecture_config)
    if architecture_value != model.architecture_config:
        raise ValueError("checkpoint architecture differs from model architecture")
    return {
        "schema_version": "seci-latent-graph-critic-v1",
        "architecture": architecture_value,
        "state_dict": {
            key: value.detach().cpu().clone() for key, value in model.state_dict().items()
        },
        "frozen": True,
        "split_contract_sha256": split_contract_sha256,
        "vae_snapshot_sha256": vae_snapshot_sha256,
        "validation_metrics": dict(validation_metrics),
        "prior_metrics": dict(prior_metrics),
        "frozen": True,
    }


def load_frozen_critic_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    expected_split_contract_sha256: str,
    expected_vae_snapshot_sha256: str,
) -> LatentGraphCritic:
    """Validate critic identity, restore its weights, and enforce frozen evaluation state."""

    if checkpoint.get("schema_version") != "seci-latent-graph-critic-v1":
        raise ValueError("unsupported critic checkpoint schema")
    if checkpoint.get("split_contract_sha256") != expected_split_contract_sha256:
        raise ValueError("critic split contract does not match the requested split contract")
    if checkpoint.get("vae_snapshot_sha256") != expected_vae_snapshot_sha256:
        raise ValueError("critic VAE snapshot does not match the requested VAE snapshot")
    if checkpoint.get("frozen") is not True:
        raise ValueError("critic checkpoint is not marked frozen")
    model = LatentGraphCritic(**dict(checkpoint["architecture"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.requires_grad_(False).eval()
    return model
