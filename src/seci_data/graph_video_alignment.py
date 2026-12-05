"""Multi-positive event-graph and video-latent alignment."""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .generation_adapter import ProbabilisticGraphAdapter
from .graph_gpu_model import MAX_ACTORS, TIME_BINS
from .latent_graph_critic import LatentGraphCritic


class GraphVideoAligner(nn.Module):
    """Align a structured SECI graph with the latent semantics of its video."""

    def __init__(
        self,
        *,
        embedding_dim: int = 256,
        graph_internal_dim: int = 256,
        graph_heads: int = 8,
        graph_layers: int = 2,
        video_encoder_config: Mapping[str, Any] | None = None,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0 or temperature <= 0:
            raise ValueError("embedding dimension and temperature must be positive")
        self.video_encoder = LatentGraphCritic(**dict(video_encoder_config or {}))
        video_dim = int(self.video_encoder.architecture_config["hidden_dim"])
        self.graph_adapter = ProbabilisticGraphAdapter(
            conditioning_dim=embedding_dim,
            internal_dim=graph_internal_dim,
            heads=graph_heads,
            layers=graph_layers,
            dropout=0.0,
        )
        self.video_projector = nn.Sequential(
            nn.LayerNorm(video_dim),
            nn.Linear(video_dim, embedding_dim),
        )
        self.graph_projector = nn.Sequential(
            nn.LayerNorm(2 * embedding_dim),
            nn.Linear(2 * embedding_dim, embedding_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(float(1.0 / temperature)).log())

    def encode_video(self, latent: torch.Tensor) -> torch.Tensor:
        value = self.video_encoder(latent)["latent_embedding"]
        return F.normalize(self.video_projector(value), dim=-1)

    def encode_graph(self, graph: Mapping[str, torch.Tensor]) -> torch.Tensor:
        encoded = self.graph_adapter(graph)
        presence = graph["presence"].clamp_min(0.0)
        actor_denominator = presence.sum(dim=1).clamp_min(1e-6)
        actor_time = (encoded.actor_tokens * presence[..., None]).sum(dim=1)
        actor_time = actor_time / actor_denominator[..., None]

        source = self.graph_adapter.pair_source_index
        target = self.graph_adapter.pair_target_index
        pair_value = encoded.pair_tokens[:, source, target]
        edge = graph["edge"][:, source, target].clamp_min(0.0)
        pair_denominator = edge.sum(dim=1).clamp_min(1e-6)
        pair_time = (pair_value * edge[..., None]).sum(dim=1)
        pair_time = pair_time / pair_denominator[..., None]

        pooled = torch.cat(
            [actor_time.mean(dim=1), pair_time.mean(dim=1)], dim=-1
        )
        return F.normalize(self.graph_projector(pooled), dim=-1)

    def forward(
        self, latent: torch.Tensor, graph: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        video = self.encode_video(latent)
        graph_value = self.encode_graph(graph)
        scale = self.logit_scale.clamp(max=4.605170186).exp()
        return video, graph_value, scale


def multi_positive_alignment_loss(
    video: torch.Tensor,
    graph: torch.Tensor,
    group_id: torch.Tensor,
    logit_scale: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Symmetric InfoNCE where identical event graphs are mutual positives."""

    if video.shape != graph.shape or video.ndim != 2:
        raise ValueError("video and graph embeddings must have the same 2D shape")
    if group_id.shape != (video.shape[0],):
        raise ValueError("group id shape must match the batch")
    logits = logit_scale * video @ graph.transpose(0, 1)
    positive = group_id[:, None].eq(group_id[None, :])

    def direction(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        numerator = torch.logsumexp(value.masked_fill(~mask, -torch.inf), dim=1)
        denominator = torch.logsumexp(value, dim=1)
        return (denominator - numerator).mean()

    video_to_graph = direction(logits, positive)
    graph_to_video = direction(logits.transpose(0, 1), positive.transpose(0, 1))
    total = 0.5 * (video_to_graph + graph_to_video)
    return total, {
        "video_to_graph": video_to_graph,
        "graph_to_video": graph_to_video,
    }
