"""Trainable neural and probabilistic-graph adapters for CogVideoX conditioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .graph_gpu_model import AFFECT_LABELS, MAX_ACTORS, RELATION_TYPES, TIME_BINS


def condition_dropout_mask(
    batch_size: int,
    probability: float,
    *,
    seed: int | None = None,
    device: Any = None,
):
    """Return a deterministic per-observation classifier-free drop mask."""

    import torch

    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("dropout_probability must lie in [0, 1]")
    if probability == 0.0:
        return torch.zeros(batch_size, dtype=torch.bool, device=device)
    if probability == 1.0:
        return torch.ones(batch_size, dtype=torch.bool, device=device)
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)
    mask = torch.rand(batch_size, generator=generator) < probability
    return mask.to(device=device)


@dataclass(frozen=True, slots=True)
class GraphTokenOutput:
    actor_tokens: Any
    pair_tokens: Any
    actor_mask: Any
    pair_mask: Any


@dataclass(frozen=True, slots=True)
class ConditionTokens:
    embeddings: Any
    attention_mask: Any
    token_type_ids: Any
    drop_mask: Any


def _categorical_entropy(probability: Any) -> Any:
    value = probability.clamp_min(1e-8)
    return -(value * value.log()).sum(dim=-1, keepdim=True)


def _bernoulli_entropy(probability: Any) -> Any:
    # In float32, 1 - 1e-8 rounds back to exactly 1.0 and causes 0 * log(0).
    # A representable epsilon also supports deterministic human-label posteriors.
    epsilon = 1e-6
    value = probability.clamp(epsilon, 1.0 - epsilon)
    return -(value * value.log() + (1.0 - value) * (1.0 - value).log()).unsqueeze(-1)


def _require_shape(name: str, value: Any, shape: tuple[int | None, ...]) -> None:
    actual = tuple(value.shape)
    if len(actual) != len(shape) or any(
        expected is not None and actual[index] != expected
        for index, expected in enumerate(shape)
    ):
        raise ValueError(f"{name} shape mismatch: expected {shape}, found {actual}")


class BrainSemanticAdapter:
    """Project a frozen NeuroSECI embedding into a small conditioning token set."""

    def __new__(cls, *args: Any, **kwargs: Any):
        import torch.nn as nn

        class _BrainSemanticAdapter(nn.Module):
            def __init__(
                self,
                brain_dim: int,
                conditioning_dim: int,
                token_count: int = 8,
                internal_dim: int = 384,
                dropout: float = 0.0,
            ) -> None:
                super().__init__()
                if min(brain_dim, conditioning_dim, token_count, internal_dim) <= 0:
                    raise ValueError("adapter dimensions and token_count must be positive")
                self.brain_dim = brain_dim
                self.conditioning_dim = conditioning_dim
                self.token_count = token_count
                self.input = nn.Sequential(
                    nn.LayerNorm(brain_dim),
                    nn.Linear(brain_dim, internal_dim),
                    nn.GELU(),
                )
                self.queries = nn.Parameter(
                    __import__("torch").randn(1, token_count, internal_dim) * 0.02
                )
                self.mixer = nn.Sequential(
                    nn.LayerNorm(internal_dim),
                    nn.Linear(internal_dim, internal_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(internal_dim * 2, conditioning_dim),
                )

            def forward(self, brain_embedding: Any) -> Any:
                _require_shape("brain_embedding", brain_embedding, (None, self.brain_dim))
                value = self.input(brain_embedding)[:, None, :] + self.queries
                return self.mixer(value)

        return _BrainSemanticAdapter(*args, **kwargs)


class ProbabilisticGraphAdapter:
    """Encode actor-time and directed-pair posteriors without actor-slot leakage."""

    def __new__(cls, *args: Any, **kwargs: Any):
        import torch
        import torch.nn as nn

        class _ProbabilisticGraphAdapter(nn.Module):
            def __init__(
                self,
                conditioning_dim: int,
                internal_dim: int = 256,
                heads: int = 8,
                layers: int = 2,
                dropout: float = 0.0,
                reliability_dim: int = 2,
            ) -> None:
                super().__init__()
                if internal_dim % heads:
                    raise ValueError("internal_dim must be divisible by heads")
                if min(conditioning_dim, internal_dim, heads, layers, reliability_dim) <= 0:
                    raise ValueError("graph adapter dimensions must be positive")
                self.conditioning_dim = conditioning_dim
                self.internal_dim = internal_dim
                self.reliability_dim = reliability_dim
                actor_input_dim = (
                    1 + len(AFFECT_LABELS) + 1 + 1 + (MAX_ACTORS + 1)
                    + reliability_dim + 2
                )
                pair_input_dim = 1 + len(RELATION_TYPES) + 1 + 1 + 1
                self.actor_input = nn.Sequential(
                    nn.LayerNorm(actor_input_dim),
                    nn.Linear(actor_input_dim, internal_dim),
                    nn.GELU(),
                )
                self.pair_input = nn.Sequential(
                    nn.LayerNorm(pair_input_dim),
                    nn.Linear(pair_input_dim, internal_dim),
                    nn.GELU(),
                )
                self.source_role = nn.Linear(internal_dim, internal_dim, bias=False)
                self.target_role = nn.Linear(internal_dim, internal_dim, bias=False)
                self.time_embedding = nn.Parameter(torch.randn(1, TIME_BINS, internal_dim) * 0.02)
                encoder_layer = nn.TransformerEncoderLayer(
                    internal_dim,
                    heads,
                    internal_dim * 4,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(
                    encoder_layer, layers, norm=nn.LayerNorm(internal_dim)
                )
                self.output = nn.Linear(internal_dim, conditioning_dim)
                source, target = [], []
                for source_index in range(MAX_ACTORS):
                    for target_index in range(MAX_ACTORS):
                        if source_index != target_index:
                            source.append(source_index)
                            target.append(target_index)
                self.register_buffer(
                    "pair_source_index", torch.tensor(source, dtype=torch.long), persistent=False
                )
                self.register_buffer(
                    "pair_target_index", torch.tensor(target, dtype=torch.long), persistent=False
                )

            def _validate(self, posterior: Mapping[str, Any]) -> int:
                required = {
                    "node_count", "presence", "affect", "intensity", "edge", "relation",
                    "speech", "modality_reliability",
                }
                missing = required - set(posterior)
                unexpected = set(posterior) - required
                if missing or unexpected:
                    raise ValueError(
                        f"graph posterior fields mismatch: missing={sorted(missing)}, "
                        f"unexpected={sorted(unexpected)}"
                    )
                batch = posterior["presence"].shape[0]
                shapes = {
                    "node_count": (batch, MAX_ACTORS + 1),
                    "presence": (batch, MAX_ACTORS, TIME_BINS),
                    "affect": (batch, MAX_ACTORS, TIME_BINS, len(AFFECT_LABELS)),
                    "intensity": (batch, MAX_ACTORS, TIME_BINS),
                    "edge": (batch, MAX_ACTORS, MAX_ACTORS, TIME_BINS),
                    "relation": (
                        batch, MAX_ACTORS, MAX_ACTORS, TIME_BINS, len(RELATION_TYPES)
                    ),
                    "speech": (batch, TIME_BINS),
                    "modality_reliability": (batch, self.reliability_dim),
                }
                for name, shape in shapes.items():
                    _require_shape(name, posterior[name], shape)
                return batch

            def forward(self, posterior: Mapping[str, Any]) -> GraphTokenOutput:
                batch = self._validate(posterior)
                node_count = posterior["node_count"][:, None, None, :].expand(
                    -1, MAX_ACTORS, TIME_BINS, -1
                )
                reliability = posterior["modality_reliability"][:, None, None, :].expand(
                    -1, MAX_ACTORS, TIME_BINS, -1
                )
                speech = posterior["speech"][:, None, :, None].expand(
                    -1, MAX_ACTORS, -1, -1
                )
                actor_raw = torch.cat(
                    [
                        posterior["presence"].unsqueeze(-1),
                        posterior["affect"],
                        posterior["intensity"].unsqueeze(-1),
                        speech,
                        node_count,
                        reliability,
                        _bernoulli_entropy(posterior["presence"]),
                        _categorical_entropy(posterior["affect"]),
                    ],
                    dim=-1,
                )
                actor_base = self.actor_input(actor_raw) + self.time_embedding[:, None, :, :]
                source_index = self.pair_source_index
                target_index = self.pair_target_index
                edge = posterior["edge"][:, source_index, target_index]
                relation = posterior["relation"][:, source_index, target_index]
                pair_speech = posterior["speech"][:, None, :, None].expand(
                    -1, len(source_index), -1, -1
                )
                pair_raw = torch.cat(
                    [
                        edge.unsqueeze(-1),
                        relation,
                        _bernoulli_entropy(edge),
                        _categorical_entropy(relation),
                        pair_speech,
                    ],
                    dim=-1,
                )
                pair_base = (
                    self.pair_input(pair_raw)
                    + self.source_role(actor_base[:, source_index])
                    + self.target_role(actor_base[:, target_index])
                    + self.time_embedding[:, None, :, :]
                )
                actor_count = MAX_ACTORS * TIME_BINS
                pair_count = len(source_index) * TIME_BINS
                sequence = torch.cat(
                    [actor_base.reshape(batch, actor_count, self.internal_dim),
                     pair_base.reshape(batch, pair_count, self.internal_dim)],
                    dim=1,
                )
                encoded = self.output(self.encoder(sequence))
                actor_tokens = encoded[:, :actor_count].reshape(
                    batch, MAX_ACTORS, TIME_BINS, self.conditioning_dim
                )
                pair_values = encoded[:, actor_count:].reshape(
                    batch, len(source_index), TIME_BINS, self.conditioning_dim
                )
                pair_tokens = encoded.new_zeros(
                    batch, MAX_ACTORS, MAX_ACTORS, TIME_BINS, self.conditioning_dim
                )
                pair_tokens[:, source_index, target_index] = pair_values
                actor_mask = torch.ones(
                    batch, MAX_ACTORS, TIME_BINS, dtype=torch.bool, device=encoded.device
                )
                pair_mask = torch.zeros(
                    batch, MAX_ACTORS, MAX_ACTORS, TIME_BINS,
                    dtype=torch.bool, device=encoded.device,
                )
                pair_mask[:, source_index, target_index] = True
                return GraphTokenOutput(actor_tokens, pair_tokens, actor_mask, pair_mask)

        return _ProbabilisticGraphAdapter(*args, **kwargs)


class NeuroSECIConditioner:
    """Combine frozen neural evidence and graph posteriors into CogVideoX tokens."""

    def __new__(cls, *args: Any, **kwargs: Any):
        import torch
        import torch.nn as nn

        class _NeuroSECIConditioner(nn.Module):
            def __init__(
                self,
                brain_dim: int,
                conditioning_dim: int,
                internal_dim: int = 384,
                brain_token_count: int = 8,
                max_sequence_length: int = 226,
                heads: int = 8,
                layers: int = 2,
                dropout: float = 0.0,
                reliability_dim: int = 2,
                latent_channels: int | None = None,
                latent_injection_scale: float = 0.0,
                latent_pooling: str = "mean",
                graph_token_pooling: str = "dense",
            ) -> None:
                super().__init__()
                self.brain_adapter = BrainSemanticAdapter(
                    brain_dim, conditioning_dim, brain_token_count, internal_dim, dropout
                )
                self.graph_adapter = ProbabilisticGraphAdapter(
                    conditioning_dim, internal_dim, heads, layers, dropout, reliability_dim
                )
                self.conditioning_dim = conditioning_dim
                self.brain_token_count = brain_token_count
                if graph_token_pooling not in {"dense", "temporal"}:
                    raise ValueError("graph token pooling must be dense or temporal")
                self.graph_token_pooling = graph_token_pooling
                graph_tokens = (
                    MAX_ACTORS * TIME_BINS
                    + MAX_ACTORS * (MAX_ACTORS - 1) * TIME_BINS
                    if graph_token_pooling == "dense"
                    else 2 * TIME_BINS
                )
                self.token_count = brain_token_count + graph_tokens
                if self.token_count > max_sequence_length:
                    raise ValueError(
                        f"condition tokens {self.token_count} exceed maximum {max_sequence_length}"
                    )
                self.max_sequence_length = max_sequence_length
                self.type_embedding = nn.Embedding(3, conditioning_dim)
                self.null_embedding = nn.Parameter(
                    torch.randn(1, self.token_count, conditioning_dim) * 0.02
                )
                self.latent_channels = latent_channels
                self.latent_pooling = latent_pooling
                if latent_channels is not None:
                    if latent_channels <= 0 or latent_injection_scale <= 0:
                        raise ValueError(
                            "latent channels and injection scale must be positive"
                        )
                    if latent_pooling not in {"mean", "typewise"}:
                        raise ValueError("latent pooling must be mean or typewise")
                    latent_input_dim = conditioning_dim * (
                        3 if latent_pooling == "typewise" else 1
                    )
                    self.latent_conditioner = nn.Sequential(
                        nn.LayerNorm(latent_input_dim),
                        nn.Linear(latent_input_dim, internal_dim),
                        nn.GELU(),
                        nn.Linear(internal_dim, 2 * latent_channels),
                    )
                    nn.init.normal_(self.latent_conditioner[-1].weight, std=1e-4)
                    nn.init.zeros_(self.latent_conditioner[-1].bias)
                    self.latent_injection_scale = nn.Parameter(
                        torch.tensor(float(latent_injection_scale))
                    )

            def inject_latent(self, hidden: Any, tokens: ConditionTokens) -> Any:
                if self.latent_channels is None:
                    return hidden
                _require_shape(
                    "hidden", hidden, (None, None, self.latent_channels, None, None)
                )
                if self.latent_pooling == "mean":
                    pooled = tokens.embeddings.mean(dim=1)
                else:
                    pooled_by_type = []
                    for type_index in range(3):
                        mask = (
                            tokens.token_type_ids.eq(type_index)[None, :]
                            & tokens.attention_mask
                        )
                        denominator = mask.sum(dim=1, keepdim=True).clamp_min(1)
                        pooled_by_type.append(
                            (tokens.embeddings * mask[:, :, None]).sum(dim=1)
                            / denominator
                        )
                    pooled = torch.cat(pooled_by_type, dim=-1)
                shift, log_scale = self.latent_conditioner(pooled).chunk(2, dim=-1)
                scale = 1.0 + self.latent_injection_scale * 0.1 * log_scale.tanh()
                shift = self.latent_injection_scale * shift
                return (
                    hidden * scale[:, None, :, None, None].to(hidden.dtype)
                    + shift[:, None, :, None, None].to(hidden.dtype)
                )

            def forward(
                self,
                brain_embedding: Any,
                graph_posterior: Mapping[str, Any],
                *,
                dropout_probability: float = 0.0,
                dropout_seed: int | None = None,
                drop_mask: Any = None,
                **unexpected: Any,
            ) -> ConditionTokens:
                caption_fields = [key for key in unexpected if "caption" in key.casefold()]
                if caption_fields:
                    raise ValueError(f"caption inputs are prohibited: {sorted(caption_fields)}")
                if unexpected:
                    raise ValueError(f"unexpected conditioner inputs: {sorted(unexpected)}")
                brain_tokens = self.brain_adapter(brain_embedding)
                graph = self.graph_adapter(graph_posterior)
                if self.graph_token_pooling == "dense":
                    actor_tokens = graph.actor_tokens.reshape(
                        brain_tokens.shape[0], MAX_ACTORS * TIME_BINS,
                        self.conditioning_dim,
                    )
                    pair_tokens = graph.pair_tokens[:, graph.pair_mask[0]]
                else:
                    # Dense graph tokenization contains 180 graph tokens, most of which
                    # describe absent actors or edges. CogVideoX does not consume our
                    # per-token mask, so those repeated null tokens dilute the useful
                    # graph signal. Pool each time bin only over supported actors and
                    # directed edges, retaining temporal structure in ten compact tokens.
                    actor_weight = graph_posterior["presence"].clamp_min(0.0)
                    actor_denominator = actor_weight.sum(dim=1, keepdim=False).clamp_min(1e-6)
                    actor_tokens = (
                        graph.actor_tokens * actor_weight[..., None]
                    ).sum(dim=1) / actor_denominator[..., None]

                    source_index = self.graph_adapter.pair_source_index
                    target_index = self.graph_adapter.pair_target_index
                    pair_values = graph.pair_tokens[:, source_index, target_index]
                    pair_weight = graph_posterior["edge"][:, source_index, target_index].clamp_min(0.0)
                    pair_denominator = pair_weight.sum(dim=1, keepdim=False).clamp_min(1e-6)
                    pair_tokens = (
                        pair_values * pair_weight[..., None]
                    ).sum(dim=1) / pair_denominator[..., None]
                token_type_ids = torch.cat(
                    [
                        torch.zeros(self.brain_token_count, dtype=torch.long),
                        torch.ones(actor_tokens.shape[1], dtype=torch.long),
                        torch.full(
                            (pair_tokens.shape[1],),
                            2,
                            dtype=torch.long,
                        ),
                    ]
                ).to(brain_tokens.device)
                embeddings = torch.cat([brain_tokens, actor_tokens, pair_tokens], dim=1)
                embeddings = embeddings + self.type_embedding(token_type_ids)[None, :, :]
                batch = embeddings.shape[0]
                if drop_mask is None:
                    drop_mask = condition_dropout_mask(
                        batch,
                        dropout_probability,
                        seed=dropout_seed,
                        device=embeddings.device,
                    )
                else:
                    drop_mask = drop_mask.to(device=embeddings.device, dtype=torch.bool)
                    _require_shape("drop_mask", drop_mask, (batch,))
                embeddings = torch.where(
                    drop_mask[:, None, None],
                    self.null_embedding.expand(batch, -1, -1),
                    embeddings,
                )
                attention_mask = torch.ones(
                    batch, self.token_count, dtype=torch.bool, device=embeddings.device
                )
                return ConditionTokens(embeddings, attention_mask, token_type_ids, drop_mask)

        return _NeuroSECIConditioner(*args, **kwargs)
