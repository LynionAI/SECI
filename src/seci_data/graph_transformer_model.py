"""Cross-subject hierarchical temporal graph Transformer for CineBrain SECI."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .graph_gpu_model import (
    AFFECT_LABELS,
    MAX_ACTORS,
    RELATION_TYPES,
    TIME_BINS,
    _top1_scores,
    _subject_train_zscore,
    binary_f1,
    build_graph_arrays,
    class_weights,
    evaluate,
    graph_text,
    GRAPH_RELEASE_SHA256,
    load_graph_reference,
    tune_thresholds,
)
from .structured_gpu_baseline import filter_annotated, fusion_arrays, load_feature_cache


def select_eeg_channels(features, channel_count):
    """Mask auxiliary EEG rows while preserving the trained input shape."""
    if channel_count == 69:
        return features
    if channel_count != 64 or features.ndim != 2 or features.shape[1] != 5 * 7 * 69:
        raise ValueError("The scalp control requires five bins, seven statistics and 69 input rows")
    selected = features.copy()
    selected.reshape(-1, 5, 7, 69)[:, :, :, 64:] = 0
    return selected


def grouped_batch_indices(indices, metadata, batch_size, shuffle, seed=None):
    """Return batches that keep all available viewers of a clip together."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        groups[str(metadata[int(index)]["video_id"]).zfill(6)].append(int(index))
    values = list(groups.values())
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(values)
    batches, current = [], []
    for group in values:
        if current and len(current) + len(group) > batch_size:
            batches.append(current)
            current = []
        current.extend(group)
    if current:
        batches.append(current)
    return batches


def grouped_batches(indices, metadata, batch_size, shuffle, device, seed=None):
    import torch

    return [
        torch.as_tensor(value, dtype=torch.long, device=device)
        for value in grouped_batch_indices(indices, metadata, batch_size, shuffle, seed)
    ]


def balanced_grouped_batch_indices(
    indices, metadata, batch_size, target_indices, target_arrays, seed,
    power=0.5, cap=4.0,
):
    """Resample whole clip groups using unique-clip label frequencies."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        groups[str(metadata[int(index)]["video_id"]).zfill(6)].append(int(index))
    clip_ids = sorted(groups)
    target_ids = np.asarray([target_indices[groups[clip_id][0]] for clip_id in clip_ids])
    affect = target_arrays["affect"][target_ids].any(axis=(1, 2))
    relation = target_arrays["relation"][target_ids].any(axis=(1, 2, 3))
    labels = np.concatenate([affect, relation], axis=1)
    frequency = labels.sum(axis=0).clip(min=1)
    maximum = max(float(frequency.max()), 1.0)
    label_weight = np.minimum((maximum / frequency) ** power, cap)
    weights = np.where(labels, label_weight[None, :], 1.0).max(axis=1)
    weights = weights / weights.sum()
    rng = np.random.default_rng(seed)
    sampled = rng.choice(len(clip_ids), size=len(clip_ids), replace=True, p=weights)
    batches, current = [], []
    for group_index in sampled:
        group = groups[clip_ids[int(group_index)]]
        if current and len(current) + len(group) > batch_size:
            batches.append(current); current = []
        current.extend(group)
    if current:
        batches.append(current)
    return batches


def build_model(
    input_dims: list[int], subject_count: int, hidden_dim: int, semantic_dim: int,
    dropout: float, encoder_layers: int, decoder_layers: int, heads: int,
    relation_rank: int, modality_dropout: float, use_subject_film: bool,
    use_reliability_gate: bool = True,
    eeg_adapter_dim: int = 0, shared_private: bool = False,
):
    import torch
    from torch import nn

    class NeuroTokenizer(nn.Module):
        def __init__(self, input_dim: int, modality_index: int):
            super().__init__()
            if input_dim == 2415:
                self.tokens, self.token_dim, self.kind = 5, 483, "eeg_temporal"
            elif input_dim == 94730:
                self.tokens, self.token_dim, self.kind = 5, 18946, "fmri_temporal"
            elif input_dim == 37892:
                self.tokens, self.token_dim, self.kind = 2, 18946, "fmri_mean_std"
            else:
                self.tokens, self.token_dim, self.kind = 1, input_dim, "generic"
            self.projection = nn.Sequential(
                nn.LayerNorm(self.token_dim), nn.Linear(self.token_dim, hidden_dim), nn.GELU()
            )
            self.modality_index = modality_index

        def forward(self, value):
            return self.projection(value.reshape(value.shape[0], self.tokens, self.token_dim))

    class CrossSubjectTemporalGraphTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokenizers = nn.ModuleList(
                NeuroTokenizer(value, index) for index, value in enumerate(input_dims)
            )
            self.eeg_adapter = None
            if eeg_adapter_dim:
                self.eeg_adapter = nn.Sequential(
                    nn.LayerNorm(input_dims[0]), nn.Linear(input_dims[0], eeg_adapter_dim),
                    nn.GELU(), nn.Linear(eeg_adapter_dim, input_dims[0]),
                )
                nn.init.zeros_(self.eeg_adapter[-1].weight)
                nn.init.zeros_(self.eeg_adapter[-1].bias)
            self.shared_private = shared_private
            if shared_private:
                self.shared_projection = nn.Linear(hidden_dim, hidden_dim)
                self.private_projection = nn.Linear(hidden_dim, hidden_dim)
                self.private_subject = nn.Linear(hidden_dim, subject_count)
                self.reconstruction = nn.Linear(hidden_dim * 2, hidden_dim)
            self.reliability_heads = nn.ModuleList(
                nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))
                for _ in input_dims
            )
            total_tokens = 1 + sum(value.tokens for value in self.tokenizers)
            self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
            self.position = nn.Parameter(torch.randn(1, total_tokens, hidden_dim) * 0.02)
            self.modality_embedding = nn.Embedding(len(input_dims) + 1, hidden_dim)
            self.subject_embedding = nn.Embedding(subject_count, hidden_dim)
            self.subject_film = nn.Linear(hidden_dim, hidden_dim * 2)
            nn.init.zeros_(self.subject_film.weight)
            nn.init.zeros_(self.subject_film.bias)
            encoder_layer = nn.TransformerEncoderLayer(
                hidden_dim, heads, hidden_dim * 4, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                encoder_layer, encoder_layers, norm=nn.LayerNorm(hidden_dim)
            )
            decoder_layer = nn.TransformerDecoderLayer(
                hidden_dim, heads, hidden_dim * 4, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.actor_decoder = nn.TransformerDecoder(
                decoder_layer, decoder_layers, norm=nn.LayerNorm(hidden_dim)
            )
            time_decoder_layer = nn.TransformerDecoderLayer(
                hidden_dim, heads, hidden_dim * 4, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.time_decoder = nn.TransformerDecoder(
                time_decoder_layer, decoder_layers, norm=nn.LayerNorm(hidden_dim)
            )
            self.actor_queries = nn.Parameter(torch.randn(1, MAX_ACTORS, hidden_dim) * 0.02)
            self.time_queries = nn.Parameter(torch.randn(1, TIME_BINS, hidden_dim) * 0.02)
            self.actor_time = nn.Sequential(
                nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU()
            )
            self.semantic = nn.Linear(hidden_dim, semantic_dim)
            self.brain_embedding = nn.Linear(hidden_dim, hidden_dim)
            self.node_count = nn.Linear(hidden_dim, MAX_ACTORS + 1)
            self.presence = nn.Linear(hidden_dim, 1)
            self.affect = nn.Linear(hidden_dim, len(AFFECT_LABELS))
            self.intensity = nn.Linear(hidden_dim, 1)
            self.relation_source = nn.Linear(hidden_dim, relation_rank)
            self.relation_target = nn.Linear(hidden_dim, relation_rank)
            self.edge = nn.Linear(relation_rank, 1)
            self.relation_output = nn.Linear(relation_rank, len(RELATION_TYPES))
            self.speech = nn.Linear(hidden_dim, 1)
            self.modality_dropout = modality_dropout
            self.use_subject_film = use_subject_film
            self.use_reliability_gate = use_reliability_gate

        def _reliability_weight(self, blocks):
            """Estimate sample-wise modality reliability before joint encoding."""
            if len(blocks) == 1 or not self.use_reliability_gate:
                return torch.ones(
                    blocks[0].shape[0], len(blocks), device=blocks[0].device,
                    dtype=blocks[0].dtype,
                )
            logits = torch.cat([
                head(block.mean(dim=1)) for head, block in zip(self.reliability_heads, blocks)
            ], dim=1)
            return torch.softmax(logits, dim=1) * len(blocks)

        def _drop_modalities(self, blocks):
            if not self.training or self.modality_dropout <= 0 or len(blocks) == 1:
                return blocks
            batch = blocks[0].shape[0]
            keep = torch.rand(batch, len(blocks), device=blocks[0].device) >= self.modality_dropout
            empty = ~keep.any(dim=1)
            if empty.any():
                keep[empty, torch.randint(len(blocks), (int(empty.sum()),), device=keep.device)] = True
            return [block * keep[:, index, None, None] for index, block in enumerate(blocks)]

        def forward(self, *values, subject_index):
            batch = values[0].shape[0]
            if self.eeg_adapter is not None:
                values = (values[0] + self.eeg_adapter(values[0]), *values[1:])
            blocks = [
                tokenizer(value) + self.modality_embedding.weight[index + 1][None, None]
                for index, (tokenizer, value) in enumerate(zip(self.tokenizers, values))
            ]
            reliability = self._reliability_weight(blocks)
            blocks = self._drop_modalities([
                block * reliability[:, index, None, None]
                for index, block in enumerate(blocks)
            ])
            cls = self.cls_token.expand(batch, -1, -1) + self.modality_embedding.weight[0][None, None]
            tokens = torch.cat([cls, *blocks], dim=1) + self.position
            if self.use_subject_film:
                gamma, beta = self.subject_film(self.subject_embedding(subject_index)).chunk(2, dim=-1)
                tokens = tokens * (1 + gamma[:, None]) + beta[:, None]
            memory = self.encoder(tokens)
            auxiliary = {}
            alignment_value = memory[:, 0]
            if self.shared_private:
                shared = self.shared_projection(memory)
                private = self.private_projection(memory)
                reconstructed = self.reconstruction(torch.cat([shared, private], dim=-1))
                auxiliary = {
                    "private_subject_logits": self.private_subject(private[:, 0]),
                    "separation_penalty": nn.functional.cosine_similarity(
                        shared.float(), private.float(), dim=-1
                    ).square().mean(),
                    "reconstruction_penalty": nn.functional.mse_loss(
                        reconstructed.float(), memory.detach().float()
                    ),
                }
                alignment_value = shared[:, 0]
                memory = shared + private
            actor = self.actor_decoder(self.actor_queries.expand(batch, -1, -1), memory)
            time = self.time_decoder(self.time_queries.expand(batch, -1, -1), memory)
            actor_time = self.actor_time(actor[:, :, None, :] + time[:, None, :, :])
            source = self.relation_source(actor_time)
            target = self.relation_target(actor_time)
            pair = torch.tanh(source[:, :, None, :, :] + target[:, None, :, :, :])
            cls_value = memory[:, 0]
            return {
                "semantic": nn.functional.normalize(self.semantic(cls_value), dim=-1),
                "brain_embedding": nn.functional.normalize(self.brain_embedding(alignment_value), dim=-1),
                "node_count": self.node_count(cls_value),
                "presence": self.presence(actor_time).squeeze(-1),
                "affect": self.affect(actor_time),
                "intensity": self.intensity(actor_time).squeeze(-1),
                "edge": self.edge(pair).squeeze(-1),
                "relation": self.relation_output(pair),
                "speech": self.speech(time).squeeze(-1),
                "modality_reliability": reliability,
                **auxiliary,
            }

    return CrossSubjectTemporalGraphTransformer()


def cross_subject_contrastive(embedding, video_index, subject_index, temperature=0.10):
    """Align different subjects viewing the same clip without collapsing negatives."""
    import torch

    similarity = embedding @ embedding.T / temperature
    diagonal = torch.eye(len(embedding), dtype=torch.bool, device=embedding.device)
    positives = video_index[:, None].eq(video_index[None, :])
    positives &= subject_index[:, None].ne(subject_index[None, :])
    positives &= ~diagonal
    valid = positives.any(dim=1)
    if not valid.any():
        return embedding.sum() * 0
    denominator = similarity.masked_fill(diagonal, torch.finfo(similarity.dtype).min)
    numerator = similarity.masked_fill(~positives, torch.finfo(similarity.dtype).min)
    return -(
        torch.logsumexp(numerator[valid], dim=1) - torch.logsumexp(denominator[valid], dim=1)
    ).mean()


def hierarchical_graph_loss(
    outputs, target, weights, affect_focal_gamma=0.0, relation_focal_gamma=0.0,
    label_smoothing=0.0,
):
    """Factorize sparse attributes into existence and conditional type losses."""
    import torch
    from torch.nn import functional as functional

    cosine = 1.0 - functional.cosine_similarity(
        outputs["semantic"], target["semantic"], dim=-1
    ).mean()
    logits = outputs["semantic"] @ target["semantic"].T / 0.07
    positives = target["video_index"][:, None].eq(target["video_index"][None, :])
    positive_logits = logits.masked_fill(~positives, torch.finfo(logits.dtype).min)
    contrastive = -(
        torch.logsumexp(positive_logits, dim=1) - torch.logsumexp(logits, dim=1)
    ).mean()
    semantic = cosine + 0.1 * contrastive
    node_count = functional.cross_entropy(
        outputs["node_count"], target["node_count"], weight=weights["node_count"]
    )
    presence = functional.binary_cross_entropy_with_logits(
        outputs["presence"], target["presence"], pos_weight=weights["presence"]
    )

    affect_mask = target["affect_mask"].bool()
    affect_denominator = target["affect"].sum(dim=-1, keepdim=True).clamp_min(1)
    affect_distribution = target["affect"] / affect_denominator
    if label_smoothing:
        affect_distribution = (
            (1 - label_smoothing) * affect_distribution
            + label_smoothing / affect_distribution.shape[-1]
        )
    affect_log_probability = functional.log_softmax(outputs["affect"], dim=-1)
    affect_focal = (1.0 - affect_log_probability.exp()).pow(affect_focal_gamma)
    affect_raw = -(
        affect_distribution * affect_log_probability * affect_focal * weights["affect"]
    ).sum(dim=-1)
    affect = affect_raw[affect_mask].mean()

    intensity_mask = target["intensity"] >= 0
    intensity = functional.smooth_l1_loss(
        outputs["intensity"][intensity_mask], target["intensity"][intensity_mask]
    )
    actor_present = target["presence"].bool()
    pair_mask = actor_present[:, :, None, :] & actor_present[:, None, :, :]
    diagonal = torch.eye(MAX_ACTORS, dtype=torch.bool, device=pair_mask.device)[None, :, :, None]
    pair_mask &= ~diagonal
    edge_target = target["relation"].any(dim=-1).float()
    edge_raw = functional.binary_cross_entropy_with_logits(
        outputs["edge"], edge_target, pos_weight=weights["edge"], reduction="none"
    )
    edge = edge_raw[pair_mask].mean()
    true_edges = edge_target.bool() & pair_mask
    relation_denominator = target["relation"].sum(dim=-1, keepdim=True).clamp_min(1)
    relation_distribution = target["relation"] / relation_denominator
    if label_smoothing:
        relation_distribution = (
            (1 - label_smoothing) * relation_distribution
            + label_smoothing / relation_distribution.shape[-1]
        )
    relation_log_probability = functional.log_softmax(outputs["relation"], dim=-1)
    relation_focal = (1.0 - relation_log_probability.exp()).pow(relation_focal_gamma)
    relation_raw = -(
        relation_distribution * relation_log_probability * relation_focal * weights["relation"]
    ).sum(dim=-1)
    relation = relation_raw[true_edges].mean()
    speech = functional.binary_cross_entropy_with_logits(
        outputs["speech"], target["speech"], pos_weight=weights["speech"]
    )
    total = (
        semantic + 0.25 * node_count + 0.20 * presence + 0.35 * affect
        + 0.10 * intensity + 0.20 * edge + 0.25 * relation + 0.10 * speech
    )
    return total, {
        "semantic_loss": semantic.detach(), "node_count_loss": node_count.detach(),
        "presence_loss": presence.detach(), "affect_loss": affect.detach(),
        "intensity_loss": intensity.detach(), "edge_loss": edge.detach(),
        "relation_loss": relation.detach(), "speech_loss": speech.detach(),
    }


def cross_subject_graph_consistency(outputs, video_index):
    """Make viewers of the same clip agree at the structured prediction level."""
    import torch

    _, inverse, counts = torch.unique(
        video_index, sorted=False, return_inverse=True, return_counts=True
    )
    valid = counts[inverse] > 1
    if not valid.any():
        return outputs["node_count"].sum() * 0
    values = (
        torch.softmax(outputs["node_count"], dim=-1),
        torch.sigmoid(outputs["presence"]),
        torch.softmax(outputs["affect"], dim=-1),
        torch.sigmoid(outputs["edge"]),
        torch.softmax(outputs["relation"], dim=-1),
        torch.sigmoid(outputs["speech"]),
    )
    losses = []
    group_count = int(counts.shape[0])
    for value in values:
        flat = value.reshape(value.shape[0], -1)
        mean = torch.zeros(
            group_count, flat.shape[1], device=flat.device, dtype=flat.dtype
        )
        mean.index_add_(0, inverse, flat)
        mean = mean / counts.to(flat.dtype).unsqueeze(1)
        losses.append((flat[valid] - mean[inverse[valid]]).square().mean())
    return torch.stack(losses).mean()


def transformer_loss(
    outputs, target, weights, contrastive_weight, consistency_weight=0.0,
    affect_focal_gamma=0.0, relation_focal_gamma=None, label_smoothing=0.0,
):
    if relation_focal_gamma is None:
        relation_focal_gamma = affect_focal_gamma
    total, parts = hierarchical_graph_loss(
        outputs, target, weights,
        affect_focal_gamma=affect_focal_gamma,
        relation_focal_gamma=relation_focal_gamma,
        label_smoothing=label_smoothing,
    )
    cross_subject = cross_subject_contrastive(
        outputs["brain_embedding"], target["video_index"], target["subject_index"]
    )
    total = total + contrastive_weight * cross_subject
    graph_consistency = cross_subject_graph_consistency(
        outputs, target["video_index"]
    )
    total = total + consistency_weight * graph_consistency
    parts["cross_subject_loss"] = cross_subject.detach()
    parts["graph_consistency_loss"] = graph_consistency.detach()
    if "private_subject_logits" in outputs:
        from torch.nn import functional as functional
        subject_loss = functional.cross_entropy(
            outputs["private_subject_logits"], target["subject_index"]
        )
        total = total + 0.05 * subject_loss + 0.01 * outputs["separation_penalty"]
        total = total + 0.05 * outputs["reconstruction_penalty"]
        parts["private_subject_loss"] = subject_loss.detach()
        parts["separation_loss"] = outputs["separation_penalty"].detach()
        parts["reconstruction_loss"] = outputs["reconstruction_penalty"].detach()
    return total, parts


def input_dependence_loss(outputs, zero_outputs, target, margin=0.10):
    """Require correct-label evidence to improve over a zero-input prior."""
    import torch
    from torch.nn import functional as functional

    gains = []
    node = target["node_count"]
    actual = functional.log_softmax(outputs["node_count"], dim=-1)
    baseline = functional.log_softmax(zero_outputs["node_count"], dim=-1)
    gains.append(actual.gather(1, node[:, None]).squeeze(1) - baseline.gather(1, node[:, None]).squeeze(1))

    affect_mask = target["affect_mask"].bool()
    affect_distribution = target["affect"] / target["affect"].sum(dim=-1, keepdim=True).clamp_min(1)
    actual = (functional.log_softmax(outputs["affect"], dim=-1) * affect_distribution).sum(-1)
    baseline = (functional.log_softmax(zero_outputs["affect"], dim=-1) * affect_distribution).sum(-1)
    if affect_mask.any():
        gains.append((actual - baseline)[affect_mask])

    presence = target["presence"].bool()
    pair_mask = presence[:, :, None, :] & presence[:, None, :, :]
    diagonal = torch.eye(MAX_ACTORS, dtype=torch.bool, device=pair_mask.device)[None, :, :, None]
    pair_mask &= ~diagonal
    edge_target = target["relation"].any(dim=-1)
    if pair_mask.any():
        actual = -functional.binary_cross_entropy_with_logits(
            outputs["edge"][pair_mask], edge_target[pair_mask].float(), reduction="none"
        )
        baseline = -functional.binary_cross_entropy_with_logits(
            zero_outputs["edge"][pair_mask], edge_target[pair_mask].float(), reduction="none"
        )
        gains.append(actual - baseline)
    true_edge = edge_target & pair_mask
    if true_edge.any():
        relation_distribution = target["relation"] / target["relation"].sum(dim=-1, keepdim=True).clamp_min(1)
        actual = (functional.log_softmax(outputs["relation"], dim=-1) * relation_distribution).sum(-1)
        baseline = (functional.log_softmax(zero_outputs["relation"], dim=-1) * relation_distribution).sum(-1)
        gains.append((actual - baseline)[true_edge])
    return torch.stack([
        functional.relu(margin - gain).mean() for gain in gains
    ]).mean()


def worst_modality_dependence_loss(outputs, ablated_outputs, target, margin=0.10):
    """Require every modality to add correct-label evidence to full fusion."""
    import torch

    if not ablated_outputs:
        return outputs["node_count"].sum() * 0
    losses = [
        input_dependence_loss(outputs, ablated, target, margin)
        for ablated in ablated_outputs
    ]
    return torch.stack(losses).max()


def balanced_validation_score(output, target):
    """Checkpoint score aligned with categorical affect and relation decoding."""
    affect_mask = target["affect_mask"].astype(bool)
    _, affect = _top1_scores(
        target["affect"].astype(bool)[affect_mask],
        _softmax(output["affect"], axis=-1)[affect_mask],
    )
    presence = target["presence"].astype(bool)
    pair_mask = presence[:, :, None, :] & presence[:, None, :, :]
    pair_mask &= ~np.eye(MAX_ACTORS, dtype=bool)[None, :, :, None]
    relation_true = target["relation"].astype(bool)
    true_edge = relation_true.any(axis=-1) & pair_mask
    _, relation = _top1_scores(
        relation_true[true_edge], _softmax(output["relation"], axis=-1)[true_edge]
    ) if true_edge.any() else (0.0, 0.0)
    edge = binary_f1(
        relation_true.any(axis=-1)[pair_mask],
        (_sigmoid(output["edge"])[pair_mask] >= 0.5).astype(int),
    ) if pair_mask.any() else 0.0
    score = 0.4 * affect + 0.4 * relation + 0.2 * edge
    return score, {"affect_top1_supported": affect, "relation_top1_supported": relation,
                   "edge_f1": edge}


def _targets_for_batch(targets, target_indices, subject_indices):
    value = {key: item[target_indices] for key, item in targets.items()}
    value["subject_index"] = subject_indices
    return value


def restore_prediction_order(values, produced_indices, requested_indices):
    """Restore grouped prediction batches to the caller's requested row order."""
    position = {int(index): offset for offset, index in enumerate(produced_indices)}
    restore = np.asarray([position[int(index)] for index in requested_indices], dtype=np.int64)
    return {key: value[restore] for key, value in values.items()}


GENERATION_OUTPUT_KEYS = (
    "semantic", "brain_embedding", "node_count", "presence", "affect", "intensity",
    "edge", "relation", "speech", "modality_reliability",
)


def predict_raw(
    model, features, subject_indices, indices, metadata, batch_size, device,
    output_keys=GENERATION_OUTPUT_KEYS,
):
    """Return ordered raw model outputs without changing logits or probabilities."""
    import torch

    collected = {key: [] for key in output_keys}
    produced_indices = []
    model.eval()
    with torch.no_grad():
        for batch in grouped_batches(indices, metadata, batch_size, False, device):
            produced_indices.extend(batch.detach().cpu().tolist())
            batch_cpu = batch.detach().cpu()
            model_values = tuple(
                value[batch].to(device) if value.device.type == device.type
                else value[batch_cpu].to(device)
                for value in features
            )
            model_subjects = (
                subject_indices[batch].to(device)
                if subject_indices.device.type == device.type
                else subject_indices[batch_cpu].to(device)
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(
                    *model_values, subject_index=model_subjects
                )
            for key in collected:
                collected[key].append(output[key].float().cpu().numpy())
    return restore_prediction_order(
        {key: np.concatenate(value) for key, value in collected.items()},
        np.asarray(produced_indices), np.asarray(indices),
    )


def predict(model, features, subject_indices, indices, metadata, batch_size, device):
    result = predict_raw(
        model, features, subject_indices, indices, metadata, batch_size, device,
        output_keys=(
            "semantic", "node_count", "presence", "affect", "intensity", "edge",
            "relation", "speech",
        ),
    )
    affect_probability = _softmax(result["affect"], axis=-1)
    relation_probability = (
        _sigmoid(result["edge"])[..., None] * _softmax(result["relation"], axis=-1)
    )
    result["affect"] = _probability_logit(affect_probability)
    result["relation"] = _probability_logit(relation_probability)
    return result


def _sigmoid(value):
    return 1.0 / (1.0 + np.exp(-value))


def _softmax(value, axis=-1):
    shifted = value - value.max(axis=axis, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=axis, keepdims=True)


def _probability_logit(value):
    value = np.clip(value, 1e-6, 1 - 1e-6)
    return np.log(value / (1 - value))


def consensus_view(output, target, query_ids):
    """Average predictions from all available viewers of each test stimulus."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index, clip_id in enumerate(query_ids):
        groups[clip_id].append(index)
    ordered = sorted(groups)
    averaged = {
        key: np.stack([value[groups[clip_id]].mean(axis=0) for clip_id in ordered])
        for key, value in output.items()
    }
    unique_target = {
        key: np.stack([value[groups[clip_id][0]] for clip_id in ordered])
        for key, value in target.items()
    }
    return averaged, unique_target, ordered


def run_modality(name, arrays, metadata, target_arrays, semantic_by_id, output_dir, args, device):
    import torch

    if args.eeg_adapter_dim and name == "fmri":
        raise ValueError("EEG adapter requires EEG or fusion modality")
    splits = np.asarray([row["split"] for row in metadata])
    indices = {split: np.flatnonzero(splits == split) for split in ("train", "validation", "test")}
    if args.smoke_limit_per_split:
        rng = np.random.default_rng(args.seed)
        for split, values in indices.items():
            clip_ids = sorted({str(metadata[index]["video_id"]).zfill(6) for index in values})
            chosen = set(rng.choice(
                clip_ids, min(len(clip_ids), args.smoke_limit_per_split), replace=False
            ))
            indices[split] = np.asarray([
                index for index in values if str(metadata[index]["video_id"]).zfill(6) in chosen
            ])
    subjects = sorted({str(row["subject"]) for row in metadata})
    subject_lookup = {value: index for index, value in enumerate(subjects)}
    subject_indices_np = np.asarray([subject_lookup[str(row["subject"])] for row in metadata])
    features = [torch.from_numpy(np.ascontiguousarray(value)).to(device) for value in arrays]
    if args.feature_normalization == "subject_train_zscore":
        features = _subject_train_zscore(features, metadata, indices["train"], device)
    subject_indices = torch.from_numpy(subject_indices_np).to(device)
    target_indices_np = np.asarray([
        target_arrays["index_by_id"][str(row["video_id"]).zfill(6)] for row in metadata
    ], dtype=np.int64)
    target_indices = torch.from_numpy(target_indices_np).to(device)
    targets = {
        key: torch.from_numpy(np.ascontiguousarray(value)).to(device)
        for key, value in target_arrays.items() if key != "index_by_id"
    }
    weights = class_weights(targets, target_indices_np[indices["train"]])
    weights["node_count"] = weights["node_count"].pow(args.class_weight_power)
    for key in ("presence", "affect", "relation", "speech"):
        weights[key] = weights[key].pow(args.class_weight_power).clamp(
            max=args.max_positive_weight
        )
    training_index = torch.as_tensor(
        target_indices_np[indices["train"]], dtype=torch.long, device=device
    )
    training_presence = targets["presence"][training_index].bool()
    training_pair_mask = (
        training_presence[:, :, None, :] & training_presence[:, None, :, :]
    )
    diagonal = torch.eye(
        MAX_ACTORS, dtype=torch.bool, device=device
    )[None, :, :, None]
    training_pair_mask &= ~diagonal
    training_edges = targets["relation"][training_index].any(dim=-1)
    positive_edges = training_edges[training_pair_mask].sum().clamp_min(1)
    negative_edges = training_pair_mask.sum() - positive_edges
    weights["edge"] = (negative_edges / positive_edges).pow(args.class_weight_power).clamp(
        0.25, args.max_positive_weight
    )
    model = build_model(
        [value.shape[1] for value in arrays], len(subjects), args.hidden_dim,
        targets["semantic"].shape[1], args.dropout, args.encoder_layers,
        args.decoder_layers, args.heads, args.relation_rank, args.modality_dropout,
        not args.disable_subject_film, not args.disable_reliability_gate,
        args.eeg_adapter_dim, args.shared_private,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    best_state, best_selection, stale, history = None, -math.inf, 0, []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        component_losses: dict[str, list[float]] = defaultdict(list)
        if args.balanced_group_sampling:
            batch_values = balanced_grouped_batch_indices(
                indices["train"], metadata, args.batch_size, target_indices_np,
                target_arrays, args.seed + epoch,
                power=args.sampling_power, cap=args.sampling_cap,
            )
            training_batches = [
                torch.as_tensor(value, dtype=torch.long, device=device)
                for value in batch_values
            ]
        else:
            training_batches = grouped_batches(
                indices["train"], metadata, args.batch_size, True, device,
                args.seed + epoch,
            )
        for batch in training_batches:
            optimizer.zero_grad(set_to_none=True)
            selected = target_indices[batch]
            batch_target = _targets_for_batch(targets, selected, subject_indices[batch])
            batch_features = [value[batch] for value in features]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(*batch_features, subject_index=subject_indices[batch])
                loss, parts = transformer_loss(
                    output, batch_target, weights, args.cross_subject_weight,
                    args.consistency_weight,
                    args.affect_focal_gamma
                    if args.affect_focal_gamma is not None else args.focal_gamma,
                    args.relation_focal_gamma
                    if args.relation_focal_gamma is not None else args.focal_gamma,
                    args.label_smoothing,
                )
                needs_joint = args.input_dependence_weight > 0
                needs_modality = (
                    len(batch_features) > 1 and args.per_modality_dependence_weight > 0
                )
                if needs_joint or needs_modality:
                    was_training = model.training
                    model.eval()
                    evidence_output = model(
                        *batch_features, subject_index=subject_indices[batch]
                    )
                    with torch.no_grad():
                        zero_output = model(*(
                            torch.zeros_like(value) for value in batch_features
                        ), subject_index=subject_indices[batch]) if needs_joint else None
                        ablated_outputs = [
                            model(*[
                                torch.zeros_like(value) if index == ablated_index else value
                                for index, value in enumerate(batch_features)
                            ], subject_index=subject_indices[batch])
                            for ablated_index in range(len(batch_features))
                        ] if needs_modality else []
                    model.train(was_training)
                if needs_joint:
                    dependence = input_dependence_loss(
                        evidence_output, zero_output, batch_target,
                        args.input_dependence_margin,
                    )
                    loss = loss + args.input_dependence_weight * dependence
                    parts["input_dependence_loss"] = dependence.detach()
                if needs_modality:
                    modality_dependence = worst_modality_dependence_loss(
                        evidence_output, ablated_outputs, batch_target,
                        args.per_modality_dependence_margin,
                    )
                    loss = loss + args.per_modality_dependence_weight * modality_dependence
                    parts["per_modality_dependence_loss"] = modality_dependence.detach()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            for key, value in parts.items():
                component_losses[key].append(float(value.cpu()))
        model.eval()
        validation_losses = []
        validation_modality_dependence_losses = []
        validation_outputs: dict[str, list[np.ndarray]] = defaultdict(list)
        validation_targets: dict[str, list[np.ndarray]] = defaultdict(list)
        with torch.no_grad():
            for batch in grouped_batches(
                indices["validation"], metadata, args.batch_size, False, device
            ):
                selected = target_indices[batch]
                batch_target = _targets_for_batch(targets, selected, subject_indices[batch])
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    output = model(
                        *(value[batch] for value in features), subject_index=subject_indices[batch]
                    )
                    loss, _ = transformer_loss(
                        output, batch_target, weights, args.cross_subject_weight,
                        args.consistency_weight,
                        args.affect_focal_gamma
                        if args.affect_focal_gamma is not None else args.focal_gamma,
                        args.relation_focal_gamma
                        if args.relation_focal_gamma is not None else args.focal_gamma,
                        args.label_smoothing,
                    )
                    if args.input_dependence_weight > 0:
                        zero_output = model(
                            *(torch.zeros_like(value[batch]) for value in features),
                            subject_index=subject_indices[batch],
                        )
                        dependence = input_dependence_loss(
                            output, zero_output, batch_target,
                            args.input_dependence_margin,
                        )
                        loss = loss + args.input_dependence_weight * dependence
                    if len(features) > 1 and args.per_modality_dependence_weight > 0:
                        batch_features = [value[batch] for value in features]
                        ablated_outputs = [
                            model(*[
                                torch.zeros_like(value) if index == ablated_index else value
                                for index, value in enumerate(batch_features)
                            ], subject_index=subject_indices[batch])
                            for ablated_index in range(len(batch_features))
                        ]
                        modality_dependence = worst_modality_dependence_loss(
                            output, ablated_outputs, batch_target,
                            args.per_modality_dependence_margin,
                        )
                        loss = loss + args.per_modality_dependence_weight * modality_dependence
                        validation_modality_dependence_losses.append(
                            float(modality_dependence.detach().cpu())
                        )
                validation_losses.append(float(loss.detach().cpu()))
                for key in ("affect", "edge", "relation"):
                    validation_outputs[key].append(output[key].float().cpu().numpy())
                for key in ("affect", "affect_mask", "presence", "relation"):
                    validation_targets[key].append(batch_target[key].cpu().numpy())
        train_loss, validation_loss = float(np.mean(losses)), float(np.mean(validation_losses))
        validation_output = {
            key: np.concatenate(value) for key, value in validation_outputs.items()
        }
        validation_target = {
            key: np.concatenate(value) for key, value in validation_targets.items()
        }
        balanced_score, balanced_parts = balanced_validation_score(
            validation_output, validation_target
        )
        validation_modality_dependence = (
            float(np.mean(validation_modality_dependence_losses))
            if validation_modality_dependence_losses else 0.0
        )
        if args.selection_metric == "loss":
            selection_value = -validation_loss
        elif args.selection_metric == "balanced_top1_modality":
            selection_value = (
                balanced_score
                - args.selection_dependence_weight * validation_modality_dependence
            )
        else:
            selection_value = balanced_score
        epoch_record = {
            "modality": name, "epoch": epoch, "train_loss": train_loss,
            "validation_loss": validation_loss, "learning_rate": optimizer.param_groups[0]["lr"],
            "validation_balanced_score": balanced_score,
            "validation_modality_dependence_loss": validation_modality_dependence,
            "validation_selection_value": selection_value,
            **{f"validation_{key}": value for key, value in balanced_parts.items()},
        }
        epoch_record.update({
            f"train_{key}": float(np.mean(value))
            for key, value in component_losses.items()
        })
        history.append(epoch_record)
        if selection_value > best_selection + args.min_delta:
            best_selection = selection_value
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        scheduler.step()
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("training did not produce a finite validation checkpoint")
    model.load_state_dict(best_state)
    torch.save({
        "state_dict": best_state, "architecture": "cross_subject_temporal_graph_transformer",
        "modality": name, "input_dims": [value.shape[1] for value in arrays],
        "subjects": subjects, "arguments": vars(args),
        "affect_labels": AFFECT_LABELS, "relation_types": RELATION_TYPES,
    }, output_dir / "checkpoints" / f"{name}_best.pt")

    validation_subset = indices["validation"]
    validation_output = predict(
        model, features, subject_indices, validation_subset, metadata, args.batch_size, device
    )
    validation_selected = target_indices_np[validation_subset]
    validation_target = {
        key: value[validation_selected] for key, value in target_arrays.items()
        if key not in {"index_by_id", "video_index"}
    }
    validation_target["video_index"] = target_arrays["video_index"][validation_selected]
    thresholds = tune_thresholds(validation_output, validation_target)

    metrics, rank_rows = [], []
    for split in ("validation", "test"):
        subset = indices[split]
        output = validation_output if split == "validation" else predict(
            model, features, subject_indices, subset, metadata, args.batch_size, device
        )
        selected = target_indices_np[subset]
        target = {
            key: value[selected] for key, value in target_arrays.items() if key != "index_by_id"
        }
        query_ids = [str(metadata[index]["video_id"]).zfill(6) for index in subset]
        individual, ranks = evaluate(
            output, target, query_ids, semantic_by_id, sorted(set(query_ids)), thresholds
        )
        metrics.append({"modality": name, "split": split, "level": "individual", **individual})
        consensus_output, consensus_target, consensus_ids = consensus_view(output, target, query_ids)
        consensus, _ = evaluate(
            consensus_output, consensus_target, consensus_ids, semantic_by_id,
            consensus_ids, thresholds,
        )
        metrics.append({"modality": name, "split": split, "level": "cross_subject_consensus", **consensus})
        for index, rank in zip(subset, ranks):
            row = metadata[int(index)]
            rank_rows.append({
                "modality": name, "split": split, "subject": row["subject"],
                "video_id": str(row["video_id"]).zfill(6), "rank": int(rank),
            })
    counts = {split: int(len(value)) for split, value in indices.items()}
    elapsed = time.perf_counter() - started
    del features, targets, model, optimizer
    torch.cuda.empty_cache()
    return metrics, rank_rows, history, counts, elapsed, thresholds


def render_figures(metrics, history, output_dir):
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    history_frame = pd.DataFrame(history)
    metrics_frame = pd.DataFrame(metrics)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for modality, group in history_frame.groupby("modality"):
        axes[0].plot(group["epoch"], group["train_loss"], label=f"{modality} train")
        axes[0].plot(group["epoch"], group["validation_loss"], "--", label=f"{modality} val")
    axes[0].set(title="Cross-subject graph Transformer", xlabel="Epoch", ylabel="Loss")
    axes[0].legend(fontsize=8)
    test = metrics_frame[(metrics_frame["split"] == "test") &
                         (metrics_frame["level"] == "individual")]
    long = test.melt(
        id_vars=["modality"],
        value_vars=["node_count_macro_f1", "affect_macro_f1", "relation_e2e_macro_f1"],
        var_name="target", value_name="score",
    )
    sns.barplot(data=long, x="modality", y="score", hue="target", ax=axes[1])
    axes[1].set(title="Individual-level test graph prediction", xlabel="", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "figures" / "training_and_graph_metrics.png", dpi=240)
    figure.savefig(output_dir / "figures" / "training_and_graph_metrics.pdf")
    plt.close(figure)


def run(args):
    import pandas as pd
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer

    started = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is required unless --allow-cpu is set")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graphs, args.graph_reference = load_graph_reference(
        args.graph_targets_jsonl, getattr(args, "graph_target_release", None)
    )
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    for child in ("tables", "figures", "reports", "checkpoints"):
        (args.output_dir / child).mkdir(parents=True, exist_ok=False)

    caches = {}
    for modality in ("eeg", "fmri"):
        features, metadata = load_feature_cache(args.feature_cache_dir / f"{modality}_features.npz")
        caches[modality] = filter_annotated(features, metadata, graphs)
    train_ids = sorted({
        str(row["video_id"]).zfill(6) for _, metadata in caches.values()
        for row in metadata if row["split"] == "train"
    })
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 4), min_df=2,
        max_features=args.semantic_dim, sublinear_tf=True, norm="l2",
    )
    vectorizer.fit([graph_text(graphs[clip_id]) for clip_id in train_ids])
    ordered_ids = sorted(graphs)
    semantic = vectorizer.transform([
        graph_text(graphs[clip_id]) for clip_id in ordered_ids
    ]).toarray().astype(np.float32)
    target_arrays = build_graph_arrays(graphs, semantic, ordered_ids)
    semantic_by_id = {clip_id: semantic[index] for index, clip_id in enumerate(ordered_ids)}

    modes = {"eeg": ([caches["eeg"][0]], caches["eeg"][1]),
             "fmri": ([caches["fmri"][0]], caches["fmri"][1])}
    modes["fusion"] = fusion_arrays(
        caches["eeg"][0], caches["eeg"][1], caches["fmri"][0], caches["fmri"][1]
    )
    all_metrics, all_ranks, all_history = [], [], []
    counts, seconds, thresholds = {}, {}, {}
    for modality in args.modalities:
        result = run_modality(
            modality, *modes[modality], target_arrays, semantic_by_id,
            args.output_dir, args, device,
        )
        metrics, ranks, history, count, elapsed, frozen = result
        all_metrics.extend(metrics); all_ranks.extend(ranks); all_history.extend(history)
        counts[modality] = count; seconds[modality] = elapsed; thresholds[modality] = frozen
    pd.DataFrame(all_metrics).to_csv(args.output_dir / "tables" / "metrics.csv", index=False)
    pd.DataFrame(all_ranks).to_csv(args.output_dir / "tables" / "retrieval_ranks.csv", index=False)
    pd.DataFrame(all_history).to_csv(args.output_dir / "tables" / "training_curves.csv", index=False)
    render_figures(all_metrics, all_history, args.output_dir)
    innovations = ["modality-specific neuro-tokenization"]
    if args.eeg_adapter_dim:
        innovations.append("trainable residual adapter on cached EEG features; backbone frozen")
    if args.shared_private:
        innovations.append("experimental shared/private factorization; disentanglement not guaranteed")
    if args.cross_subject_weight > 0:
        innovations.append("same-stimulus cross-subject contrastive alignment")
    if args.consistency_weight > 0:
        innovations.append("cross-subject structured graph consensus regularization")
    if args.per_modality_dependence_weight > 0:
        innovations.append("worst-modality leave-one-out neural evidence constraint")
    if not args.disable_reliability_gate:
        innovations.append("sample-wise modality reliability gating")
    effective_affect_focal = (
        args.affect_focal_gamma
        if args.affect_focal_gamma is not None else args.focal_gamma
    )
    effective_relation_focal = (
        args.relation_focal_gamma
        if args.relation_focal_gamma is not None else args.focal_gamma
    )
    if effective_affect_focal > 0 or effective_relation_focal > 0:
        innovations.append("tail-aware focal conditional classification")
    innovations.extend([
        "actor-query and time-query hierarchical graph decoding",
        "low-rank directed relation pairing",
    ])
    summary = {
        "status": "complete", "scope": "cross_subject_hierarchical_temporal_graph_transformer",
        "innovations": innovations,
        "graph_reference": args.graph_reference,
        "graph_targets": len(graphs), "modalities": args.modalities,
        "sample_counts": counts, "modality_seconds": seconds,
        "validation_tuned_thresholds": thresholds,
        "elapsed_seconds": time.time() - started, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "metrics": all_metrics,
    }
    (args.output_dir / "reports" / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "reports" / "README.md").write_text(
        "# Cross-subject hierarchical temporal graph Transformer\n\n"
        "This is the actor-query/time-query graph model, not the MLP baseline.\n\n"
        "```text\n" + pd.DataFrame(all_metrics).to_string(index=False) + "\n```\n",
        encoding="utf-8",
    )
    return args.output_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-cache-dir", required=True, type=Path)
    parser.add_argument("--graph-targets-jsonl", required=True, type=Path)
    parser.add_argument("--graph-target-release", choices=tuple(GRAPH_RELEASE_SHA256),
                        help="Require the specified reference SHA-256 before starting")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--modalities", nargs="+", choices=("eeg", "fmri", "fusion"),
                        default=["eeg", "fmri", "fusion"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--semantic-dim", type=int, default=512)
    parser.add_argument("--encoder-layers", type=int, default=3)
    parser.add_argument("--decoder-layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--relation-rank", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--modality-dropout", type=float, default=0.10)
    parser.add_argument("--cross-subject-weight", type=float, default=0.20)
    parser.add_argument("--consistency-weight", type=float, default=0.20)
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--affect-focal-gamma", type=float)
    parser.add_argument("--relation-focal-gamma", type=float)
    parser.add_argument("--disable-subject-film", action="store_true")
    parser.add_argument("--disable-reliability-gate", action="store_true")
    parser.add_argument("--eeg-adapter-dim", type=int, default=0,
                        help="Residual adapter on EEG features, not backbone fine-tuning")
    parser.add_argument("--shared-private", action="store_true")
    parser.add_argument("--max-positive-weight", type=float, default=10.0,
                        help="Cap class balancing to prevent rare-label overprediction.")
    parser.add_argument("--class-weight-power", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--balanced-group-sampling", action="store_true")
    parser.add_argument("--sampling-power", type=float, default=0.5)
    parser.add_argument("--sampling-cap", type=float, default=4.0)
    parser.add_argument("--input-dependence-weight", type=float, default=0.0)
    parser.add_argument("--input-dependence-margin", type=float, default=0.10)
    parser.add_argument("--per-modality-dependence-weight", type=float, default=0.0)
    parser.add_argument("--per-modality-dependence-margin", type=float, default=0.05)
    parser.add_argument("--selection-dependence-weight", type=float, default=0.5)
    parser.add_argument("--selection-metric", choices=(
                            "loss", "balanced_top1", "balanced_top1_modality"),
                        default="loss")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--smoke-limit-per-split", type=int, default=0,
                        help="Unique clips per split; all viewers of chosen clips are retained.")
    parser.add_argument("--feature-normalization", choices=("none", "subject_train_zscore"),
                        default="subject_train_zscore")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    output = run(parse_args(argv))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

