"""Slot-based brain-to-SECI graph baseline over cached EEG/fMRI features."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from .structured_gpu_baseline import (
    binary_f1,
    filter_annotated,
    fusion_arrays,
    load_feature_cache,
    macro_f1,
    retrieval_metrics,
)


MAX_ACTORS = 6
TIME_BINS = 5
AFFECT_LABELS = (
    "neutral", "joy", "amusement", "sadness", "anger", "fear_anxiety",
    "surprise", "disgust", "embarrassment", "confusion", "concern", "other",
    "uncertain", "not_observable",
)
RELATION_TYPES = (
    "attention", "communication", "physical_contact", "support", "conflict",
    "cooperation", "proximity", "shared_activity", "other",
)


GRAPH_RELEASE_SHA256 = {
    "v1": "93ecf1d8434f669b16b7b9c2f7cd1fbd7c1e272e850202679ea80ff5fcb705fd",
    "v2": "1a7476e6bded73d71278df0cbf82dff0c06e0809b11dc0a826748f9832e16022",
}


def load_graph_reference(path: Path, expected_release: str | None = None) -> tuple[dict, dict]:
    """Read and fingerprint the same bytes, optionally requiring a specific reference."""
    digest = hashlib.sha256()
    graphs: dict[str, dict] = {}
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            clip_id = str(row["clip_id"]).zfill(6)
            graph = row.get("graph")
            if not isinstance(graph, dict) or graph.get("clip_id") != clip_id:
                raise ValueError(f"malformed graph target row: {clip_id}")
            if clip_id in graphs:
                raise ValueError(f"duplicate graph target: {clip_id}")
            graphs[clip_id] = graph
    if not graphs:
        raise ValueError("graph target file contains no records")
    sha256 = digest.hexdigest()
    release = next((name for name, known in GRAPH_RELEASE_SHA256.items() if known == sha256), "custom")
    if expected_release is not None and expected_release != release:
        raise ValueError(f"{path}: expected graph reference {expected_release}, found {release} ({sha256})")
    return graphs, {"release": release, "sha256": sha256, "path": str(path.resolve()), "clips": len(graphs)}


def load_graph_targets(path: Path) -> dict[str, dict]:
    graphs, _ = load_graph_reference(path)
    return graphs


def graph_text(graph: dict) -> str:
    parts = [item["description"] for item in graph["scene"]]
    for character in graph["characters"]:
        parts.append(character["description"])
        for affect in character["affect"]:
            parts.extend((affect["label"], affect["evidence"]))
    for segment in graph["speech_segments"]:
        if segment.get("transcript"):
            parts.append(segment["transcript"])
    for relation in graph["relations"]:
        parts.extend((relation["type"], relation["value"], relation["evidence"]))
    return "。".join(str(part).strip() for part in parts if str(part).strip())


def build_graph_arrays(graphs: dict[str, dict], semantic: np.ndarray, ordered_ids: list[str]):
    count = len(ordered_ids)
    node_count = np.zeros(count, dtype=np.int64)
    presence = np.zeros((count, MAX_ACTORS, TIME_BINS), dtype=np.float32)
    affect = np.zeros((count, MAX_ACTORS, TIME_BINS, len(AFFECT_LABELS)), dtype=np.float32)
    affect_mask = np.zeros((count, MAX_ACTORS, TIME_BINS), dtype=np.float32)
    intensity = np.full((count, MAX_ACTORS, TIME_BINS), -1.0, dtype=np.float32)
    relation = np.zeros(
        (count, MAX_ACTORS, MAX_ACTORS, TIME_BINS, len(RELATION_TYPES)), dtype=np.float32
    )
    speech = np.zeros((count, TIME_BINS), dtype=np.float32)
    affect_index = {label: index for index, label in enumerate(AFFECT_LABELS)}
    relation_index = {label: index for index, label in enumerate(RELATION_TYPES)}
    for row_index, clip_id in enumerate(ordered_ids):
        graph = graphs[clip_id]
        if len(graph["characters"]) > MAX_ACTORS:
            raise ValueError(f"{clip_id}: {len(graph['characters'])} actors exceed MAX_ACTORS={MAX_ACTORS}")
        node_count[row_index] = len(graph["characters"])
        for actor_index, character in enumerate(graph["characters"]):
            for start, end in character["presence"]:
                presence[row_index, actor_index, start:end] = 1
            for item in character["affect"]:
                start, end = item["span"]
                affect[row_index, actor_index, start:end, affect_index[item["label"]]] = 1
                affect_mask[row_index, actor_index, start:end] = 1
                if item["intensity"] is not None:
                    existing = intensity[row_index, actor_index, start:end]
                    intensity[row_index, actor_index, start:end] = np.maximum(
                        existing, float(item["intensity"])
                    )
        for item in graph["relations"]:
            source = int(item["source"][1:]) - 1
            target = int(item["target"][1:]) - 1
            start, end = item["span"]
            relation[row_index, source, target, start:end, relation_index[item["type"]]] = 1
        for item in graph["speech_segments"]:
            start, end = item["span"]
            speech[row_index, start:end] = 1
    return {
        "semantic": semantic.astype(np.float32, copy=False),
        "video_index": np.arange(count, dtype=np.int64),
        "node_count": node_count,
        "presence": presence,
        "affect": affect,
        "affect_mask": affect_mask,
        "intensity": intensity,
        "relation": relation,
        "speech": speech,
        "index_by_id": {clip_id: index for index, clip_id in enumerate(ordered_ids)},
    }


def build_model(input_dims: list[int], hidden_dim: int, semantic_dim: int, dropout: float):
    import torch
    from torch import nn

    class ModalityEncoder(nn.Module):
        def __init__(self, input_dim: int):
            super().__init__()
            self.layers = nn.Sequential(
                nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            )

        def forward(self, value):
            return self.layers(value)

    class BrainGraphDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoders = nn.ModuleList(ModalityEncoder(value) for value in input_dims)
            joined = hidden_dim * len(input_dims)
            self.fusion = nn.Sequential(
                nn.LayerNorm(joined), nn.Linear(joined, hidden_dim), nn.GELU(), nn.Dropout(dropout)
            )
            self.semantic = nn.Linear(hidden_dim, semantic_dim)
            self.node_count = nn.Linear(hidden_dim, MAX_ACTORS + 1)
            self.presence = nn.Linear(hidden_dim, MAX_ACTORS * TIME_BINS)
            self.affect = nn.Linear(hidden_dim, MAX_ACTORS * TIME_BINS * len(AFFECT_LABELS))
            self.intensity = nn.Linear(hidden_dim, MAX_ACTORS * TIME_BINS)
            self.relation = nn.Linear(
                hidden_dim, MAX_ACTORS * MAX_ACTORS * TIME_BINS * len(RELATION_TYPES)
            )
            self.speech = nn.Linear(hidden_dim, TIME_BINS)

        def forward(self, *values):
            hidden = self.fusion(torch.cat(
                [encoder(value) for encoder, value in zip(self.encoders, values)], dim=-1
            ))
            batch = hidden.shape[0]
            return {
                "semantic": nn.functional.normalize(self.semantic(hidden), dim=-1),
                "node_count": self.node_count(hidden),
                "presence": self.presence(hidden).reshape(batch, MAX_ACTORS, TIME_BINS),
                "affect": self.affect(hidden).reshape(
                    batch, MAX_ACTORS, TIME_BINS, len(AFFECT_LABELS)
                ),
                "intensity": self.intensity(hidden).reshape(batch, MAX_ACTORS, TIME_BINS),
                "relation": self.relation(hidden).reshape(
                    batch, MAX_ACTORS, MAX_ACTORS, TIME_BINS, len(RELATION_TYPES)
                ),
                "speech": self.speech(hidden),
            }

    return BrainGraphDecoder()


def _safe_pos_weight(values, mask=None, cap=30.0):
    import torch

    if mask is not None:
        values = values[mask]
    if values.ndim == 1:
        positives = values.sum().clamp_min(1)
        negatives = values.numel() - positives
    else:
        reduce = tuple(range(values.ndim - 1))
        positives = values.sum(dim=reduce).clamp_min(1)
        negatives = values.shape[:-1].numel() - positives
    return (negatives / positives).clamp(0.25, cap)


def class_weights(targets, training_target_indices):
    import torch

    idx = torch.as_tensor(training_target_indices, device=targets["node_count"].device)
    counts = torch.bincount(targets["node_count"][idx], minlength=MAX_ACTORS + 1).float().clamp_min(1)
    count_weight = counts.sum() / ((MAX_ACTORS + 1) * counts)
    count_weight /= count_weight.mean()
    affect_values = targets["affect"][idx]
    affect_mask = targets["affect_mask"][idx].bool().unsqueeze(-1).expand_as(affect_values)
    presence_values = targets["presence"][idx]
    actor_present = presence_values.bool()
    pair_mask = (
        actor_present[:, :, None, :] & actor_present[:, None, :, :]
    )
    diagonal = torch.eye(MAX_ACTORS, dtype=torch.bool, device=pair_mask.device)[None, :, :, None]
    relation_values = targets["relation"][idx]
    relation_mask = (pair_mask & ~diagonal).unsqueeze(-1).expand_as(relation_values)
    return {
        "node_count": count_weight,
        "presence": _safe_pos_weight(presence_values.flatten(), cap=20.0),
        "affect": _safe_pos_weight(affect_values[affect_mask].reshape(-1, len(AFFECT_LABELS))),
        "relation": _safe_pos_weight(
            relation_values[relation_mask].reshape(-1, len(RELATION_TYPES)), cap=40.0
        ),
        "speech": _safe_pos_weight(targets["speech"][idx].flatten(), cap=20.0),
    }


def graph_loss(outputs, target, weights):
    import torch
    from torch.nn import functional as functional

    cosine = 1.0 - functional.cosine_similarity(outputs["semantic"], target["semantic"], dim=-1).mean()
    logits = outputs["semantic"] @ target["semantic"].T / 0.07
    positives = target["video_index"][:, None].eq(target["video_index"][None, :])
    positive_logits = logits.masked_fill(~positives, torch.finfo(logits.dtype).min)
    contrastive = -(torch.logsumexp(positive_logits, dim=1) - torch.logsumexp(logits, dim=1)).mean()
    semantic = cosine + 0.1 * contrastive
    node_count = functional.cross_entropy(
        outputs["node_count"], target["node_count"], weight=weights["node_count"]
    )
    presence = functional.binary_cross_entropy_with_logits(
        outputs["presence"], target["presence"], pos_weight=weights["presence"]
    )
    affect_mask = target["affect_mask"].bool().unsqueeze(-1).expand_as(target["affect"])
    affect_raw = functional.binary_cross_entropy_with_logits(
        outputs["affect"], target["affect"], pos_weight=weights["affect"], reduction="none"
    )
    affect = affect_raw[affect_mask].mean()
    intensity_mask = target["intensity"] >= 0
    intensity = functional.smooth_l1_loss(
        outputs["intensity"][intensity_mask], target["intensity"][intensity_mask]
    )
    actor_present = target["presence"].bool()
    pair_mask = actor_present[:, :, None, :] & actor_present[:, None, :, :]
    diagonal = torch.eye(MAX_ACTORS, dtype=torch.bool, device=pair_mask.device)[None, :, :, None]
    relation_mask = (pair_mask & ~diagonal).unsqueeze(-1).expand_as(target["relation"])
    relation_raw = functional.binary_cross_entropy_with_logits(
        outputs["relation"], target["relation"], pos_weight=weights["relation"], reduction="none"
    )
    relation = relation_raw[relation_mask].mean()
    speech = functional.binary_cross_entropy_with_logits(
        outputs["speech"], target["speech"], pos_weight=weights["speech"]
    )
    total = (
        semantic + 0.25 * node_count + 0.20 * presence + 0.40 * affect
        + 0.10 * intensity + 0.35 * relation + 0.10 * speech
    )
    return total, {
        "semantic_loss": semantic.detach(), "node_count_loss": node_count.detach(),
        "presence_loss": presence.detach(), "affect_loss": affect.detach(),
        "intensity_loss": intensity.detach(), "relation_loss": relation.detach(),
        "speech_loss": speech.detach(),
    }


def _batches(indices, batch_size, shuffle, device):
    import torch

    value = torch.as_tensor(indices, dtype=torch.long, device=device)
    if shuffle:
        value = value[torch.randperm(len(value), device=device)]
    return value.split(batch_size)


def _targets_for_batch(targets, target_indices):
    return {key: value[target_indices] for key, value in targets.items()}


def _predict(model, features, indices, batch_size, device):
    import torch

    collected = {key: [] for key in (
        "semantic", "node_count", "presence", "affect", "intensity", "relation", "speech"
    )}
    model.eval()
    with torch.no_grad():
        for batch in _batches(indices, batch_size, False, device):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(*(value[batch] for value in features))
            for key, value in output.items():
                collected[key].append(value.float().cpu().numpy())
    return {key: np.concatenate(value) for key, value in collected.items()}


def _subject_train_zscore(features, metadata, train_indices, device, chunk_size=1024):
    """Fit per-feature normalization on each subject's training rows only."""
    import torch

    subjects = np.asarray([str(row["subject"]) for row in metadata])
    train_set = np.zeros(len(metadata), dtype=bool)
    train_set[np.asarray(train_indices)] = True
    for tensor in features:
        for subject in sorted(set(subjects)):
            fit = np.flatnonzero((subjects == subject) & train_set)
            apply = np.flatnonzero(subjects == subject)
            if len(fit) == 0:
                raise ValueError(f"subject {subject} has no training rows for normalization")
            fit_index = torch.as_tensor(fit, dtype=torch.long, device=device)
            mean = tensor[fit_index].mean(dim=0)
            std = tensor[fit_index].std(dim=0, unbiased=False).clamp_min(1e-5)
            for start in range(0, len(apply), chunk_size):
                index = torch.as_tensor(
                    apply[start:start + chunk_size], dtype=torch.long, device=device
                )
                tensor[index] = (tensor[index] - mean) / std
    return features


def _multilabel_scores(truth: np.ndarray, prediction: np.ndarray):
    per_label = []
    for label in range(truth.shape[-1]):
        per_label.append(binary_f1(truth[..., label].reshape(-1), prediction[..., label].reshape(-1)))
    return float(np.mean(per_label)), binary_f1(truth.reshape(-1), prediction.reshape(-1))


def _top1_scores(truth: np.ndarray, probability: np.ndarray):
    """Score the near-categorical targets without validation-threshold artifacts."""
    prediction = np.eye(truth.shape[-1], dtype=bool)[probability.argmax(axis=-1)]
    per_label = [
        binary_f1(truth[..., label].reshape(-1), prediction[..., label].reshape(-1))
        for label in range(truth.shape[-1])
    ]
    supported = [
        score for label, score in enumerate(per_label)
        if truth[..., label].any()
    ]
    return float(np.mean(per_label)), float(np.mean(supported)) if supported else 0.0


def _quadratic_weighted_kappa(truth: np.ndarray, prediction: np.ndarray) -> float:
    truth = np.clip(np.rint(truth), 0, 5).astype(int)
    prediction = np.clip(np.rint(prediction), 0, 5).astype(int)
    matrix = np.zeros((6, 6), dtype=np.float64)
    for left, right in zip(truth, prediction):
        matrix[left, right] += 1
    if matrix.sum() == 0:
        return float("nan")
    expected = np.outer(matrix.sum(axis=1), matrix.sum(axis=0)) / matrix.sum()
    weights = ((np.arange(6)[:, None] - np.arange(6)[None, :]) ** 2) / 25.0
    denominator = float((weights * expected).sum())
    return float(1.0 - (weights * matrix).sum() / denominator) if denominator else 0.0


def _calibration(probability: np.ndarray, truth: np.ndarray, bins: int = 10):
    probability = probability.reshape(-1)
    truth = truth.reshape(-1)
    brier = float(np.mean((probability - truth) ** 2))
    ece = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        mask = (probability >= low) & (probability < high if index < bins - 1 else probability <= high)
        if mask.any():
            ece += mask.mean() * abs(float(probability[mask].mean() - truth[mask].mean()))
    return float(ece), brier


def _best_binary_threshold(probability: np.ndarray, truth: np.ndarray) -> float:
    truth = truth.astype(int).reshape(-1)
    probability = probability.reshape(-1)
    if truth.sum() == 0:
        return 0.5
    candidates = np.linspace(0.05, 0.95, 19)
    scores = [binary_f1(truth, (probability >= value).astype(int)) for value in candidates]
    return float(candidates[int(np.argmax(scores))])


def tune_thresholds(output, target):
    presence_prob = 1 / (1 + np.exp(-output["presence"]))
    affect_prob = 1 / (1 + np.exp(-output["affect"]))
    relation_prob = 1 / (1 + np.exp(-output["relation"]))
    speech_prob = 1 / (1 + np.exp(-output["speech"]))
    presence_true = target["presence"].astype(bool)
    affect_true = target["affect"].astype(bool)
    affect_mask = target["affect_mask"].astype(bool)
    pair_mask = presence_true[:, :, None, :] & presence_true[:, None, :, :]
    pair_mask &= ~np.eye(MAX_ACTORS, dtype=bool)[None, :, :, None]
    relation_true = target["relation"].astype(bool)
    return {
        "presence": _best_binary_threshold(presence_prob, presence_true),
        "affect": [
            _best_binary_threshold(
                affect_prob[..., index][affect_mask], affect_true[..., index][affect_mask]
            ) for index in range(len(AFFECT_LABELS))
        ],
        "relation": [
            _best_binary_threshold(
                relation_prob[..., index][pair_mask], relation_true[..., index][pair_mask]
            ) for index in range(len(RELATION_TYPES))
        ],
        "speech": _best_binary_threshold(speech_prob, target["speech"]),
    }


def evaluate(output, target, query_ids, semantic_by_id, candidate_ids, thresholds=None):
    thresholds = thresholds or {
        "presence": 0.5, "affect": [0.5] * len(AFFECT_LABELS),
        "relation": [0.5] * len(RELATION_TYPES), "speech": 0.5,
    }
    retrieval, ranks = retrieval_metrics(output["semantic"], query_ids, semantic_by_id, candidate_ids)
    node_true = target["node_count"]
    node_pred = output["node_count"].argmax(axis=1)
    presence_prob = 1 / (1 + np.exp(-output["presence"]))
    presence_pred = presence_prob >= thresholds["presence"]
    presence_true = target["presence"].astype(bool)
    unions = np.logical_or(presence_true, presence_pred).sum(axis=-1)
    intersections = np.logical_and(presence_true, presence_pred).sum(axis=-1)
    temporal_iou = float(np.mean(intersections[unions > 0] / unions[unions > 0])) if np.any(unions > 0) else 0.0

    affect_prob = 1 / (1 + np.exp(-output["affect"]))
    affect_pred = affect_prob >= np.asarray(thresholds["affect"])
    affect_true = target["affect"].astype(bool)
    affect_mask = target["affect_mask"].astype(bool)
    affect_macro, affect_micro = _multilabel_scores(
        affect_true[affect_mask], affect_pred[affect_mask]
    )
    affect_top1_all, affect_top1_supported = _top1_scores(
        affect_true[affect_mask], affect_prob[affect_mask]
    )
    intensity_mask = target["intensity"] >= 0
    intensity_true = target["intensity"][intensity_mask]
    intensity_pred = np.clip(output["intensity"][intensity_mask], 0, 5)

    actor_present = presence_true
    pair_mask = actor_present[:, :, None, :] & actor_present[:, None, :, :]
    diagonal = np.eye(MAX_ACTORS, dtype=bool)[None, :, :, None]
    pair_mask &= ~diagonal
    relation_prob = 1 / (1 + np.exp(-output["relation"]))
    relation_pred = relation_prob >= np.asarray(thresholds["relation"])
    relation_true = target["relation"].astype(bool)
    relation_macro, relation_micro = _multilabel_scores(
        relation_true[pair_mask], relation_pred[pair_mask]
    )
    true_edge = relation_true.any(axis=-1) & pair_mask
    relation_top1_all, relation_top1_supported = _top1_scores(
        relation_true[true_edge], relation_prob[true_edge]
    ) if true_edge.any() else (0.0, 0.0)
    speech_prob = 1 / (1 + np.exp(-output["speech"]))
    speech_true = target["speech"].astype(int)
    speech_pred = (speech_prob >= thresholds["speech"]).astype(int)
    predicted_pair = presence_pred[:, :, None, :] & presence_pred[:, None, :, :]
    predicted_pair &= ~diagonal
    relation_e2e_pred = relation_pred & predicted_pair[..., None]
    relation_e2e_macro, relation_e2e_micro = _multilabel_scores(
        relation_true[pair_mask], relation_e2e_pred[pair_mask]
    )

    calibration_probs = np.concatenate((
        presence_prob.reshape(-1), affect_prob[affect_mask].reshape(-1),
        relation_prob[pair_mask].reshape(-1), speech_prob.reshape(-1),
    ))
    calibration_truth = np.concatenate((
        presence_true.reshape(-1), affect_true[affect_mask].reshape(-1),
        relation_true[pair_mask].reshape(-1), speech_true.reshape(-1),
    )).astype(float)
    ece, brier = _calibration(calibration_probs, calibration_truth)
    metrics = {
        **retrieval,
        "semantic_cosine": float(np.mean(np.sum(output["semantic"] * target["semantic"], axis=1))),
        "node_count_accuracy": float(np.mean(node_true == node_pred)),
        "node_count_macro_f1": macro_f1(node_true, node_pred, MAX_ACTORS + 1),
        "node_presence_f1": binary_f1(presence_true.reshape(-1), presence_pred.reshape(-1)),
        "temporal_presence_iou": temporal_iou,
        "affect_macro_f1": affect_macro, "affect_micro_f1": affect_micro,
        "affect_top1_macro_f1": affect_top1_all,
        "affect_top1_supported_macro_f1": affect_top1_supported,
        "intensity_mae": float(np.mean(np.abs(intensity_true - intensity_pred))),
        "intensity_qwk": _quadratic_weighted_kappa(intensity_true, intensity_pred),
        "relation_macro_f1": relation_macro, "relation_micro_f1": relation_micro,
        "relation_type_top1_macro_f1": relation_top1_all,
        "relation_type_top1_supported_macro_f1": relation_top1_supported,
        "relation_e2e_macro_f1": relation_e2e_macro,
        "relation_e2e_micro_f1": relation_e2e_micro,
        "speech_f1": binary_f1(speech_true.reshape(-1), speech_pred.reshape(-1)),
        "calibration_ece": ece, "calibration_brier": brier,
    }
    return metrics, ranks


def run_modality(name, arrays, metadata, target_arrays, semantic_by_id, output_dir, args, device):
    import torch

    splits = np.asarray([row["split"] for row in metadata])
    indices = {split: np.flatnonzero(splits == split) for split in ("train", "validation", "test")}
    if args.smoke_limit_per_split:
        rng = np.random.default_rng(args.seed)
        indices = {
            split: np.sort(rng.choice(value, min(len(value), args.smoke_limit_per_split), replace=False))
            for split, value in indices.items()
        }
    features = [torch.from_numpy(np.ascontiguousarray(value)).to(device) for value in arrays]
    if args.feature_normalization == "subject_train_zscore":
        features = _subject_train_zscore(features, metadata, indices["train"], device)
    target_indices_np = np.asarray([
        target_arrays["index_by_id"][str(row["video_id"]).zfill(6)] for row in metadata
    ], dtype=np.int64)
    target_indices = torch.from_numpy(target_indices_np).to(device)
    targets = {
        key: torch.from_numpy(np.ascontiguousarray(value)).to(device)
        for key, value in target_arrays.items() if key != "index_by_id"
    }
    weights = class_weights(targets, target_indices_np[indices["train"]])
    model = build_model([value.shape[1] for value in arrays], args.hidden_dim,
                        targets["semantic"].shape[1], args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    best_state, best_validation, stale = None, math.inf, 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in _batches(indices["train"], args.batch_size, True, device):
            optimizer.zero_grad(set_to_none=True)
            selected = target_indices[batch]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(*(value[batch] for value in features))
                loss, _ = graph_loss(output, _targets_for_batch(targets, selected), weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        validation_losses = []
        with torch.no_grad():
            for batch in _batches(indices["validation"], args.batch_size, False, device):
                selected = target_indices[batch]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    output = model(*(value[batch] for value in features))
                    loss, _ = graph_loss(output, _targets_for_batch(targets, selected), weights)
                validation_losses.append(float(loss.detach().cpu()))
        train_loss, validation_loss = float(np.mean(losses)), float(np.mean(validation_losses))
        history.append({
            "modality": name, "epoch": epoch, "train_loss": train_loss,
            "validation_loss": validation_loss, "learning_rate": optimizer.param_groups[0]["lr"],
        })
        if validation_loss < best_validation - args.min_delta:
            best_validation = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        scheduler.step()
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    torch.save({
        "state_dict": best_state, "modality": name, "input_dims": [value.shape[1] for value in arrays],
        "graph_reference": getattr(args, "graph_reference", None),
        "hidden_dim": args.hidden_dim, "semantic_dim": targets["semantic"].shape[1],
        "max_actors": MAX_ACTORS, "affect_labels": AFFECT_LABELS,
        "relation_types": RELATION_TYPES,
    }, output_dir / "checkpoints" / f"{name}_best.pt")

    validation_subset = indices["validation"]
    validation_output = _predict(model, features, validation_subset, args.batch_size, device)
    validation_selected = target_indices_np[validation_subset]
    validation_target = {
        key: value[validation_selected] for key, value in target_arrays.items() if key != "index_by_id"
    }
    thresholds = tune_thresholds(validation_output, validation_target)

    metrics, rank_rows = [], []
    for split in ("validation", "test"):
        subset = indices[split]
        output = validation_output if split == "validation" else _predict(
            model, features, subset, args.batch_size, device
        )
        selected_np = target_indices_np[subset]
        target = {key: value[selected_np] for key, value in target_arrays.items() if key != "index_by_id"}
        query_ids = [str(metadata[index]["video_id"]).zfill(6) for index in subset]
        candidate_ids = sorted(set(query_ids))
        record, ranks = evaluate(
            output, target, query_ids, semantic_by_id, candidate_ids, thresholds=thresholds
        )
        metrics.append({"modality": name, "split": split, **record})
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


def render_figures(metrics_frame, history_frame, ranks_frame, output_dir):
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for modality, group in history_frame.groupby("modality"):
        axes[0].plot(group["epoch"], group["train_loss"], label=f"{modality} train")
        axes[0].plot(group["epoch"], group["validation_loss"], linestyle="--", label=f"{modality} val")
    axes[0].set(title="Brain-to-graph training curves", xlabel="Epoch", ylabel="Weighted loss")
    axes[0].legend(fontsize=8)
    test = metrics_frame[metrics_frame["split"] == "test"].set_index("modality")
    test[["node_presence_f1", "affect_macro_f1", "relation_macro_f1", "speech_f1"]].plot.bar(ax=axes[1])
    axes[1].set(title="Test graph prediction", xlabel="Modality", ylabel="Score", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "figures" / "training_and_graph_metrics.png", dpi=220)
    figure.savefig(output_dir / "figures" / "training_and_graph_metrics.pdf")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    for modality, group in ranks_frame[ranks_frame["split"] == "test"].groupby("modality"):
        values = np.sort(group["rank"].to_numpy())
        axis.plot(values, np.arange(1, len(values) + 1) / len(values), label=modality)
    axis.set(title="Test graph-retrieval rank CDF", xlabel="Rank (lower is better)", ylabel="Cumulative fraction")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "figures" / "retrieval_rank_cdf.png", dpi=220)
    figure.savefig(output_dir / "figures" / "retrieval_rank_cdf.pdf")
    plt.close(figure)


def run(args) -> Path:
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
    semantic = vectorizer.transform([graph_text(graphs[clip_id]) for clip_id in ordered_ids]).toarray().astype(np.float32)
    target_arrays = build_graph_arrays(graphs, semantic, ordered_ids)
    semantic_by_id = {clip_id: semantic[index] for index, clip_id in enumerate(ordered_ids)}
    np.savez_compressed(
        args.output_dir / "tables" / "graph_target_arrays.npz",
        video_ids=np.asarray(ordered_ids), semantic=semantic,
        video_index=target_arrays["video_index"],
        node_count=target_arrays["node_count"], presence=target_arrays["presence"],
        affect=target_arrays["affect"], affect_mask=target_arrays["affect_mask"],
        intensity=target_arrays["intensity"], relation=target_arrays["relation"],
        speech=target_arrays["speech"], vocabulary=np.asarray(vectorizer.get_feature_names_out()),
    )

    modes = {
        "eeg": ([caches["eeg"][0]], caches["eeg"][1]),
        "fmri": ([caches["fmri"][0]], caches["fmri"][1]),
    }
    modes["fusion"] = fusion_arrays(
        caches["eeg"][0], caches["eeg"][1], caches["fmri"][0], caches["fmri"][1]
    )
    all_metrics, all_ranks, all_history = [], [], []
    sample_counts, modality_seconds, decision_thresholds = {}, {}, {}
    for modality in args.modalities:
        arrays, metadata = modes[modality]
        metrics, ranks, history, counts, elapsed, thresholds = run_modality(
            modality, arrays, metadata, target_arrays, semantic_by_id, args.output_dir, args, device
        )
        all_metrics.extend(metrics); all_ranks.extend(ranks); all_history.extend(history)
        sample_counts[modality] = counts; modality_seconds[modality] = elapsed
        decision_thresholds[modality] = thresholds

    metrics_frame = pd.DataFrame(all_metrics)
    ranks_frame = pd.DataFrame(all_ranks)
    history_frame = pd.DataFrame(all_history)
    metrics_frame.to_csv(args.output_dir / "tables" / "metrics.csv", index=False)
    ranks_frame.to_csv(args.output_dir / "tables" / "retrieval_ranks.csv", index=False)
    history_frame.to_csv(args.output_dir / "tables" / "training_curves.csv", index=False)
    pd.DataFrame([
        {"modality": modality, **counts, "elapsed_seconds": modality_seconds[modality]}
        for modality, counts in sample_counts.items()
    ]).to_csv(args.output_dir / "tables" / "sample_counts.csv", index=False)
    render_figures(metrics_frame, history_frame, ranks_frame, args.output_dir)

    summary = {
        "status": "complete", "scope": "slot_based_brain_to_seci_graph_baseline",
        "graph_reference": args.graph_reference,
        "graph_targets": len(graphs), "max_actors": MAX_ACTORS,
        "affect_labels": AFFECT_LABELS, "relation_types": RELATION_TYPES,
        "modalities": args.modalities, "sample_counts": sample_counts,
        "modality_seconds": modality_seconds, "elapsed_seconds": time.time() - started,
        "validation_tuned_thresholds": decision_thresholds,
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "metrics": all_metrics,
    }
    (args.output_dir / "reports" / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "reports" / "README.md").write_text(
        "# Slot-based brain-to-SECI graph baseline\n\n"
        "The decoder predicts actor slots, temporal presence, actor-bin affect and intensity, "
        "directed actor-pair relations, speech bins, and a graph-retrieval embedding.\n\n"
        "```text\n" + metrics_frame.to_string(index=False) + "\n```\n", encoding="utf-8"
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
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--semantic-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--smoke-limit-per-split", type=int, default=0)
    parser.add_argument("--feature-normalization", choices=("none", "subject_train_zscore"),
                        default="subject_train_zscore")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    output = run(parse_args(argv))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

