"""Leakage-safe controls and paired statistics for SECI video generation."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np


def matched_generation_seed(
    clip_id: str,
    subject_id: str,
    *,
    sample_index: int,
    base_seed: int,
) -> int:
    """Return a system-invariant seed for one matched generation pair."""

    if sample_index < 0:
        raise ValueError("sample_index must be non-negative")
    payload = f"seci-generation-v1\0{base_seed}\0{clip_id}\0{subject_id}\0{sample_index}"
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big") % (
        2**31 - 1
    )


def apply_condition_intervention(
    brain_embedding: Any,
    clip_ids: Sequence[str],
    *,
    kind: str,
    seed: int,
) -> np.ndarray:
    """Apply zero or clip-mismatched shuffle controls without changing shape."""

    value = np.asarray(brain_embedding)
    clips = np.asarray(clip_ids).astype(str)
    if value.ndim < 2 or len(value) != len(clips):
        raise ValueError("brain_embedding and clip_ids must share a non-empty row axis")
    if kind == "zero":
        return np.zeros_like(value)
    if kind != "shuffled":
        raise ValueError(f"unsupported condition intervention: {kind!r}")
    if len(set(clips.tolist())) < 2:
        raise ValueError("shuffled intervention requires at least two distinct clips")
    rng = np.random.default_rng(seed)
    indices = np.arange(len(clips))
    for _ in range(10_000):
        permutation = rng.permutation(indices)
        if np.all(clips[permutation] != clips):
            return value[permutation].copy()
    raise ValueError("cannot construct a clip-mismatched shuffled intervention")


def deterministic_subject_by_clip(
    clip_ids: Sequence[str], subject_ids: Sequence[str], *, seed: int
) -> dict[str, str]:
    """Choose one eligible subject per clip independently of input row order."""

    if len(clip_ids) != len(subject_ids):
        raise ValueError("clip_ids and subject_ids must have equal lengths")
    eligible: dict[str, set[str]] = defaultdict(set)
    for clip_id, subject_id in zip(clip_ids, subject_ids):
        eligible[str(clip_id)].add(str(subject_id))
    selected: dict[str, str] = {}
    for clip_id in sorted(eligible):
        candidates = sorted(eligible[clip_id])
        digest = hashlib.sha256(f"{seed}\0{clip_id}".encode("utf-8")).digest()
        selected[clip_id] = candidates[int.from_bytes(digest[:8], "big") % len(candidates)]
    return selected


def _normalized_rows(value: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(value, axis=1, keepdims=True)
    return value / np.maximum(norm, np.finfo(np.float32).eps)


def appearance_actor_assignment(
    source_embeddings: Any,
    generated_embeddings: Any,
    *,
    unmatched_cost: float,
) -> tuple[tuple[int, int], ...]:
    """Match source actors to generated actors using appearance cosine cost only."""

    from scipy.optimize import linear_sum_assignment

    source = np.asarray(source_embeddings, dtype=np.float32)
    generated = np.asarray(generated_embeddings, dtype=np.float32)
    if source.ndim != 2 or generated.ndim != 2 or source.shape[1] != generated.shape[1]:
        raise ValueError("source and generated appearance embeddings need equal widths")
    if unmatched_cost < 0:
        raise ValueError("unmatched_cost must be non-negative")
    if not len(source) or not len(generated):
        return ()
    real_cost = 1.0 - _normalized_rows(source) @ _normalized_rows(generated).T
    dummy = np.full((len(source), len(source)), float(unmatched_cost), dtype=np.float32)
    cost = np.concatenate([real_cost, dummy], axis=1)
    rows, columns = linear_sum_assignment(cost)
    matches = [
        (int(row), int(column))
        for row, column in zip(rows, columns)
        if column < len(generated) and real_cost[row, column] < unmatched_cost
    ]
    return tuple(sorted(matches))


def speech_f1_with_silent_mask(
    target: Any, prediction: Any, visible_speech_mask: Any
) -> float:
    """Score only bins whose speech activity is visually scorable."""

    true = np.asarray(target, dtype=bool)
    predicted = np.asarray(prediction, dtype=bool)
    mask = np.asarray(visible_speech_mask, dtype=bool)
    if true.shape != predicted.shape or true.shape != mask.shape:
        raise ValueError("speech target, prediction, and mask shapes must match")
    if not mask.any():
        return float("nan")
    true = true[mask]
    predicted = predicted[mask]
    tp = int(np.sum(true & predicted))
    fp = int(np.sum(~true & predicted))
    fn = int(np.sum(true & ~predicted))
    denominator = 2 * tp + fp + fn
    return 0.0 if denominator == 0 else float(2 * tp / denominator)


def paired_bootstrap_difference(
    left: Any,
    right: Any,
    *,
    seed: int,
    samples: int = 10_000,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Bootstrap paired observation differences with a deterministic RNG."""

    left_value = np.asarray(left, dtype=np.float64)
    right_value = np.asarray(right, dtype=np.float64)
    if left_value.ndim != 1 or left_value.shape != right_value.shape or not len(left_value):
        raise ValueError("paired arrays must be non-empty one-dimensional arrays of equal length")
    if samples <= 0 or not 0.0 < confidence < 1.0:
        raise ValueError("invalid bootstrap samples or confidence")
    difference = left_value - right_value
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(difference), size=(samples, len(difference)))
    distribution = difference[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    point = float(difference.mean())
    return {
        "difference": point,
        "mean_difference": point,
        "ci_low": float(np.quantile(distribution, tail)),
        "ci_high": float(np.quantile(distribution, 1.0 - tail)),
        "probability_positive": float(np.mean(distribution > 0.0)),
        "pairs": int(len(difference)),
        "samples": int(samples),
    }


def semantic_guardrail_decision(
    *,
    semantic_difference: float,
    semantic_ci_low: float,
    visual_difference: float,
    maximum_visual_drop: float,
) -> dict[str, Any]:
    """Gate promotion on significant semantics and bounded visual degradation."""

    if maximum_visual_drop < 0:
        raise ValueError("maximum_visual_drop must be non-negative")
    semantic_pass = semantic_difference > 0.0 and semantic_ci_low > 0.0
    visual_pass = visual_difference >= -maximum_visual_drop
    return {
        "pass": bool(semantic_pass and visual_pass),
        "semantic_pass": bool(semantic_pass),
        "visual_pass": bool(visual_pass),
        "semantic_difference": float(semantic_difference),
        "semantic_ci_low": float(semantic_ci_low),
        "visual_difference": float(visual_difference),
        "maximum_visual_drop": float(maximum_visual_drop),
    }
