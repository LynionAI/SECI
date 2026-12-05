"""Deterministic condition loading for matched SECI video generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .generation_evaluation import (
    apply_condition_intervention,
    deterministic_subject_by_clip,
)


def load_selected_conditions(
    root: str | Path,
    *,
    split: str,
    seed: int,
    max_clips: int | None = None,
    brain_intervention: str = "full",
    graph_intervention: str = "full",
) -> dict[str, np.ndarray]:
    """Load one subject per clip and optionally intervene on brain or graph input."""

    shards = sorted((Path(root) / "full" / split).glob("*.npz"))
    if not shards:
        raise FileNotFoundError(f"no full/{split} condition shards under {root}")
    collected: dict[str, list[np.ndarray]] = {}
    for shard in shards:
        with np.load(shard, allow_pickle=False) as archive:
            for key in archive.files:
                if key in {"checkpoint_sha256", "split", "condition_kind"}:
                    continue
                collected.setdefault(key, []).append(archive[key])
    arrays = {key: np.concatenate(values, axis=0) for key, values in collected.items()}
    if "clip_id" not in arrays or "subject_id" not in arrays or "brain_embedding" not in arrays:
        raise ValueError("condition shards miss identity or brain embedding arrays")
    clip_ids = arrays["clip_id"].astype(str)
    subject_ids = arrays["subject_id"].astype(str)
    chosen = deterministic_subject_by_clip(clip_ids, subject_ids, seed=seed)
    indices = [
        index
        for index, (clip_id, subject_id) in enumerate(zip(clip_ids, subject_ids))
        if chosen[str(clip_id)] == str(subject_id)
    ]
    indices.sort(key=lambda index: str(clip_ids[index]))
    if max_clips is not None:
        if max_clips <= 0:
            raise ValueError("max_clips must be positive")
        indices = indices[:max_clips]
    selected = {key: value[indices].copy() for key, value in arrays.items()}
    if brain_intervention != "full":
        selected["brain_embedding"] = apply_condition_intervention(
            selected["brain_embedding"],
            selected["clip_id"].astype(str),
            kind=brain_intervention,
            seed=seed + 97_003,
        )
    graph_keys = sorted(key for key in selected if key.startswith("graph_"))
    if graph_intervention == "zero":
        for key in graph_keys:
            selected[key] = np.zeros_like(selected[key])
        if "graph_node_count" in selected:
            selected["graph_node_count"][:, 0] = 1
        for key in ("graph_affect", "graph_relation", "graph_modality_reliability"):
            if key in selected:
                selected[key].fill(1.0 / selected[key].shape[-1])
    elif graph_intervention == "shuffled":
        for key in graph_keys:
            selected[key] = apply_condition_intervention(
                selected[key],
                selected["clip_id"].astype(str),
                kind="shuffled",
                seed=seed + 193_939,
            )
    elif graph_intervention != "full":
        raise ValueError(f"unsupported graph intervention: {graph_intervention!r}")
    return selected


def torch_condition_row(arrays: dict[str, np.ndarray], index: int) -> dict[str, Any]:
    """Convert one selected NumPy row into the graph field mapping used by the adapter."""

    import torch

    graph = {
        key.removeprefix("graph_"): torch.from_numpy(value[index : index + 1]).float()
        for key, value in arrays.items()
        if key.startswith("graph_")
    }
    return {
        "clip_id": str(arrays["clip_id"][index]),
        "subject_id": str(arrays["subject_id"][index]),
        "brain_embedding": torch.from_numpy(
            arrays["brain_embedding"][index : index + 1]
        ).float(),
        "graph": graph,
    }
