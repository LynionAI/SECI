"""Typed, caption-free NeuroSECI conditions for closed-loop video generation."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .generation_contract import SPLITS, canonical_json_sha256
from .graph_gpu_model import AFFECT_LABELS, MAX_ACTORS, RELATION_TYPES, TIME_BINS


_CLIP_RE = re.compile(r"^[0-9]{6}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
CONDITION_KINDS = ("full", "zero", "eeg_zero", "fmri_zero", "shuffled")


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -value)).astype(np.float32, copy=False)


def _softmax(value: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = value - value.max(axis=axis, keepdims=True)
    exponent = np.exp(shifted)
    return (exponent / exponent.sum(axis=axis, keepdims=True)).astype(np.float32, copy=False)


def _nested_tuple(value: np.ndarray) -> Any:
    return _tuple_lists(value.tolist())


def _tuple_lists(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tuple_lists(item) for item in value)
    return value


def _check_probability(name: str, value: np.ndarray, *, categorical: bool = False) -> None:
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite probabilities")
    if np.any(value < -1e-6) or np.any(value > 1.0 + 1e-6):
        raise ValueError(f"{name} probabilities must lie in [0, 1]")
    if categorical and not np.allclose(value.sum(axis=-1), 1.0, atol=1e-5):
        raise ValueError(f"{name} categorical probabilities must sum to one")


@dataclass(frozen=True, slots=True)
class GraphPosterior:
    node_count: tuple[float, ...]
    presence: tuple[tuple[float, ...], ...]
    affect: tuple[tuple[tuple[float, ...], ...], ...]
    intensity: tuple[tuple[float, ...], ...]
    edge: tuple[tuple[tuple[float, ...], ...], ...]
    relation: tuple[tuple[tuple[tuple[float, ...], ...], ...], ...]
    speech: tuple[float, ...]
    modality_reliability: tuple[float, ...]

    def __post_init__(self) -> None:
        expected = {
            "node_count": (MAX_ACTORS + 1,),
            "presence": (MAX_ACTORS, TIME_BINS),
            "affect": (MAX_ACTORS, TIME_BINS, len(AFFECT_LABELS)),
            "intensity": (MAX_ACTORS, TIME_BINS),
            "edge": (MAX_ACTORS, MAX_ACTORS, TIME_BINS),
            "relation": (MAX_ACTORS, MAX_ACTORS, TIME_BINS, len(RELATION_TYPES)),
            "speech": (TIME_BINS,),
        }
        for name, shape in expected.items():
            value = np.asarray(getattr(self, name), dtype=np.float32)
            if value.shape != shape:
                if TIME_BINS not in value.shape:
                    raise ValueError(f"{name} must preserve exactly five temporal bins")
                raise ValueError(f"{name} shape mismatch: expected {shape}, found {value.shape}")
            _check_probability(name, value, categorical=name in {"node_count", "affect", "relation"})
        reliability = np.asarray(self.modality_reliability, dtype=np.float32)
        if reliability.ndim != 1 or reliability.size == 0:
            raise ValueError("modality_reliability must be a non-empty vector")
        _check_probability("modality_reliability", reliability)
        if not np.isclose(reliability.sum(), 1.0, atol=1e-5):
            raise ValueError("modality_reliability must sum to one")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GraphPosterior":
        allowed = set(cls.__dataclass_fields__)
        if set(value) != allowed:
            raise ValueError(f"graph posterior fields mismatch: {sorted(set(value) ^ allowed)}")
        return cls(**{key: _tuple_lists(value[key]) for key in allowed})


@dataclass(frozen=True, slots=True)
class GenerationConditionRecord:
    clip_id: str
    subject_id: str
    split: str
    condition_kind: str
    checkpoint_sha256: str
    brain_embedding: tuple[float, ...]
    graph_posterior: GraphPosterior

    def __post_init__(self) -> None:
        if not _CLIP_RE.fullmatch(self.clip_id):
            raise ValueError("clip_id must contain exactly six digits")
        if not self.subject_id.strip() or ":" in self.subject_id:
            raise ValueError("subject_id must be non-empty and may not contain ':'")
        if self.split not in SPLITS:
            raise ValueError(f"invalid split: {self.split!r}")
        if self.condition_kind not in CONDITION_KINDS:
            raise ValueError(f"invalid condition_kind: {self.condition_kind!r}")
        if not _SHA_RE.fullmatch(self.checkpoint_sha256):
            raise ValueError("checkpoint_sha256 must be a lowercase SHA-256 digest")
        embedding = np.asarray(self.brain_embedding, dtype=np.float32)
        if embedding.ndim != 1 or embedding.size == 0 or not np.isfinite(embedding).all():
            raise ValueError("brain_embedding must be a finite non-empty vector")

    @property
    def observation_id(self) -> str:
        return f"{self.subject_id}:{self.clip_id}:{self.condition_kind}"

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "subject_id": self.subject_id,
            "split": self.split,
            "condition_kind": self.condition_kind,
            "checkpoint_sha256": self.checkpoint_sha256,
            "brain_embedding": self.brain_embedding,
            "graph_posterior": self.graph_posterior.to_dict(),
        }

    @property
    def manifest_sha256(self) -> str:
        return canonical_json_sha256(self._identity_payload())

    def to_dict(self) -> dict[str, Any]:
        return self._identity_payload()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GenerationConditionRecord":
        caption_fields = sorted(key for key in value if "caption" in key.casefold())
        if caption_fields:
            raise ValueError(f"caption fields are prohibited in condition records: {caption_fields}")
        allowed = set(cls.__dataclass_fields__)
        unexpected = set(value) - allowed
        missing = allowed - set(value)
        if unexpected or missing:
            raise ValueError(
                f"condition fields mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        return cls(
            clip_id=str(value["clip_id"]),
            subject_id=str(value["subject_id"]),
            split=str(value["split"]),
            condition_kind=str(value["condition_kind"]),
            checkpoint_sha256=str(value["checkpoint_sha256"]),
            brain_embedding=tuple(float(item) for item in value["brain_embedding"]),
            graph_posterior=GraphPosterior.from_dict(value["graph_posterior"]),
        )


def _validate_shapes(arrays: Mapping[str, np.ndarray], batch: int) -> None:
    expected = {
        "brain_embedding": (batch, None),
        "node_count": (batch, MAX_ACTORS + 1),
        "presence": (batch, MAX_ACTORS, TIME_BINS),
        "affect": (batch, MAX_ACTORS, TIME_BINS, len(AFFECT_LABELS)),
        "intensity": (batch, MAX_ACTORS, TIME_BINS),
        "edge": (batch, MAX_ACTORS, MAX_ACTORS, TIME_BINS),
        "relation": (batch, MAX_ACTORS, MAX_ACTORS, TIME_BINS, len(RELATION_TYPES)),
        "speech": (batch, TIME_BINS),
        "modality_reliability": (batch, None),
    }
    for name, shape in expected.items():
        if name not in arrays:
            raise ValueError(f"model output is missing {name}")
        actual = arrays[name].shape
        if len(actual) != len(shape) or any(
            wanted is not None and actual[index] != wanted for index, wanted in enumerate(shape)
        ):
            if TIME_BINS not in actual and name in {
                "presence", "affect", "intensity", "edge", "relation", "speech"
            }:
                raise ValueError(f"{name} must preserve exactly five temporal bins")
            raise ValueError(f"{name} shape mismatch: expected {shape}, found {actual}")


def extract_generation_condition(
    model_output: Mapping[str, Any],
    *,
    clip_ids: Sequence[str],
    subject_ids: Sequence[str],
    splits: Sequence[str],
    checkpoint_sha256: str,
    condition_kind: str = "full",
) -> list[GenerationConditionRecord]:
    """Convert ordered raw NeuroSECI logits into ordered probabilistic records."""

    batch = len(clip_ids)
    if len(subject_ids) != batch or len(splits) != batch:
        raise ValueError("clip, subject, and split identity lengths must match")
    if condition_kind not in CONDITION_KINDS:
        raise ValueError(f"invalid condition_kind: {condition_kind!r}")
    arrays = {key: _array(value) for key, value in model_output.items()}
    _validate_shapes(arrays, batch)
    reliability = np.clip(arrays["modality_reliability"], 0.0, None)
    denominator = reliability.sum(axis=-1, keepdims=True)
    if np.any(denominator <= 0):
        raise ValueError("modality reliability has a zero-sum row")
    reliability = reliability / denominator

    probabilities = {
        "node_count": _softmax(arrays["node_count"]),
        "presence": _sigmoid(arrays["presence"]),
        "affect": _softmax(arrays["affect"]),
        "intensity": _sigmoid(arrays["intensity"]),
        "edge": _sigmoid(arrays["edge"]),
        "relation": _softmax(arrays["relation"]),
        "speech": _sigmoid(arrays["speech"]),
        "modality_reliability": reliability.astype(np.float32, copy=False),
    }
    records = []
    for index in range(batch):
        posterior = GraphPosterior(
            **{name: _nested_tuple(value[index]) for name, value in probabilities.items()}
        )
        records.append(
            GenerationConditionRecord(
                clip_id=str(clip_ids[index]).zfill(6),
                subject_id=str(subject_ids[index]),
                split=str(splits[index]),
                condition_kind=condition_kind,
                checkpoint_sha256=checkpoint_sha256,
                brain_embedding=tuple(float(item) for item in arrays["brain_embedding"][index]),
                graph_posterior=posterior,
            )
        )
    return records


def atomic_condition_json(path: str | Path, record: GenerationConditionRecord) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(record.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_condition_shard(
    path: str | Path, records: Sequence[GenerationConditionRecord]
) -> dict[str, Any]:
    """Atomically store homogeneous numeric condition arrays without pickle fields."""

    if not records:
        raise ValueError("condition shard may not be empty")
    import numpy as np

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    embedding_widths = {len(record.brain_embedding) for record in records}
    if len(embedding_widths) != 1:
        raise ValueError("condition shard mixes brain embedding widths")
    arrays: dict[str, np.ndarray] = {
        "clip_id": np.asarray([record.clip_id for record in records]),
        "subject_id": np.asarray([record.subject_id for record in records]),
        "split": np.asarray([record.split for record in records]),
        "condition_kind": np.asarray([record.condition_kind for record in records]),
        "checkpoint_sha256": np.asarray([record.checkpoint_sha256 for record in records]),
        "brain_embedding": np.asarray(
            [record.brain_embedding for record in records], dtype=np.float32
        ),
    }
    for field in (
        "node_count", "presence", "affect", "intensity", "edge", "relation",
        "speech", "modality_reliability",
    ):
        arrays[f"graph_{field}"] = np.asarray(
            [getattr(record.graph_posterior, field) for record in records],
            dtype=np.float32,
        )
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": destination.name,
        "records": len(records),
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "observation_ids_sha256": hashlib.sha256(
            "".join(f"{record.observation_id}\n" for record in records).encode("utf-8")
        ).hexdigest(),
    }


def read_condition_shard(path: str | Path) -> list[GenerationConditionRecord]:
    """Read a pickle-free condition shard and reconstruct its typed records."""

    with np.load(Path(path), allow_pickle=False) as archive:
        forbidden = [key for key in archive.files if "caption" in key.casefold()]
        if forbidden:
            raise ValueError(f"caption arrays are prohibited in condition shards: {forbidden}")
        required = {
            "clip_id", "subject_id", "split", "condition_kind", "checkpoint_sha256",
            "brain_embedding", "graph_node_count", "graph_presence", "graph_affect",
            "graph_intensity", "graph_edge", "graph_relation", "graph_speech",
            "graph_modality_reliability",
        }
        if set(archive.files) != required:
            raise ValueError(
                f"condition shard arrays mismatch: {sorted(set(archive.files) ^ required)}"
            )
        arrays = {key: archive[key] for key in archive.files}
    batch = len(arrays["clip_id"])
    if any(len(value) != batch for value in arrays.values()):
        raise ValueError("condition shard arrays have inconsistent row counts")
    records = []
    for index in range(batch):
        posterior = GraphPosterior(
            node_count=_nested_tuple(arrays["graph_node_count"][index]),
            presence=_nested_tuple(arrays["graph_presence"][index]),
            affect=_nested_tuple(arrays["graph_affect"][index]),
            intensity=_nested_tuple(arrays["graph_intensity"][index]),
            edge=_nested_tuple(arrays["graph_edge"][index]),
            relation=_nested_tuple(arrays["graph_relation"][index]),
            speech=_nested_tuple(arrays["graph_speech"][index]),
            modality_reliability=_nested_tuple(
                arrays["graph_modality_reliability"][index]
            ),
        )
        records.append(
            GenerationConditionRecord(
                clip_id=str(arrays["clip_id"][index]),
                subject_id=str(arrays["subject_id"][index]),
                split=str(arrays["split"][index]),
                condition_kind=str(arrays["condition_kind"][index]),
                checkpoint_sha256=str(arrays["checkpoint_sha256"][index]),
                brain_embedding=tuple(
                    float(item) for item in arrays["brain_embedding"][index]
                ),
                graph_posterior=posterior,
            )
        )
    return records


def condition_cache_checksum(paths: Iterable[str | Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(value) for value in paths):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()
