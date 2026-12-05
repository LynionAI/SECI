"""Fail-closed contracts for SECI closed-loop video generation artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence


SPLITS = ("train", "validation", "test")
DEFAULT_SPLIT_COUNTS = MappingProxyType({"train": 6480, "validation": 810, "test": 810})
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CLIP_ID_RE = re.compile(r"^[0-9]{6}$")


def _require_commit_revision(value: str, field: str = "model_revision") -> None:
    if not _COMMIT_RE.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase 40-character commit SHA")


def _require_sha256(value: str, field: str) -> None:
    if not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase 64-character SHA-256 digest")


def canonical_json_sha256(value: Any) -> str:
    """Hash JSON data using a stable encoding independent of mapping insertion order."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_sorted_lines(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(values):
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """Identity-bearing configuration shared by every generation artifact."""

    model_id: str
    model_revision: str
    frame_count: int = 49
    height: int = 480
    width: int = 720
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must be non-empty")
        _require_commit_revision(self.model_revision)
        for field, value in (
            ("frame_count", self.frame_count),
            ("height", self.height),
            ("width", self.width),
        ):
            if value <= 0:
                raise ValueError(f"{field} must be positive")
        if self.dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError(f"unsupported dtype: {self.dtype!r}")

    @property
    def sha256(self) -> str:
        return canonical_json_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """Immutable identity used to decide whether an artifact may be resumed."""

    artifact_type: str
    clip_id: str
    relative_path: str
    artifact_sha256: str
    config_sha256: str
    model_revision: str
    subject_id: str | None = None

    def __post_init__(self) -> None:
        if not self.artifact_type.strip():
            raise ValueError("artifact_type must be non-empty")
        if not _CLIP_ID_RE.fullmatch(self.clip_id):
            raise ValueError("clip_id must contain exactly six digits")
        path = PurePosixPath(self.relative_path)
        if path.is_absolute() or not self.relative_path or ".." in path.parts:
            raise ValueError("relative_path must be a safe relative POSIX path")
        _require_sha256(self.artifact_sha256, "artifact_sha256")
        _require_sha256(self.config_sha256, "config_sha256")
        _require_commit_revision(self.model_revision)

    def matches_resume(self, **candidate: Any) -> bool:
        """Return true only when every persisted identity field matches exactly."""

        expected = asdict(self)
        return set(candidate) == set(expected) and all(
            candidate[key] == expected[key] for key in expected
        )


@dataclass(frozen=True, slots=True)
class SplitContract:
    """Verified split identities reconstructed from the canonical graph table."""

    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    clip_id_hashes: Mapping[str, str]
    alignment_key_hashes: Mapping[str, str | None]
    source_path: str

    def clip_ids(self, split: str) -> tuple[str, ...]:
        if split not in SPLITS:
            raise KeyError(f"unknown split: {split!r}")
        return getattr(self, split)

    @property
    def counts(self) -> dict[str, int]:
        return {split: len(self.clip_ids(split)) for split in SPLITS}

    @property
    def sha256(self) -> str:
        return canonical_json_sha256(
            {
                "splits": {split: list(self.clip_ids(split)) for split in SPLITS},
                "clip_id_hashes": dict(self.clip_id_hashes),
                "alignment_key_hashes": dict(self.alignment_key_hashes),
            }
        )


def _load_graph_target_ids(path: Path) -> dict[str, list[str]]:
    graph_targets_path = path.with_name("graph_targets.jsonl")
    if not graph_targets_path.is_file():
        raise FileNotFoundError(
            f"canonical graph target table not found beside split hashes: {graph_targets_path}"
        )
    ids = {split: [] for split in SPLITS}
    seen: set[str] = set()
    with graph_targets_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            clip_id = str(row.get("clip_id", ""))
            split = row.get("split")
            if not _CLIP_ID_RE.fullmatch(clip_id):
                raise ValueError(f"graph target line {line_number} has invalid clip_id {clip_id!r}")
            if split not in SPLITS:
                raise ValueError(f"graph target line {line_number} has invalid split {split!r}")
            if clip_id in seen:
                raise ValueError(f"duplicate clip_id in graph targets: {clip_id}")
            seen.add(clip_id)
            ids[split].append(clip_id)
    return ids


def _load_summary_counts(path: Path) -> dict[str, int]:
    summary_path = path.with_name("split_summary.csv")
    if not summary_path.is_file():
        raise FileNotFoundError(f"split summary not found beside split hashes: {summary_path}")
    with summary_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    counts: dict[str, int] = {}
    for row in rows:
        split = row.get("split")
        if split in SPLITS:
            if split in counts:
                raise ValueError(f"duplicate split summary row: {split}")
            counts[split] = int(row["unique_clips"])
    if set(counts) != set(SPLITS):
        raise ValueError(f"split summary must contain exactly {list(SPLITS)}")
    return counts


def load_split_contract(
    path: str | Path,
    *,
    expected_counts: Mapping[str, int] = DEFAULT_SPLIT_COUNTS,
) -> SplitContract:
    """Load and independently verify canonical split counts and clip-ID hashes."""

    split_hash_path = Path(path)
    payload = json.loads(split_hash_path.read_text(encoding="utf-8"))
    if payload.get("algorithm") != "sha256(sorted newline-delimited identities)":
        raise ValueError("unsupported split hash algorithm")
    split_hashes = payload.get("splits")
    if not isinstance(split_hashes, dict) or set(split_hashes) != set(SPLITS):
        raise ValueError(f"split hash manifest must contain exactly {list(SPLITS)}")
    if set(expected_counts) != set(SPLITS):
        raise ValueError(f"expected_counts must contain exactly {list(SPLITS)}")

    ids = _load_graph_target_ids(split_hash_path)
    summary_counts = _load_summary_counts(split_hash_path)
    clip_hashes: dict[str, str] = {}
    alignment_hashes: dict[str, str | None] = {}
    for split in SPLITS:
        actual_count = len(ids[split])
        expected_count = int(expected_counts[split])
        if actual_count != expected_count:
            raise ValueError(
                f"{split} count mismatch: expected {expected_count}, found {actual_count}"
            )
        if summary_counts[split] != actual_count:
            raise ValueError(
                f"{split} summary count mismatch: summary {summary_counts[split]}, "
                f"targets {actual_count}"
            )
        record = split_hashes[split]
        recorded_hash = record.get("clip_ids_sha256") if isinstance(record, dict) else None
        if not isinstance(recorded_hash, str):
            raise ValueError(f"{split} clip hash is missing")
        _require_sha256(recorded_hash, f"{split}.clip_ids_sha256")
        actual_hash = sha256_sorted_lines(ids[split])
        if actual_hash != recorded_hash:
            raise ValueError(
                f"{split} clip hash mismatch: recorded {recorded_hash}, recomputed {actual_hash}"
            )
        alignment_hash = record.get("alignment_keys_sha256")
        if alignment_hash is not None:
            _require_sha256(alignment_hash, f"{split}.alignment_keys_sha256")
        clip_hashes[split] = recorded_hash
        alignment_hashes[split] = alignment_hash

    return SplitContract(
        train=tuple(sorted(ids["train"])),
        validation=tuple(sorted(ids["validation"])),
        test=tuple(sorted(ids["test"])),
        clip_id_hashes=MappingProxyType(clip_hashes),
        alignment_key_hashes=MappingProxyType(alignment_hashes),
        source_path=str(split_hash_path.resolve()),
    )


def validate_no_test_caption_cache(
    records: Sequence[ArtifactRecord], test_ids: Iterable[str]
) -> None:
    """Reject any caption-like cached artifact associated with a test clip."""

    test_id_set = set(test_ids)
    leaked = sorted(
        record.clip_id
        for record in records
        if record.clip_id in test_id_set and "caption" in record.artifact_type.casefold()
    )
    if leaked:
        raise ValueError(f"test caption cache is prohibited; leaked clip IDs: {leaked}")
