"""Deterministic tar-backed video sampling and CogVideoX latent cache records."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterable

from .generation_contract import SPLITS, SplitContract, sha256_file


_CLIP_ID_RE = re.compile(r"^[0-9]{6}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class VideoArchiveError(RuntimeError):
    """Raised when the video tar is corrupt, unsafe, or ambiguous."""


def uniform_frame_indices(frame_count: int, sample_count: int = 49) -> tuple[int, ...]:
    """Return deterministic end-anchored uniform indices, duplicating short videos."""

    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if sample_count == 1:
        return (0,)
    if frame_count == 1:
        return (0,) * sample_count
    return tuple(
        (index * (frame_count - 1)) // (sample_count - 1)
        for index in range(sample_count)
    )


def montage_frame_indices(frame_count: int, panel_count: int = 5) -> tuple[int, ...]:
    """Choose evenly spaced panels including the first and final decoded frames."""

    return uniform_frame_indices(frame_count, sample_count=panel_count)


def video_chw_to_uint8(video: Any) -> Any:
    """Convert a C,T,H,W video in [-1, 1] to clipped T,H,W,C uint8 frames."""

    import numpy as np

    value = np.asarray(video, dtype=np.float32)
    if value.ndim != 4 or value.shape[0] != 3:
        raise ValueError(f"video must have shape (3, T, H, W), found {value.shape}")
    value = np.clip(value, -1.0, 1.0)
    value = np.rint((value + 1.0) * 127.5).astype(np.uint8)
    return np.transpose(value, (1, 2, 3, 0))


def _normalized_clip_member(name: str) -> tuple[str, str] | None:
    normalized = name.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise VideoArchiveError(f"unsafe tar member path: {name!r}")
    if len(path.parts) != 2 or path.parts[0] != "clips":
        return None
    filename = path.parts[1]
    if not filename.endswith(".mp4"):
        return None
    clip_id = filename[:-4]
    if not _CLIP_ID_RE.fullmatch(clip_id):
        return None
    return clip_id, f"clips/{filename}"


class TarVideoReader:
    """Read individual MP4 members without extracting the source archive."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        try:
            self._archive = tarfile.open(self.path, mode="r:*")
        except (OSError, tarfile.TarError) as exc:
            raise VideoArchiveError(f"cannot open video archive {self.path}: {exc}") from exc
        self._members: dict[str, tarfile.TarInfo] = {}
        self._normalized_names: dict[str, str] = {}
        try:
            for member in self._archive.getmembers():
                if not member.isfile():
                    continue
                normalized = _normalized_clip_member(member.name)
                if normalized is None:
                    continue
                clip_id, normalized_name = normalized
                if clip_id in self._members:
                    raise VideoArchiveError(
                        f"duplicate normalized clip member for {clip_id}: "
                        f"{self._members[clip_id].name!r} and {member.name!r}"
                    )
                self._members[clip_id] = member
                self._normalized_names[clip_id] = normalized_name
        except Exception:
            self._archive.close()
            raise

    @property
    def clip_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._members))

    def member_name(self, clip_id: str) -> str:
        try:
            return self._normalized_names[clip_id]
        except KeyError as exc:
            raise KeyError(f"clip {clip_id} is absent from {self.path}") from exc

    def open_member(self, clip_id: str) -> BinaryIO:
        try:
            member = self._members[clip_id]
        except KeyError as exc:
            raise KeyError(f"clip {clip_id} is absent from {self.path}") from exc
        try:
            handle = self._archive.extractfile(member)
        except (OSError, tarfile.TarError) as exc:
            raise VideoArchiveError(f"cannot read member for clip {clip_id}: {exc}") from exc
        if handle is None:
            raise VideoArchiveError(f"cannot read member for clip {clip_id}")
        return handle

    def read_bytes(self, clip_id: str) -> bytes:
        with self.open_member(clip_id) as handle:
            try:
                payload = handle.read()
            except (OSError, tarfile.TarError) as exc:
                raise VideoArchiveError(f"cannot read member for clip {clip_id}: {exc}") from exc
        if not payload:
            raise VideoArchiveError(f"clip {clip_id} has an empty MP4 member")
        return payload

    def close(self) -> None:
        self._archive.close()

    def __enter__(self) -> "TarVideoReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class VideoLatentRecord:
    clip_id: str
    split: str
    shard_path: str
    tensor_key: str
    shard_sha256: str
    config_sha256: str
    model_revision: str
    frame_indices: tuple[int, ...]
    latent_shape: tuple[int, ...]
    dtype: str
    source_member_sha256: str | None = None

    def __post_init__(self) -> None:
        if not _CLIP_ID_RE.fullmatch(self.clip_id):
            raise ValueError("clip_id must contain exactly six digits")
        if self.split not in SPLITS:
            raise ValueError(f"invalid split: {self.split!r}")
        path = PurePosixPath(self.shard_path)
        if path.is_absolute() or not self.shard_path or ".." in path.parts:
            raise ValueError("shard_path must be a safe relative POSIX path")
        if not self.tensor_key:
            raise ValueError("tensor_key must be non-empty")
        for field, value in (
            ("shard_sha256", self.shard_sha256),
            ("config_sha256", self.config_sha256),
        ):
            if not _SHA256_RE.fullmatch(value):
                raise ValueError(f"{field} must be a lowercase SHA-256 digest")
        if not _COMMIT_RE.fullmatch(self.model_revision):
            raise ValueError("model_revision must be a lowercase commit SHA")
        if self.source_member_sha256 is not None and not _SHA256_RE.fullmatch(
            self.source_member_sha256
        ):
            raise ValueError("source_member_sha256 must be a lowercase SHA-256 digest")
        if len(self.frame_indices) != 49:
            raise ValueError("frame_indices must contain exactly 49 indices")
        if any(index < 0 for index in self.frame_indices) or any(
            left > right for left, right in zip(self.frame_indices, self.frame_indices[1:])
        ):
            raise ValueError("frame_indices must be non-negative and monotonic")
        if not self.latent_shape or any(size <= 0 for size in self.latent_shape):
            raise ValueError("latent_shape must contain positive dimensions")
        if self.dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError(f"unsupported latent dtype: {self.dtype!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "VideoLatentRecord":
        payload = dict(value)
        payload["frame_indices"] = tuple(payload["frame_indices"])
        payload["latent_shape"] = tuple(payload["latent_shape"])
        return cls(**payload)

    def matches_resume(
        self,
        *,
        root: str | Path,
        config_sha256: str,
        model_revision: str,
    ) -> bool:
        if self.config_sha256 != config_sha256 or self.model_revision != model_revision:
            return False
        shard = Path(root) / self.shard_path
        return shard.is_file() and sha256_file(shard) == self.shard_sha256


def read_latent_records(root: str | Path) -> list[VideoLatentRecord]:
    root_path = Path(root)
    manifest = root_path / "video_latent_manifest.jsonl"
    if manifest.is_file():
        with manifest.open(encoding="utf-8") as handle:
            return [
                VideoLatentRecord.from_dict(json.loads(line))
                for line in handle
                if line.strip()
            ]
    records_dir = root_path / "records"
    if records_dir.is_dir():
        return [
            VideoLatentRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
            for path in sorted(records_dir.glob("[0-9][0-9][0-9][0-9][0-9][0-9].json"))
        ]
    raise FileNotFoundError(f"latent cache manifest not found under {root_path}")


def validate_video_latent_cache(
    root: str | Path, split_contract: SplitContract
) -> dict[str, int]:
    """Verify exact split coverage, unique IDs, file checksums, and split identity."""

    root_path = Path(root)
    records = read_latent_records(root_path)
    by_id: dict[str, VideoLatentRecord] = {}
    for record in records:
        if record.clip_id in by_id:
            raise ValueError(f"duplicate latent record for clip {record.clip_id}")
        by_id[record.clip_id] = record
    expected_split = {
        clip_id: split
        for split in SPLITS
        for clip_id in split_contract.clip_ids(split)
    }
    actual_ids = set(by_id)
    expected_ids = set(expected_split)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)[:10]
        extra = sorted(actual_ids - expected_ids)[:10]
        raise ValueError(f"cache coverage mismatch: missing={missing}, extra={extra}")
    configs = {record.config_sha256 for record in records}
    revisions = {record.model_revision for record in records}
    if len(configs) != 1 or len(revisions) != 1:
        raise ValueError("latent cache mixes configuration or model revisions")
    checksums: dict[Path, str] = {}
    counts = {split: 0 for split in SPLITS}
    for clip_id, record in by_id.items():
        expected = expected_split[clip_id]
        if record.split != expected:
            raise ValueError(
                f"clip {clip_id} split mismatch: expected {expected}, found {record.split}"
            )
        shard = root_path / record.shard_path
        if not shard.is_file():
            raise ValueError(f"clip {clip_id} shard is missing: {shard}")
        actual_checksum = checksums.setdefault(shard, sha256_file(shard))
        if actual_checksum != record.shard_sha256:
            raise ValueError(f"clip {clip_id} shard checksum mismatch")
        counts[record.split] += 1
    return {**counts, "total": len(records)}


def atomic_json_write(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()
