#!/usr/bin/env python3
"""Export ordered, caption-free NeuroSECI conditions from a frozen checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import sys
import tempfile
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from seci_data.generation_condition import (
    GenerationConditionRecord,
    extract_generation_condition,
    write_condition_shard,
)
from seci_data.graph_transformer_model import (
    GENERATION_OUTPUT_KEYS,
    select_eeg_channels,
    _sigmoid,
    _softmax,
    build_model,
    predict,
    predict_raw,
)
from seci_data.structured_gpu_baseline import fusion_arrays, load_feature_cache


def _checkpoint_path_compatibility() -> None:
    """Allow Python 3.11 to read Path objects pickled by Python 3.13."""

    if "pathlib._local" in sys.modules:
        return
    module = types.ModuleType("pathlib._local")
    for name in (
        "Path", "PosixPath", "WindowsPath", "PurePath", "PurePosixPath", "PureWindowsPath",
    ):
        setattr(module, name, getattr(pathlib, name))
    sys.modules["pathlib._local"] = module


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        temporary = Path(temporary_name)
        if temporary.exists():
            temporary.unlink()


def _subject_train_zscore_in_place(
    arrays: Sequence[np.ndarray], metadata: Sequence[dict[str, Any]], *, chunk_size: int = 64
) -> None:
    """Match the checkpoint's train-only subject z-score without a second 6GB array."""

    subjects: dict[str, list[int]] = defaultdict(list)
    train_by_subject: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(metadata):
        subject = str(row["subject"])
        subjects[subject].append(index)
        if row["split"] == "train":
            train_by_subject[subject].append(index)
    for subject in sorted(subjects):
        if not train_by_subject[subject]:
            raise ValueError(f"subject {subject} has no training rows for normalization")
        train_index = np.asarray(train_by_subject[subject], dtype=np.int64)
        all_index = np.asarray(subjects[subject], dtype=np.int64)
        for array in arrays:
            mean = array[train_index].mean(axis=0, dtype=np.float64).astype(np.float32)
            std = array[train_index].std(axis=0, dtype=np.float64).astype(np.float32)
            std = np.maximum(std, np.float32(1e-6))
            for start in range(0, len(all_index), chunk_size):
                batch = all_index[start : start + chunk_size]
                array[batch] = (array[batch] - mean) / std


def _choose_indices(
    metadata: Sequence[dict[str, Any]], max_unique_clips: int | None, seed: int
) -> dict[str, np.ndarray]:
    by_split: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(metadata):
        by_split[str(row["split"])].append(index)
    selected = {}
    rng = random.Random(seed)
    for split in ("train", "validation", "test"):
        indices = by_split[split]
        if max_unique_clips is not None:
            clip_ids = sorted({str(metadata[index]["video_id"]).zfill(6) for index in indices})
            rng.shuffle(clip_ids)
            keep_ids = set(clip_ids[:max_unique_clips])
            indices = [
                index for index in indices
                if str(metadata[index]["video_id"]).zfill(6) in keep_ids
            ]
        selected[split] = np.asarray(indices, dtype=np.int64)
    return selected


def _feature_variant(features: Sequence[Any], kind: str) -> list[Any]:
    def zero_view(value: Any) -> Any:
        return value.new_zeros((1, value.shape[1])).expand_as(value)

    if kind == "full":
        return list(features)
    if kind == "zero":
        return [zero_view(value) for value in features]
    if kind == "eeg_zero":
        return [zero_view(features[0]), features[1]]
    if kind == "fmri_zero":
        return [features[0], zero_view(features[1])]
    raise ValueError(f"unsupported exported condition kind: {kind}")


def _write_records(
    output_root: Path,
    kind: str,
    split: str,
    records: Sequence[GenerationConditionRecord],
    shard_size: int,
) -> list[dict[str, Any]]:
    entries = []
    shard_root = output_root / kind / split
    for shard_index, start in enumerate(range(0, len(records), shard_size)):
        path = shard_root / f"conditions-{shard_index:05d}.npz"
        metadata = write_condition_shard(path, records[start : start + shard_size])
        metadata["path"] = str(path.relative_to(output_root))
        metadata["split"] = split
        metadata["condition_kind"] = kind
        entries.append(metadata)
    return entries


def _export_equivalence(public: dict[str, np.ndarray], records: Sequence[GenerationConditionRecord]) -> dict[str, float]:
    condition = {
        "presence": np.asarray([record.graph_posterior.presence for record in records]),
        "affect": np.asarray([record.graph_posterior.affect for record in records]),
        "intensity": np.asarray([record.graph_posterior.intensity for record in records]),
        "relation": np.asarray([record.graph_posterior.relation for record in records]),
        "edge": np.asarray([record.graph_posterior.edge for record in records]),
        "speech": np.asarray([record.graph_posterior.speech for record in records]),
    }
    return {
        "presence_max_abs": float(np.max(np.abs(condition["presence"] - _sigmoid(public["presence"])))),
        "affect_max_abs": float(np.max(np.abs(condition["affect"] - _sigmoid(public["affect"])))),
        "intensity_max_abs": float(np.max(np.abs(condition["intensity"] - _sigmoid(public["intensity"])))),
        "relation_e2e_max_abs": float(np.max(np.abs(
            condition["edge"][..., None] * condition["relation"] - _sigmoid(public["relation"])
        ))),
        "speech_max_abs": float(np.max(np.abs(condition["speech"] - _sigmoid(public["speech"])))),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-cache-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--condition-kinds", nargs="+", default=["full", "zero", "eeg_zero", "fmri_zero"])
    parser.add_argument("--max-unique-clips-per-split", type=int)
    parser.add_argument("--selection-seed", type=int, default=20261123)
    parser.add_argument("--normalization-chunk-size", type=int, default=64)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise FileExistsError(f"output root is not empty: {args.output_root}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    _checkpoint_path_compatibility()
    import torch

    checkpoint_sha256 = _sha256_file(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["arguments"]
    eeg, eeg_metadata = load_feature_cache(args.feature_cache_dir / "eeg_features.npz")
    protocol = args.checkpoint.parent.parent / "input-protocol.json"
    eeg_rows = json.loads(protocol.read_bytes())["eeg_rows"] if protocol.is_file() else 69
    eeg = select_eeg_channels(eeg, eeg_rows)
    fmri, fmri_metadata = load_feature_cache(args.feature_cache_dir / "fmri_features.npz")
    arrays, metadata = fusion_arrays(eeg, eeg_metadata, fmri, fmri_metadata)
    allowed_subjects = set(map(str, checkpoint["subjects"]))
    keep = np.asarray(
        [index for index, row in enumerate(metadata) if str(row["subject"]) in allowed_subjects],
        dtype=np.int64,
    )
    if len(keep) != len(metadata) or not np.array_equal(keep, np.arange(len(metadata))):
        arrays = [np.ascontiguousarray(value[keep], dtype=np.float32) for value in arrays]
        metadata = [metadata[int(index)] for index in keep]
    else:
        arrays = [np.ascontiguousarray(value, dtype=np.float32) for value in arrays]
    if config.get("feature_normalization") == "subject_train_zscore":
        _subject_train_zscore_in_place(
            arrays, metadata, chunk_size=args.normalization_chunk_size
        )
    features = [torch.from_numpy(value) for value in arrays]
    subject_lookup = {subject: index for index, subject in enumerate(checkpoint["subjects"])}
    subjects = torch.as_tensor(
        [subject_lookup[str(row["subject"])] for row in metadata], dtype=torch.long
    )
    device = torch.device(args.device)
    model = build_model(
        checkpoint["input_dims"], len(checkpoint["subjects"]), int(config["hidden_dim"]),
        int(config["semantic_dim"]), float(config["dropout"]), int(config["encoder_layers"]),
        int(config["decoder_layers"]), int(config["heads"]), int(config["relation_rank"]),
        float(config["modality_dropout"]), not bool(config.get("disable_subject_film", False)),
        not bool(config.get("disable_reliability_gate", False)), int(config.get("eeg_adapter_dim", 0)),
        bool(config.get("shared_private", False)),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.requires_grad_(False).eval()
    selected = _choose_indices(metadata, args.max_unique_clips_per_split, args.selection_seed)
    manifest: dict[str, Any] = {
        "schema_version": "seci-generation-condition-cache-v1",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "subjects": list(checkpoint["subjects"]),
        "input_dims": list(checkpoint["input_dims"]),
        "feature_cache_dir": str(args.feature_cache_dir.resolve()),
        "condition_kinds": list(args.condition_kinds),
        "shards": [],
        "counts": {},
        "export_equivalence": {},
    }
    output_keys = tuple(key for key in GENERATION_OUTPUT_KEYS if key != "semantic")
    for kind in args.condition_kinds:
        variant = _feature_variant(features, kind)
        for split, indices in selected.items():
            raw = predict_raw(
                model, variant, subjects, indices, metadata, args.batch_size, device,
                output_keys=output_keys,
            )
            clip_ids = [str(metadata[int(index)]["video_id"]).zfill(6) for index in indices]
            subject_ids = [str(metadata[int(index)]["subject"]) for index in indices]
            records = extract_generation_condition(
                raw,
                clip_ids=clip_ids,
                subject_ids=subject_ids,
                splits=[split] * len(indices),
                checkpoint_sha256=checkpoint_sha256,
                condition_kind=kind,
            )
            manifest["shards"].extend(
                _write_records(args.output_root, kind, split, records, args.shard_size)
            )
            manifest["counts"][f"{kind}:{split}"] = len(records)
            if kind == "full" and records:
                public = predict(
                    model, variant, subjects, indices, metadata, args.batch_size, device
                )
                manifest["export_equivalence"][split] = _export_equivalence(public, records)
    manifest["total_records"] = sum(manifest["counts"].values())
    manifest["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    _atomic_json(args.output_root / "manifest.json", manifest)
    print(json.dumps({"status": "complete", "total_records": manifest["total_records"], "output": str(args.output_root)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
