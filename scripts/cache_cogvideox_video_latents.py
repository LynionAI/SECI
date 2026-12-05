#!/usr/bin/env python3
"""Stream CineBrain MP4 members from tar and cache frozen CogVideoX VAE latents."""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

from seci_data.generation_contract import GenerationConfig, load_split_contract, sha256_file
from seci_data.video_cache import (
    TarVideoReader,
    VideoLatentRecord,
    atomic_json_write,
    read_latent_records,
    sha256_bytes,
    uniform_frame_indices,
    validate_video_latent_cache,
)


def _lazy_imports() -> dict[str, Any]:
    try:
        import av
        import numpy as np
        import torch
        import torch.nn.functional as functional
        from diffusers import AutoencoderKLCogVideoX
        from safetensors.torch import load_file, save_file
    except ImportError as exc:
        raise RuntimeError(
            "CogVideoX cache dependencies are missing; use the pinned generation environment"
        ) from exc
    return {
        "av": av,
        "np": np,
        "torch": torch,
        "functional": functional,
        "AutoencoderKLCogVideoX": AutoencoderKLCogVideoX,
        "load_file": load_file,
        "save_file": save_file,
    }


def _decode_frames(payload: bytes, sample_count: int, modules: dict[str, Any]) -> tuple[Any, tuple[int, ...]]:
    av = modules["av"]
    np = modules["np"]
    try:
        with av.open(io.BytesIO(payload), mode="r") as container:
            decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    except Exception as exc:
        raise RuntimeError(f"video decode failed: {exc}") from exc
    if not decoded:
        raise RuntimeError("video contains no decodable frames")
    indices = uniform_frame_indices(len(decoded), sample_count=sample_count)
    return np.stack([decoded[index] for index in indices], axis=0), indices


def _preprocess(frames: Any, *, height: int, width: int, modules: dict[str, Any]) -> Any:
    torch = modules["torch"]
    functional = modules["functional"]
    tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    source_height, source_width = tensor.shape[-2:]
    scale = max(height / source_height, width / source_width)
    resized_height = max(height, round(source_height * scale))
    resized_width = max(width, round(source_width * scale))
    tensor = functional.interpolate(
        tensor,
        size=(resized_height, resized_width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    top = (resized_height - height) // 2
    left = (resized_width - width) // 2
    tensor = tensor[:, :, top : top + height, left : left + width]
    tensor = tensor.mul(2.0).sub(1.0)
    return tensor.permute(1, 0, 2, 3).unsqueeze(0)


def _load_vae(args: argparse.Namespace, modules: dict[str, Any]) -> Any:
    torch = modules["torch"]
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
    vae = modules["AutoencoderKLCogVideoX"].from_pretrained(
        args.model_cache,
        subfolder="vae",
        torch_dtype=dtype,
        local_files_only=True,
    )
    vae.requires_grad_(False).eval().to(args.device)
    return vae


def _latent_from_frames(frames: Any, vae: Any, args: argparse.Namespace, modules: dict[str, Any]) -> Any:
    torch = modules["torch"]
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
    video = _preprocess(frames, height=args.height, width=args.width, modules=modules)
    video = video.to(device=args.device, dtype=dtype)
    with torch.inference_mode():
        posterior = vae.encode(video).latent_dist
        latent = posterior.mode()
        latent = latent * float(vae.config.scaling_factor)
    return latent.squeeze(0).contiguous().cpu()


def _record_path(root: Path, clip_id: str) -> Path:
    return root / "records" / f"{clip_id}.json"


def _load_record(path: Path) -> VideoLatentRecord | None:
    if not path.is_file():
        return None
    try:
        return VideoLatentRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _save_latent(path: Path, latent: Any, metadata: dict[str, str], modules: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.safetensors")
    try:
        modules["save_file"]({"latent": latent}, str(temporary), metadata=metadata)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _selected_clip_ids(args: argparse.Namespace, contract: Any) -> list[tuple[str, str]]:
    selected = []
    splits = (args.split,) if args.split != "all" else ("train", "validation", "test")
    for split in splits:
        selected.extend((clip_id, split) for clip_id in contract.clip_ids(split))
    selected = [
        pair for index, pair in enumerate(selected) if index % args.worker_count == args.worker_index
    ]
    if args.max_clips is not None:
        selected = selected[: args.max_clips]
    return selected


def cache_worker(args: argparse.Namespace) -> dict[str, Any]:
    modules = _lazy_imports()
    torch = modules["torch"]
    config = GenerationConfig(
        model_id=args.model_id,
        model_revision=args.model_revision,
        frame_count=49,
        height=args.height,
        width=args.width,
        dtype=args.dtype,
    )
    contract = load_split_contract(args.split_hashes)
    selected = _selected_clip_ids(args, contract)
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    vae = _load_vae(args, modules)
    completed = 0
    skipped = 0
    started = time.monotonic()
    with TarVideoReader(args.video_tar) as reader:
        available = set(reader.clip_ids)
        missing_source = sorted({clip_id for clip_id, _ in selected} - available)
        if missing_source:
            raise RuntimeError(f"source archive misses selected clips: {missing_source[:10]}")
        for clip_id, split in selected:
            record_path = _record_path(root, clip_id)
            existing = _load_record(record_path)
            if existing is not None and existing.matches_resume(
                root=root,
                config_sha256=config.sha256,
                model_revision=config.model_revision,
            ):
                skipped += 1
                continue
            payload = reader.read_bytes(clip_id)
            frames, frame_indices = _decode_frames(payload, config.frame_count, modules)
            latent = _latent_from_frames(frames, vae, args, modules)
            shard_relative = Path("latents") / split / f"{clip_id}.safetensors"
            shard_path = root / shard_relative
            metadata = {
                "clip_id": clip_id,
                "split": split,
                "model_revision": config.model_revision,
                "config_sha256": config.sha256,
                "source_member_sha256": sha256_bytes(payload),
                "frame_indices": json.dumps(frame_indices),
            }
            _save_latent(shard_path, latent, metadata, modules)
            record = VideoLatentRecord(
                clip_id=clip_id,
                split=split,
                shard_path=shard_relative.as_posix(),
                tensor_key="latent",
                shard_sha256=sha256_file(shard_path),
                config_sha256=config.sha256,
                model_revision=config.model_revision,
                frame_indices=frame_indices,
                latent_shape=tuple(latent.shape),
                dtype=str(latent.dtype).removeprefix("torch."),
                source_member_sha256=sha256_bytes(payload),
            )
            atomic_json_write(record_path, record.to_dict())
            completed += 1
    elapsed = time.monotonic() - started
    report = {
        "status": "complete",
        "worker_index": args.worker_index,
        "worker_count": args.worker_count,
        "selected": len(selected),
        "completed": completed,
        "skipped": skipped,
        "elapsed_seconds": elapsed,
        "clips_per_second": completed / elapsed if elapsed and completed else 0.0,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(args.device)
        if str(args.device).startswith("cuda")
        else 0,
    }
    atomic_json_write(root / "worker-reports" / f"worker-{args.worker_index:02d}.json", report)
    return report


def finalize(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.output_root)
    records = read_latent_records(root)
    records.sort(key=lambda record: record.clip_id)
    manifest = root / "video_latent_manifest.jsonl"
    temporary = manifest.with_name(f".{manifest.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, manifest)
    finally:
        if temporary.exists():
            temporary.unlink()
    contract = load_split_contract(args.split_hashes)
    report = validate_video_latent_cache(root, contract)
    atomic_json_write(root / "validation-report.json", report)
    return {"status": "complete", **report}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-tar", type=Path)
    parser.add_argument("--split-hashes", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--model-id", default="zai-org/CogVideoX-2b")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", choices=("train", "validation", "test", "all"), default="all")
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args(argv)
    if args.worker_count <= 0 or not 0 <= args.worker_index < args.worker_count:
        parser.error("worker index must satisfy 0 <= index < worker count")
    if not args.finalize and (args.video_tar is None or args.model_cache is None):
        parser.error("--video-tar and --model-cache are required for cache workers")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = finalize(args) if args.finalize else cache_worker(args)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
