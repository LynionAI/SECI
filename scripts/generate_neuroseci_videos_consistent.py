#!/usr/bin/env python3
"""Generate matched CogVideoX videos from trained NeuroSECI checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import av
import numpy as np
import torch

from seci_data.cogvideox_conditioning import (
    attach_matched_cross_attention_lora,
    condition_forward_inputs,
    load_frozen_cogvideox,
)
from seci_data.generation_adapter import NeuroSECIConditioner
from seci_data.generation_evaluation import matched_generation_seed
from seci_data.generation_inference import load_selected_conditions, torch_condition_row


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _neutralize(
    brain: torch.Tensor, graph: dict[str, torch.Tensor], mode: str
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if mode == "graph_only":
        brain = torch.zeros_like(brain)
    elif mode == "brain_only":
        graph = {key: torch.zeros_like(value) for key, value in graph.items()}
        graph["node_count"][:, 0] = 1.0
        graph["affect"].fill_(1.0 / graph["affect"].shape[-1])
        graph["relation"].fill_(1.0 / graph["relation"].shape[-1])
        graph["modality_reliability"].fill_(
            1.0 / graph["modality_reliability"].shape[-1]
        )
    return brain, graph


def _load_models(args: argparse.Namespace, config: dict[str, Any]):
    from diffusers import AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXPipeline

    if float(config.get("latent_injection_scale", 0.0)) != 0.0:
        raise ValueError("This generator does not implement latent injection; refusing mismatched inference")
    checkpoint_path = args.checkpoint or args.run_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = Path(config["model"])
    transformer = load_frozen_cogvideox(model, torch_dtype=torch.bfloat16)
    attach_matched_cross_attention_lora(
        transformer, rank=int(config["lora_rank"]), alpha=int(config["lora_alpha"])
    )
    named = dict(transformer.named_parameters())
    for name, value in checkpoint["transformer_trainable"].items():
        if name not in named:
            raise ValueError(f"checkpoint transformer parameter is absent: {name}")
        named[name].data.copy_(value.to(dtype=named[name].dtype))
    conditioner = NeuroSECIConditioner(
        brain_dim=384,
        conditioning_dim=int(transformer.config.text_embed_dim),
        internal_dim=256,
        brain_token_count=8,
        heads=8,
        layers=2,
        dropout=0.0,
        graph_token_pooling=config.get("graph_token_pooling", "dense"),
    )
    conditioner.load_state_dict(checkpoint["conditioner"], strict=True)
    conditioner.requires_grad_(False).eval().to(args.device)
    transformer.requires_grad_(False).eval().to(args.device)
    vae = AutoencoderKLCogVideoX.from_pretrained(
        model, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True
    )
    vae.requires_grad_(False).eval().to(args.device)
    vae.enable_slicing()
    vae.enable_tiling()
    scheduler = CogVideoXDDIMScheduler.from_pretrained(
        model, subfolder="scheduler", local_files_only=True
    )
    pipeline = CogVideoXPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=vae,
        transformer=transformer,
        scheduler=scheduler,
    )
    pipeline.set_progress_bar_config(disable=True)
    return pipeline, conditioner, checkpoint_path


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _export_video(frames: Sequence[Any], path: str, *, fps: int) -> None:
    """Encode RGB frames with the already pinned PyAV/FFmpeg runtime."""

    if not frames:
        raise ValueError("cannot export an empty video")
    with av.open(path, mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        first = np.asarray(frames[0].convert("RGB"), dtype=np.uint8)
        stream.width = int(first.shape[1])
        stream.height = int(first.shape[0])
        stream.pix_fmt = "yuv420p"
        for frame in frames:
            value = np.asarray(frame.convert("RGB"), dtype=np.uint8)
            video_frame = av.VideoFrame.from_ndarray(value, format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--condition-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--allow-training-clips", action="store_true")
    parser.add_argument("--cfg-unconditional", choices=("learned_null", "legacy_zero"), default="learned_null")
    parser.add_argument("--condition-intervention", choices=("matched", "null", "paired_wrong"), default="matched")
    parser.add_argument("--brain-intervention", choices=("full", "zero", "shuffled"), default="full")
    parser.add_argument("--graph-intervention", choices=("full", "zero", "shuffled"), default="full")
    parser.add_argument("--max-clips", type=int, default=200)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--base-seed", type=int, default=20261123)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=3.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.split == "train" and not args.allow_training_clips:
        parser.error("Training-clip generation is diagnostic only; pass --allow-training-clips explicitly")
    if args.worker_count <= 0 or not 0 <= args.worker_index < args.worker_count:
        parser.error("worker index must satisfy 0 <= index < worker count")
    if args.max_clips <= 0 or args.num_inference_steps <= 0:
        parser.error("max clips and inference steps must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = json.loads((args.run_dir / "run-config.json").read_text())
    arrays = load_selected_conditions(
        args.condition_root,
        split=args.split,
        seed=args.base_seed,
        max_clips=args.max_clips,
        brain_intervention=args.brain_intervention,
        graph_intervention=args.graph_intervention,
    )
    selected = list(range(args.worker_index, len(arrays["clip_id"]), args.worker_count))
    if args.dry_run:
        print(json.dumps({"status": "dry-run", "selected": len(selected)}))
        return 0
    pipeline, conditioner, checkpoint_path = _load_models(args, config)
    checkpoint_sha256 = _sha256(checkpoint_path)
    mode = str(config["mode"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed = skipped = 0
    started = time.monotonic()
    for index in selected:
        row = torch_condition_row(arrays, index)
        clip_id, subject_id = row["clip_id"], row["subject_id"]
        seed = matched_generation_seed(
            clip_id,
            subject_id,
            sample_index=args.sample_index,
            base_seed=args.base_seed,
        )
        video_path = args.output_dir / "videos" / f"{clip_id}.mp4"
        record_path = args.output_dir / "records" / f"{clip_id}.json"
        if video_path.is_file() and record_path.is_file():
            existing = json.loads(record_path.read_text())
            if existing.get("video_sha256") != _sha256(video_path):
                raise ValueError(f"Video integrity check failed: {video_path}; quarantine the damaged artifact before regenerating")
            if (
                existing.get("checkpoint_sha256") == checkpoint_sha256
                and existing.get("inference_version") == "20261129-learned-null-fp32-conditioner-v2"
                and existing.get("clip_id") == clip_id
                and existing.get("subject_id") == subject_id
                and existing.get("split") == args.split
                and existing.get("seed") == seed
                and existing.get("brain_intervention", "full") == args.brain_intervention
                and existing.get("graph_intervention", "full") == args.graph_intervention
                and existing.get("cfg_unconditional") == args.cfg_unconditional
                and existing.get("condition_intervention") == args.condition_intervention
                and existing.get("num_inference_steps") == args.num_inference_steps
                and existing.get("guidance_scale") == args.guidance_scale
                and existing.get("condition_cache_sha256") == _sha256(args.condition_root / "manifest.json")
                and existing.get("frame_size") == [args.height, args.width]
                and existing.get("num_frames") == args.num_frames
                and existing.get("fps") == args.fps
            ):
                skipped += 1
                continue
            raise ValueError(
                f"Existing output {record_path} has a different inference identity. "
                "Use a new output directory to preserve the previous experiment."
            )
        condition_row = row
        if args.condition_intervention == "paired_wrong":
            if len(arrays["clip_id"]) < 2:
                raise ValueError("A paired wrong-condition control requires at least two clips")
            condition_row = torch_condition_row(arrays, (index + 1) % len(arrays["clip_id"]))
            assert condition_row["clip_id"] != clip_id
        brain = condition_row["brain_embedding"].to(args.device)
        graph = {key: value.to(args.device) for key, value in condition_row["graph"].items()}
        brain, graph = _neutralize(brain, graph, mode)
        with torch.inference_mode():
            tokens = conditioner(brain, graph, dropout_probability=0.0)
            prompt = condition_forward_inputs(
                tokens,
                expected_width=int(pipeline.transformer.config.text_embed_dim),
                expected_length=int(pipeline.transformer.config.max_text_seq_length),
            )["encoder_hidden_states"].to(torch.bfloat16)
            null_tokens = conditioner(brain, graph, dropout_probability=1.0)
            learned_null = condition_forward_inputs(
                null_tokens,
                expected_width=int(pipeline.transformer.config.text_embed_dim),
                expected_length=int(pipeline.transformer.config.max_text_seq_length),
            )["encoder_hidden_states"].to(torch.bfloat16)
            negative = learned_null if args.cfg_unconditional == "learned_null" else torch.zeros_like(prompt)
            if args.condition_intervention == "null":
                prompt = learned_null
            generator = torch.Generator(device=args.device).manual_seed(seed)
            # Match training: conditioner FP32, transformer BF16 autocast.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = pipeline(
                    prompt_embeds=prompt,
                    negative_prompt_embeds=negative,
                    height=args.height,
                    width=args.width,
                    num_frames=args.num_frames,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    generator=generator,
                )
        video_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            dir=video_path.parent, prefix=f".{clip_id}.", suffix=".mp4"
        )
        os.close(descriptor)
        try:
            _export_video(result.frames[0], temporary, fps=args.fps)
            os.replace(temporary, video_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        record = {
            "schema_version": "seci-generated-video-v1",
            "inference_version": "20261129-learned-null-fp32-conditioner-v2",
            "cfg_unconditional": args.cfg_unconditional,
            "condition_intervention": args.condition_intervention,
            "condition_source_clip_id": condition_row["clip_id"] if args.condition_intervention != "null" else None,
            "condition_source_subject_id": condition_row["subject_id"] if args.condition_intervention != "null" else None,
            "condition_cache_sha256": _sha256(args.condition_root / "manifest.json"),
            "diagnostic_training_clip": args.split == "train",
            "frame_size": [args.height, args.width],
            "num_frames": args.num_frames,
            "fps": args.fps,
            "clip_id": clip_id,
            "subject_id": subject_id,
            "split": args.split,
            "mode": mode,
            "brain_intervention": args.brain_intervention,
            "graph_intervention": args.graph_intervention,
            "seed": seed,
            "sample_index": args.sample_index,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "video": str(video_path.relative_to(args.output_dir)),
            "video_sha256": _sha256(video_path),
            "num_inference_steps": args.num_inference_steps,
            "guidance_scale": args.guidance_scale,
        }
        _atomic_json(record_path, record)
        completed += 1
        print(json.dumps({"status": "complete", "clip_id": clip_id, "seed": seed}), flush=True)
    summary = {
        "status": "complete",
        "selected": len(selected),
        "completed": completed,
        "skipped": skipped,
        "elapsed_seconds": time.monotonic() - started,
        "checkpoint_sha256": checkpoint_sha256,
    }
    if args.worker_count == 1:
        manifest = args.output_dir / "generated_manifest.jsonl"
        temporary = manifest.with_name(f".{manifest.name}.{os.getpid()}.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for record_path in sorted((args.output_dir / "records").glob("*.json")):
                handle.write(json.dumps(json.loads(record_path.read_text()), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, manifest)
    _atomic_json(args.output_dir / f"worker-{args.worker_index:02d}.json", summary)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
