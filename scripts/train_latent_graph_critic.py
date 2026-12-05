#!/usr/bin/env python3
"""Train and gate a frozen SECI graph critic on clean CogVideoX VAE latents."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seci_data.generation_contract import load_split_contract
from seci_data.graph_gpu_model import (
    AFFECT_LABELS,
    MAX_ACTORS,
    RELATION_TYPES,
    TIME_BINS,
    build_graph_arrays,
    load_graph_targets,
)
from seci_data.latent_graph_critic import (
    LatentGraphCritic,
    build_frozen_critic_checkpoint,
    critic_loss,
    load_frozen_critic_checkpoint,
    zero_latent_diagnostics,
)
from seci_data.video_cache import VideoLatentRecord, read_latent_records


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _target_arrays(path: Path) -> tuple[dict[str, Any], list[str]]:
    graphs = load_graph_targets(path)
    ordered = sorted(graphs)
    arrays = build_graph_arrays(
        graphs, np.zeros((len(ordered), 1), dtype=np.float32), ordered
    )
    arrays["intensity"] = np.clip(arrays["intensity"], 0.0, 5.0) / 5.0
    arrays["intensity_mask"] = build_graph_arrays(
        graphs, np.zeros((len(ordered), 1), dtype=np.float32), ordered
    )["intensity"] >= 0
    arrays["edge"] = arrays["relation"].any(axis=-1).astype(np.float32)
    arrays["relation_mask"] = arrays["edge"].astype(bool)
    arrays["speech_mask"] = np.ones_like(arrays["speech"], dtype=bool)
    return arrays, ordered


class LatentGraphDataset:
    def __init__(
        self,
        cache_root: Path,
        records: Sequence[VideoLatentRecord],
        targets: Mapping[str, Any],
        index_by_id: Mapping[str, int],
    ) -> None:
        self.cache_root = cache_root
        self.records = list(records)
        self.targets = targets
        self.index_by_id = index_by_id

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        import torch
        from safetensors.torch import load_file

        record = self.records[index]
        latent = load_file(
            str(self.cache_root / record.shard_path), device="cpu"
        )[record.tensor_key]
        target_index = self.index_by_id[record.clip_id]
        target = {
            key: torch.from_numpy(np.asarray(self.targets[key][target_index]))
            for key in (
                "node_count", "presence", "affect", "affect_mask", "intensity",
                "intensity_mask", "edge", "relation", "relation_mask", "speech",
                "speech_mask",
            )
        }
        return latent, target, record.clip_id


def _clip_balanced_weights(
    records: Sequence[VideoLatentRecord], targets: Mapping[str, Any], index_by_id: Mapping[str, int]
) -> np.ndarray:
    indices = np.asarray([index_by_id[record.clip_id] for record in records])
    affect = np.asarray(targets["affect"])[indices].any(axis=(1, 2))
    relation = np.asarray(targets["relation"])[indices].any(axis=(1, 2, 3))
    labels = np.concatenate([affect, relation], axis=1)
    frequency = labels.sum(axis=0).clip(min=1)
    inverse = np.sqrt(len(records) / frequency)
    weights = np.where(labels, inverse[None, :], 1.0).max(axis=1)
    return weights / weights.mean()


def _binary_f1(true: np.ndarray, predicted: np.ndarray) -> float:
    true = true.astype(bool)
    predicted = predicted.astype(bool)
    tp = int((true & predicted).sum())
    fp = int((~true & predicted).sum())
    fn = int((true & ~predicted).sum())
    denominator = 2 * tp + fp + fn
    return 0.0 if denominator == 0 else 2.0 * tp / denominator


def _macro_f1(true: np.ndarray, predicted: np.ndarray, classes: int) -> float:
    scores = []
    for label in range(classes):
        scores.append(_binary_f1(true == label, predicted == label))
    return float(np.mean(scores))


def _relation_e2e_macro(
    true_relation: np.ndarray,
    edge_probability: np.ndarray,
    relation_logits: np.ndarray,
    presence: np.ndarray,
) -> float:
    true_label = true_relation.argmax(axis=-1)
    true_edge = true_relation.any(axis=-1)
    predicted_edge = edge_probability >= 0.5
    predicted_label = relation_logits.argmax(axis=-1)
    pair_mask = presence[:, :, None, :].astype(bool) & presence[:, None, :, :].astype(bool)
    pair_mask &= ~np.eye(MAX_ACTORS, dtype=bool)[None, :, :, None]
    scores = []
    for label in range(len(RELATION_TYPES)):
        true_class = (true_edge & (true_label == label))[pair_mask]
        predicted_class = (predicted_edge & (predicted_label == label))[pair_mask]
        scores.append(_binary_f1(true_class, predicted_class))
    return float(np.mean(scores))


def _metrics(outputs: Mapping[str, np.ndarray], targets: Mapping[str, np.ndarray]) -> dict[str, float]:
    presence_probability = 1.0 / (1.0 + np.exp(-outputs["presence"]))
    edge_probability = 1.0 / (1.0 + np.exp(-outputs["edge"]))
    speech_probability = 1.0 / (1.0 + np.exp(-outputs["speech"]))
    affect_mask = targets["affect_mask"].astype(bool)
    affect_true = targets["affect"].argmax(axis=-1)[affect_mask]
    affect_predicted = outputs["affect"].argmax(axis=-1)[affect_mask]
    temporal_scores = [
        _binary_f1(
            targets["presence"][..., index], presence_probability[..., index] >= 0.5
        )
        for index in range(TIME_BINS)
    ]
    return {
        "node_count_macro_f1": _macro_f1(
            targets["node_count"], outputs["node_count"].argmax(axis=-1), MAX_ACTORS + 1
        ),
        "presence_f1": _binary_f1(targets["presence"], presence_probability >= 0.5),
        "affect_top1_macro_f1": _macro_f1(
            affect_true, affect_predicted, len(AFFECT_LABELS)
        ) if len(affect_true) else 0.0,
        "relation_macro_f1": _relation_e2e_macro(
            targets["relation"], edge_probability, outputs["relation"], targets["presence"]
        ),
        "speech_f1": _binary_f1(targets["speech"], speech_probability >= 0.5),
        "temporal_presence_f1": float(np.mean(temporal_scores)),
    }


def _evaluate(model, loader, device) -> tuple[dict[str, float], float]:
    import torch

    collected_outputs: dict[str, list[np.ndarray]] = {}
    collected_targets: dict[str, list[np.ndarray]] = {}
    losses = []
    model.eval()
    with torch.no_grad():
        for latent, target, _ in loader:
            latent = latent.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(latent)
                loss = critic_loss(output, target)
            losses.append(float(loss.total.item()))
            for key in ("node_count", "presence", "affect", "edge", "relation", "speech"):
                collected_outputs.setdefault(key, []).append(output[key].float().cpu().numpy())
            for key in (
                "node_count", "presence", "affect", "affect_mask", "relation", "speech"
            ):
                collected_targets.setdefault(key, []).append(target[key].numpy())
    outputs = {key: np.concatenate(values) for key, values in collected_outputs.items()}
    targets = {key: np.concatenate(values) for key, values in collected_targets.items()}
    return _metrics(outputs, targets), float(np.mean(losses))


def _prior_metrics(
    train_records: Sequence[VideoLatentRecord],
    validation_records: Sequence[VideoLatentRecord],
    targets: Mapping[str, Any],
    index_by_id: Mapping[str, int],
) -> dict[str, float]:
    train = np.asarray([index_by_id[record.clip_id] for record in train_records])
    validation = np.asarray([index_by_id[record.clip_id] for record in validation_records])
    train_presence = targets["presence"][train]
    validation_presence = targets["presence"][validation]
    presence_prior = train_presence.mean(axis=0) >= 0.5
    speech_prior = targets["speech"][train].mean(axis=0) >= 0.5
    affect_counts = targets["affect"][train].sum(axis=(0, 1, 2))
    affect_label = int(affect_counts.argmax())
    validation_affect_mask = targets["affect_mask"][validation].astype(bool)
    validation_affect = targets["affect"][validation].argmax(axis=-1)[validation_affect_mask]
    temporal = [
        _binary_f1(
            validation_presence[..., index],
            np.broadcast_to(presence_prior[..., index], validation_presence[..., index].shape),
        )
        for index in range(TIME_BINS)
    ]
    return {
        "presence_f1": _binary_f1(
            validation_presence, np.broadcast_to(presence_prior, validation_presence.shape)
        ),
        "affect_top1_macro_f1": _macro_f1(
            validation_affect,
            np.full_like(validation_affect, affect_label),
            len(AFFECT_LABELS),
        ) if len(validation_affect) else 0.0,
        "relation_macro_f1": 0.0,
        "speech_f1": _binary_f1(
            targets["speech"][validation],
            np.broadcast_to(speech_prior, targets["speech"][validation].shape),
        ),
        "temporal_presence_f1": float(np.mean(temporal)),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--graph-targets", type=Path, required=True)
    parser.add_argument("--split-hashes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vae-snapshot-sha256", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--spatial-channels", type=int, default=64)
    parser.add_argument("--temporal-layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--relation-rank", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--smoke-overfit", action="store_true")
    parser.add_argument("--max-clips", type=int)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(args.seed)
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    device = torch.device(args.device)
    targets, ordered_ids = _target_arrays(args.graph_targets)
    index_by_id = {clip_id: index for index, clip_id in enumerate(ordered_ids)}
    records = read_latent_records(args.cache_root)
    if args.max_clips is not None:
        records = records[: args.max_clips]
    unknown = sorted({record.clip_id for record in records} - set(index_by_id))
    if unknown:
        raise ValueError(f"latent cache contains unknown graph IDs: {unknown[:10]}")
    by_split = {
        split: [record for record in records if record.split == split]
        for split in ("train", "validation", "test")
    }
    if args.smoke_overfit:
        if not by_split["train"]:
            raise ValueError("smoke cache has no training records")
        by_split["validation"] = list(by_split["train"])
        by_split["test"] = list(by_split["train"])
    elif any(not by_split[split] for split in by_split):
        raise ValueError({split: len(value) for split, value in by_split.items()})
    datasets = {
        split: LatentGraphDataset(args.cache_root, values, targets, index_by_id)
        for split, values in by_split.items()
    }
    weights = _clip_balanced_weights(by_split["train"], targets, index_by_id)
    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        len(weights),
        replacement=True,
        generator=generator,
    )
    loaders = {
        "train": DataLoader(
            datasets["train"], batch_size=args.batch_size, sampler=sampler,
            num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
        ),
        "validation": DataLoader(
            datasets["validation"], batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
        ),
        "test": DataLoader(
            datasets["test"], batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
        ),
    }
    model = LatentGraphCritic(
        hidden_dim=args.hidden_dim,
        spatial_channels=args.spatial_channels,
        temporal_layers=args.temporal_layers,
        heads=args.heads,
        relation_rank=args.relation_rank,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    curve, best_state, best_score, stale = [], None, -math.inf, 0
    started = time.monotonic()
    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        for latent, target, _ in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            latent = latent.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(latent)
                loss = critic_loss(output, target)
            scaler.scale(loss.total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.total.item()))
        validation_metrics, validation_loss = _evaluate(model, loaders["validation"], device)
        score = sum(
            validation_metrics[key]
            for key in (
                "presence_f1", "affect_top1_macro_f1", "relation_macro_f1",
                "speech_f1", "temporal_presence_f1",
            )
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)),
            "validation_loss": validation_loss,
            "score": score,
            **validation_metrics,
        }
        curve.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
        if score > best_score + 1e-5:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if not args.smoke_overfit and stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("critic training produced no checkpoint")
    model.load_state_dict(best_state)
    validation_metrics, validation_loss = _evaluate(model, loaders["validation"], device)
    test_metrics, test_loss = _evaluate(model, loaders["test"], device)
    prior = _prior_metrics(
        by_split["train"], by_split["validation"], targets, index_by_id
    )
    diagnostics = zero_latent_diagnostics(model, device=device)
    summary = {
        "status": "complete",
        "smoke_overfit": args.smoke_overfit,
        "split_counts": {key: len(value) for key, value in by_split.items()},
        "curve": curve,
        "validation_metrics": validation_metrics,
        "validation_loss": validation_loss,
        "prior_metrics": prior,
        "test_metrics": test_metrics,
        "test_loss": test_loss,
        "zero_latent_diagnostics": diagnostics,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda" else 0,
    }
    if args.smoke_overfit:
        if min(row["train_loss"] for row in curve[-min(3, len(curve)):]) >= curve[0]["train_loss"]:
            raise RuntimeError("critic smoke loss did not decrease")
        torch.save(
            {"architecture": model.architecture_config, "state_dict": best_state, "smoke": True},
            args.output_dir / "smoke_checkpoint.pt",
        )
    else:
        split_contract = load_split_contract(args.split_hashes)
        gate_keys = (
            "presence_f1", "affect_top1_macro_f1", "relation_macro_f1",
            "speech_f1", "temporal_presence_f1",
        )
        checkpoint = build_frozen_critic_checkpoint(
            model,
            split_contract_sha256=split_contract.sha256,
            vae_snapshot_sha256=args.vae_snapshot_sha256,
            validation_metrics={key: validation_metrics[key] for key in gate_keys},
            prior_metrics={key: prior[key] for key in gate_keys},
            architecture=model.architecture_config,
        )
        checkpoint_path = args.output_dir / "critic_frozen.pt"
        torch.save(checkpoint, checkpoint_path)
        load_frozen_critic_checkpoint(
            torch.load(checkpoint_path, map_location="cpu", weights_only=False),
            expected_split_contract_sha256=split_contract.sha256,
            expected_vae_snapshot_sha256=args.vae_snapshot_sha256,
        )
        summary["checkpoint"] = str(checkpoint_path)
        summary["test_evaluated_once_after_freeze"] = True
    _atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps({"status": "complete", "output": str(args.output_dir)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
