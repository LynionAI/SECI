#!/usr/bin/env python3
"""Train matched SECI adapters and CogVideoX joint-attention LoRA weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

from seci_data.closed_loop_training import (
    assert_resume_identity,
    closed_loop_objective,
    cross_subject_pairs,
    deterministic_one_subject_indices,
    diffusion_target,
    predict_clean_latent,
    soft_graph_cycle_components,
    validation_is_improvement,
    validation_selection_score,
    valid_training_timesteps,
)
from seci_data.cogvideox_conditioning import (
    attach_matched_cross_attention_lora,
    condition_forward_inputs,
    load_frozen_cogvideox,
    prepare_cogvideox_rotary_embeddings,
    trainable_parameter_manifest,
)
from seci_data.generation_adapter import NeuroSECIConditioner
from seci_data.generation_contract import canonical_json_sha256, sha256_file
from seci_data.graph_video_alignment import GraphVideoAligner
from seci_data.latent_graph_critic import (
    LatentGraphCritic,
    load_frozen_critic_checkpoint,
)
from seci_data.video_cache import read_latent_records


GRAPH_FIELDS = (
    "node_count", "presence", "affect", "intensity", "edge", "relation", "speech",
    "modality_reliability",
)


@lru_cache(maxsize=64)
def _load_latent(path: str) -> torch.Tensor:
    return load_file(path, device="cpu")["latent"]


class ClosedLoopDataset(Dataset):
    def __init__(
        self,
        *,
        latent_root: Path,
        condition_root: Path,
        split: str,
        condition_kind: str,
        max_clips: int | None,
        contrastive_negative_count: int = 1,
    ) -> None:
        records = [record for record in read_latent_records(latent_root) if record.split == split]
        if not records:
            raise FileNotFoundError(f"no latent records for split {split!r}")
        by_clip = {record.clip_id: record for record in records}
        if max_clips is not None:
            allowed = set(sorted(by_clip)[:max_clips])
            by_clip = {key: value for key, value in by_clip.items() if key in allowed}
        shards = sorted((condition_root / condition_kind / split).glob("*.npz"))
        if not shards:
            raise FileNotFoundError(f"no {condition_kind}/{split} condition shards")
        collected: dict[str, list[np.ndarray]] = {}
        for shard in shards:
            with np.load(shard, allow_pickle=False) as archive:
                clip = archive["clip_id"].astype(str)
                mask = np.asarray([value in by_clip for value in clip], dtype=bool)
                if not mask.any():
                    continue
                for key in archive.files:
                    if key in {"checkpoint_sha256", "split", "condition_kind"}:
                        continue
                    collected.setdefault(key, []).append(archive[key][mask])
        if not collected:
            raise ValueError("condition cache and latent cache have no shared clip IDs")
        self.arrays = {key: np.concatenate(values, axis=0) for key, values in collected.items()}
        self.latent_paths = {
            clip_id: str((latent_root / record.shard_path).resolve())
            for clip_id, record in by_clip.items()
        }
        order = np.lexsort((self.arrays["subject_id"], self.arrays["clip_id"]))
        self.arrays = {key: value[order] for key, value in self.arrays.items()}
        self.contrastive_negative_count = contrastive_negative_count

    def __len__(self) -> int:
        return len(self.arrays["clip_id"])

    def __getitem__(self, index: int) -> dict[str, Any]:
        clip_id = str(self.arrays["clip_id"][index])
        negative_indices: list[int] = []
        used: set[int] = set()
        for slot in range(self.contrastive_negative_count):
            start = max(1, (slot + 1) * len(self) // (self.contrastive_negative_count + 1))
            for offset in range(len(self)):
                candidate = (index + start + offset) % len(self)
                if (
                    candidate not in used
                    and str(self.arrays["clip_id"][candidate]) != clip_id
                ):
                    negative_indices.append(candidate)
                    used.add(candidate)
                    break
        if not negative_indices:
            raise ValueError("contrastive training requires a different-clip negative")
        negative_index = negative_indices[0]
        item: dict[str, Any] = {
            "clip_id": clip_id,
            "subject_id": str(self.arrays["subject_id"][index]),
            "latent": _load_latent(self.latent_paths[clip_id]).clone(),
            "brain_embedding": torch.from_numpy(self.arrays["brain_embedding"][index]).float(),
            "negative_brain_embedding": torch.from_numpy(
                self.arrays["brain_embedding"][negative_index]
            ).float(),
        }
        for field in GRAPH_FIELDS:
            item[field] = torch.from_numpy(self.arrays[f"graph_{field}"][index]).float()
            item[f"negative_{field}"] = torch.from_numpy(
                self.arrays[f"graph_{field}"][negative_index]
            ).float()
        item["negative_clip_id"] = str(self.arrays["clip_id"][negative_index])
        item["contrastive_negative_brain_embedding"] = torch.stack(
            [
                torch.from_numpy(self.arrays["brain_embedding"][candidate]).float()
                for candidate in negative_indices
            ]
        )
        for field in GRAPH_FIELDS:
            item[f"contrastive_negative_{field}"] = torch.stack(
                [
                    torch.from_numpy(self.arrays[f"graph_{field}"][candidate]).float()
                    for candidate in negative_indices
                ]
            )
        return item


def _neutralize(
    brain: torch.Tensor, graph: dict[str, torch.Tensor], mode: str
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if mode == "graph_only":
        brain = torch.zeros_like(brain)
    if mode == "brain_only":
        graph = {key: torch.zeros_like(value) for key, value in graph.items()}
        graph["node_count"][:, 0] = 1.0
        graph["affect"].fill_(1.0 / graph["affect"].shape[-1])
        graph["relation"].fill_(1.0 / graph["relation"].shape[-1])
        graph["modality_reliability"].fill_(
            1.0 / graph["modality_reliability"].shape[-1]
        )
    return brain, graph


def _load_critic(args: argparse.Namespace, device: torch.device) -> LatentGraphCritic | None:
    if args.cycle_weight == 0.0:
        return None
    checkpoint = torch.load(args.critic_checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("smoke") is True:
        if not args.allow_smoke_critic:
            raise ValueError("smoke critic is prohibited outside an explicit smoke run")
        model = LatentGraphCritic(**checkpoint["architecture"])
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.requires_grad_(False).eval()
    else:
        model = load_frozen_critic_checkpoint(
            checkpoint,
            expected_split_contract_sha256=args.split_contract_sha256,
            expected_vae_snapshot_sha256=args.vae_snapshot_sha256,
        )
    return model.to(device)


def _load_semantic_aligner(
    args: argparse.Namespace, device: torch.device
) -> GraphVideoAligner | None:
    if args.semantic_alignment_weight == 0.0 and args.semantic_counterfactual_weight == 0.0:
        return None
    payload = torch.load(
        args.semantic_aligner_checkpoint, map_location="cpu", weights_only=False
    )
    stored_args = payload.get("args", {})
    critic_path = Path(stored_args["critic_checkpoint"])
    critic = torch.load(critic_path, map_location="cpu", weights_only=False)
    model = GraphVideoAligner(
        embedding_dim=int(stored_args.get("embedding_dim", 256)),
        video_encoder_config=critic["architecture"],
        temperature=float(stored_args.get("temperature", 0.07)),
    )
    model.load_state_dict(payload["model"], strict=True)
    model.requires_grad_(False).eval()
    return model.to(device)


def _semantic_alignment_objective(
    aligner: GraphVideoAligner | None,
    clean: torch.Tensor,
    correct_graph: dict[str, torch.Tensor],
    negative_graphs: Sequence[dict[str, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    if aligner is None:
        zero = clean.new_zeros((), dtype=torch.float32)
        return zero, zero
    video = aligner.encode_video(clean)
    graph_values = [aligner.encode_graph(correct_graph)] + [
        aligner.encode_graph(value) for value in negative_graphs
    ]
    scale = aligner.logit_scale.clamp(max=4.605170186).exp()
    logits = scale * torch.stack(
        [(video * value).sum(dim=-1) for value in graph_values], dim=1
    )
    target = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(logits.float(), target)
    accuracy = (logits.argmax(dim=1) == 0).float().mean()
    return loss, accuracy


def _semantic_counterfactual_objective(
    aligner: GraphVideoAligner | None,
    correct_clean: torch.Tensor,
    wrong_clean: torch.Tensor,
    correct_graph: dict[str, torch.Tensor],
    wrong_graph: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if aligner is None:
        zero = correct_clean.new_zeros((), dtype=torch.float32)
        return zero, zero, zero
    correct_video = aligner.encode_video(correct_clean)
    wrong_video = aligner.encode_video(wrong_clean)
    correct_value = aligner.encode_graph(correct_graph)
    wrong_value = aligner.encode_graph(wrong_graph)
    scale = aligner.logit_scale.clamp(max=4.605170186).exp()
    correct_logits = scale * torch.stack(
        (
            (correct_video * correct_value).sum(dim=-1),
            (correct_video * wrong_value).sum(dim=-1),
        ),
        dim=1,
    )
    wrong_logits = scale * torch.stack(
        (
            (wrong_video * wrong_value).sum(dim=-1),
            (wrong_video * correct_value).sum(dim=-1),
        ),
        dim=1,
    )
    target = torch.zeros(
        correct_logits.shape[0], device=correct_logits.device, dtype=torch.long
    )
    loss = 0.5 * (
        torch.nn.functional.cross_entropy(correct_logits.float(), target)
        + torch.nn.functional.cross_entropy(wrong_logits.float(), target)
    )
    accuracy = 0.5 * (
        (correct_logits.argmax(dim=1) == 0).float().mean()
        + (wrong_logits.argmax(dim=1) == 0).float().mean()
    )
    response_distance = (correct_video - wrong_video).square().sum(dim=-1).sqrt().mean()
    return loss, accuracy, response_distance


def _identity(args: argparse.Namespace) -> dict[str, Any]:
    payload = {
        "model_revision": args.model_revision,
        "mode": args.mode,
        "seed": args.seed,
        "rank": args.lora_rank,
        "alpha": args.lora_alpha,
        "cycle_weight": args.cycle_weight,
        "learning_rate": args.learning_rate,
        "gradient_accumulation": args.gradient_accumulation,
        "latent_scale_ratio": args.latent_scale_ratio,
        "condition_ranking_weight": args.condition_ranking_weight,
        "condition_ranking_margin": args.condition_ranking_margin,
        "counterfactual_cycle_weight": args.counterfactual_cycle_weight,
        "prediction_separation_weight": args.prediction_separation_weight,
        "prediction_separation_margin": args.prediction_separation_margin,
        "condition_contrastive_weight": args.condition_contrastive_weight,
        "branch_contrastive_weight": args.branch_contrastive_weight,
        "condition_contrastive_temperature": args.condition_contrastive_temperature,
        "contrastive_negative_count": args.contrastive_negative_count,
        "minimum_timestep_fraction": args.minimum_timestep_fraction,
        "validation_timestep_fraction": args.validation_timestep_fraction,
        "latent_injection_scale": args.latent_injection_scale,
        "latent_pooling": args.latent_pooling,
        "graph_token_pooling": args.graph_token_pooling,
        "semantic_alignment_weight": args.semantic_alignment_weight,
        "semantic_counterfactual_weight": args.semantic_counterfactual_weight,
        "semantic_aligner_sha256": (
            sha256_file(args.semantic_aligner_checkpoint)
            if args.semantic_aligner_checkpoint is not None
            else None
        ),
    }
    return {
        "run_config_sha256": canonical_json_sha256(payload),
        "condition_cache_sha256": sha256_file(args.condition_root / "manifest.json"),
        "latent_cache_sha256": _latent_cache_sha256(args.latent_root),
        "model_revision": args.model_revision,
    }


def _latent_cache_sha256(root: Path) -> str:
    manifest = root / "video_latent_manifest.jsonl"
    if manifest.is_file():
        return sha256_file(manifest)
    records = sorted((root / "records").glob("[0-9][0-9][0-9][0-9][0-9][0-9].json"))
    if not records:
        raise FileNotFoundError(f"latent cache has no manifest or atomic records: {root}")
    digest = hashlib.sha256()
    for path in records:
        digest.update(path.name.encode("ascii"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\n")
    return digest.hexdigest()


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _save_checkpoint(
    path: Path,
    *,
    conditioner: torch.nn.Module,
    transformer: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    identity: dict[str, Any],
    global_step: int,
    curve: list[dict[str, float]],
    validation_curve: list[dict[str, float]],
) -> None:
    trainable_transformer = {
        name: value.detach().cpu()
        for name, value in transformer.named_parameters()
        if value.requires_grad
    }
    payload = {
        "schema_version": "seci-closed-loop-v1",
        "identity": {**identity, "global_step": global_step},
        "conditioner": conditioner.state_dict(),
        "transformer_trainable": trainable_transformer,
        "optimizer": optimizer.state_dict(),
        "curve": curve,
        "validation_curve": validation_curve,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
    }
    _atomic_torch_save(path, payload)


def _load_resume(
    path: Path,
    *,
    conditioner: torch.nn.Module,
    transformer: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    identity: dict[str, Any],
) -> tuple[int, list[dict[str, float]], list[dict[str, float]]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != "seci-closed-loop-v1":
        raise ValueError("unsupported closed-loop checkpoint schema")
    candidate = dict(payload["identity"])
    expected = {**identity, "global_step": candidate.get("global_step")}
    assert_resume_identity(expected, candidate)
    conditioner.load_state_dict(payload["conditioner"], strict=True)
    named = dict(transformer.named_parameters())
    for name, value in payload["transformer_trainable"].items():
        named[name].data.copy_(value.to(device=named[name].device, dtype=named[name].dtype))
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng_state"])
    torch.cuda.set_rng_state_all(payload["cuda_rng_state"])
    random.setstate(payload["python_rng_state"])
    np.random.set_state(payload["numpy_rng_state"])
    return (
        int(candidate["global_step"]),
        list(payload["curve"]),
        list(payload.get("validation_curve", [])),
    )


def _load_initialization(
    path: Path,
    *,
    conditioner: torch.nn.Module,
    transformer: torch.nn.Module,
) -> None:
    """Warm-start trainable weights while resetting schedule and optimizer state."""

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != "seci-closed-loop-v1":
        raise ValueError("unsupported closed-loop initialization checkpoint schema")
    current = conditioner.state_dict()
    initialization = {
        name: value
        for name, value in payload["conditioner"].items()
        if name in current and tuple(value.shape) == tuple(current[name].shape)
    }
    missing, unexpected = conditioner.load_state_dict(initialization, strict=False)
    allowed_missing = {
        name
        for name in conditioner.state_dict()
        if name.startswith("latent_conditioner.")
        or name == "latent_injection_scale"
        or name == "null_embedding"
    }
    if unexpected or set(missing) - allowed_missing:
        raise ValueError(
            "initialization conditioner mismatch: "
            f"missing={sorted(set(missing) - allowed_missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    named = dict(transformer.named_parameters())
    missing = sorted(set(payload["transformer_trainable"]) - set(named))
    if missing:
        raise ValueError(f"initialization transformer parameters are absent: {missing[:5]}")
    for name, value in payload["transformer_trainable"].items():
        named[name].data.copy_(value.to(device=named[name].device, dtype=named[name].dtype))


@torch.no_grad()
def _validation_pass(
    *,
    loader: DataLoader,
    conditioner: torch.nn.Module,
    transformer: torch.nn.Module,
    critic: LatentGraphCritic | None,
    semantic_aligner: GraphVideoAligner | None,
    scheduler: Any,
    args: argparse.Namespace,
    device: torch.device,
    global_step: int,
) -> dict[str, float]:
    conditioner.eval()
    transformer.eval()
    totals: dict[str, float] = {}
    examples = 0
    for batch_index, batch in enumerate(loader):
        latent = batch["latent"].to(device, non_blocking=True).float()
        latent = latent * args.latent_scale_ratio
        hidden = latent.permute(0, 2, 1, 3, 4).to(torch.bfloat16)
        brain = batch["brain_embedding"].to(device, non_blocking=True)
        graph = {
            field: batch[field].to(device, non_blocking=True) for field in GRAPH_FIELDS
        }
        graph_targets = {
            key: value for key, value in graph.items() if key != "modality_reliability"
        }
        negative_brain = batch["negative_brain_embedding"].to(device, non_blocking=True)
        negative_graph = {
            field: batch[f"negative_{field}"].to(device, non_blocking=True)
            for field in GRAPH_FIELDS
        }
        negative_graph_targets = {
            key: value
            for key, value in negative_graph.items()
            if key != "modality_reliability"
        }
        brain, conditioned_graph = _neutralize(brain, graph, args.mode)
        negative_brain, negative_conditioned_graph = _neutralize(
            negative_brain, negative_graph, args.mode
        )
        tokens = conditioner(brain, conditioned_graph, dropout_probability=0.0)
        condition = condition_forward_inputs(
            tokens,
            expected_width=int(transformer.config.text_embed_dim),
            expected_length=int(transformer.config.max_text_seq_length),
        )["encoder_hidden_states"].to(torch.bfloat16)
        generator = torch.Generator(device=device).manual_seed(
            args.seed + 100_003 + batch_index
        )
        noise = torch.randn(
            hidden.shape, generator=generator, device=device, dtype=hidden.dtype
        )
        timesteps = torch.full(
            (hidden.shape[0],),
            round(
                (scheduler.config.num_train_timesteps - 1)
                * args.validation_timestep_fraction
            ),
            device=device,
            dtype=torch.long,
        )
        noisy = scheduler.add_noise(hidden, noise, timesteps)
        alpha = scheduler.alphas_cumprod.to(device=device)[timesteps]
        target = diffusion_target(
            hidden, noise, alpha, prediction_type=scheduler.config.prediction_type
        )
        rotary = prepare_cogvideox_rotary_embeddings(
            transformer,
            latent_frames=hidden.shape[1],
            latent_height=hidden.shape[3],
            latent_width=hidden.shape[4],
            device=device,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = transformer(
                hidden_states=conditioner.inject_latent(noisy, tokens),
                encoder_hidden_states=condition,
                timestep=timesteps,
                image_rotary_emb=rotary,
                return_dict=False,
            )[0]
            clean = predict_clean_latent(
                noisy,
                prediction,
                alpha,
                prediction_type=scheduler.config.prediction_type,
            ).permute(0, 2, 1, 3, 4)
            objective = closed_loop_objective(
                model_output=prediction,
                diffusion_target_value=target,
                predicted_clean_latent=clean,
                critic=critic,
                graph_targets=graph_targets,
                cycle_weight=args.cycle_weight,
            )
            condition_ranking = objective.total.new_zeros(())
            wrong_diffusion = objective.total.new_zeros(())
            counterfactual_cycle = objective.total.new_zeros(())
            prediction_separation = objective.total.new_zeros(())
            prediction_distance = objective.total.new_zeros(())
            condition_contrastive = objective.total.new_zeros(())
            condition_contrastive_accuracy = objective.total.new_zeros(())
            branch_contrastive = objective.total.new_zeros(())
            brain_branch_accuracy = objective.total.new_zeros(())
            graph_branch_accuracy = objective.total.new_zeros(())
            semantic_alignment = objective.total.new_zeros(())
            semantic_alignment_accuracy = objective.total.new_zeros(())
            semantic_counterfactual = objective.total.new_zeros(())
            semantic_counterfactual_accuracy = objective.total.new_zeros(())
            semantic_response_distance = objective.total.new_zeros(())
            if semantic_aligner is not None:
                semantic_negative_graphs = [negative_conditioned_graph]
                for candidate_index in range(1, args.contrastive_negative_count):
                    candidate_graph = {
                        field: batch[f"contrastive_negative_{field}"][
                            :, candidate_index
                        ].to(device, non_blocking=True)
                        for field in GRAPH_FIELDS
                    }
                    _, candidate_graph = _neutralize(
                        torch.zeros_like(brain), candidate_graph, args.mode
                    )
                    semantic_negative_graphs.append(candidate_graph)
                semantic_alignment, semantic_alignment_accuracy = (
                    _semantic_alignment_objective(
                        semantic_aligner,
                        clean,
                        conditioned_graph,
                        semantic_negative_graphs,
                    )
                )
            if (
                args.condition_ranking_weight > 0
                or args.counterfactual_cycle_weight > 0
                or args.prediction_separation_weight > 0
                or args.condition_contrastive_weight > 0
                or args.branch_contrastive_weight > 0
                or args.semantic_counterfactual_weight > 0
            ):
                negative_tokens = conditioner(
                    negative_brain,
                    negative_conditioned_graph,
                    dropout_probability=0.0,
                )
                negative_condition = condition_forward_inputs(
                    negative_tokens,
                    expected_width=int(transformer.config.text_embed_dim),
                    expected_length=int(transformer.config.max_text_seq_length),
                )["encoder_hidden_states"].to(torch.bfloat16)
                wrong_prediction = transformer(
                    hidden_states=conditioner.inject_latent(noisy, negative_tokens),
                    encoder_hidden_states=negative_condition,
                    timestep=timesteps,
                    image_rotary_emb=rotary,
                    return_dict=False,
                )[0]
                wrong_diffusion = torch.nn.functional.mse_loss(
                    wrong_prediction.float(), target.float()
                )
                condition_ranking = torch.nn.functional.relu(
                    objective.components["diffusion"]
                    - wrong_diffusion
                    + args.condition_ranking_margin
                )
                prediction_distance = torch.nn.functional.mse_loss(
                    prediction.float(), wrong_prediction.float()
                )
                prediction_separation = torch.nn.functional.relu(
                    args.prediction_separation_margin - prediction_distance
                )
                if args.semantic_counterfactual_weight > 0:
                    wrong_clean = predict_clean_latent(
                        noisy,
                        wrong_prediction,
                        alpha,
                        prediction_type=scheduler.config.prediction_type,
                    ).permute(0, 2, 1, 3, 4)
                    (
                        semantic_counterfactual,
                        semantic_counterfactual_accuracy,
                        semantic_response_distance,
                    ) = _semantic_counterfactual_objective(
                        semantic_aligner,
                        clean,
                        wrong_clean,
                        conditioned_graph,
                        negative_conditioned_graph,
                    )
                if (
                    args.condition_contrastive_weight > 0
                    or args.branch_contrastive_weight > 0
                ):
                    correct_per_example = torch.nn.functional.mse_loss(
                        prediction.float(), target.float(), reduction="none"
                    ).flatten(1).mean(1)
                    wrong_per_example = torch.nn.functional.mse_loss(
                        wrong_prediction.float(), target.float(), reduction="none"
                    ).flatten(1).mean(1)
                    candidate_losses = [correct_per_example, wrong_per_example]
                    for candidate_index in range(
                        1,
                        args.contrastive_negative_count
                        if args.condition_contrastive_weight > 0
                        else 1,
                    ):
                        candidate_brain = batch[
                            "contrastive_negative_brain_embedding"
                        ][:, candidate_index].to(device, non_blocking=True)
                        candidate_graph = {
                            field: batch[f"contrastive_negative_{field}"][
                                :, candidate_index
                            ].to(device, non_blocking=True)
                            for field in GRAPH_FIELDS
                        }
                        candidate_brain, candidate_graph = _neutralize(
                            candidate_brain, candidate_graph, args.mode
                        )
                        candidate_tokens = conditioner(
                            candidate_brain,
                            candidate_graph,
                            dropout_probability=0.0,
                        )
                        candidate_condition = condition_forward_inputs(
                            candidate_tokens,
                            expected_width=int(transformer.config.text_embed_dim),
                            expected_length=int(transformer.config.max_text_seq_length),
                        )["encoder_hidden_states"].to(torch.bfloat16)
                        candidate_prediction = transformer(
                            hidden_states=conditioner.inject_latent(
                                noisy, candidate_tokens
                            ),
                            encoder_hidden_states=candidate_condition,
                            timestep=timesteps,
                            image_rotary_emb=rotary,
                            return_dict=False,
                        )[0]
                        candidate_losses.append(
                            torch.nn.functional.mse_loss(
                                candidate_prediction.float(),
                                target.float(),
                                reduction="none",
                            ).flatten(1).mean(1)
                        )
                    if args.condition_contrastive_weight > 0:
                        retrieval_logits = -torch.stack(
                            candidate_losses, dim=1
                        ) / args.condition_contrastive_temperature
                        condition_contrastive = torch.nn.functional.cross_entropy(
                            retrieval_logits,
                            torch.zeros(
                                retrieval_logits.shape[0], device=device, dtype=torch.long
                            ),
                        )
                        condition_contrastive_accuracy = (
                            retrieval_logits.argmax(dim=1) == 0
                        ).float().mean()
                    if args.branch_contrastive_weight > 0:
                        branch_losses = []
                        branch_accuracies = []
                        for branch_brain, branch_graph in (
                            (negative_brain, conditioned_graph),
                            (brain, negative_conditioned_graph),
                        ):
                            branch_tokens = conditioner(
                                branch_brain, branch_graph, dropout_probability=0.0
                            )
                            branch_condition = condition_forward_inputs(
                                branch_tokens,
                                expected_width=int(transformer.config.text_embed_dim),
                                expected_length=int(
                                    transformer.config.max_text_seq_length
                                ),
                            )["encoder_hidden_states"].to(torch.bfloat16)
                            branch_prediction = transformer(
                                hidden_states=conditioner.inject_latent(
                                    noisy, branch_tokens
                                ),
                                encoder_hidden_states=branch_condition,
                                timestep=timesteps,
                                image_rotary_emb=rotary,
                                return_dict=False,
                            )[0]
                            branch_loss = torch.nn.functional.mse_loss(
                                branch_prediction.float(),
                                target.float(),
                                reduction="none",
                            ).flatten(1).mean(1)
                            branch_logits = -torch.stack(
                                (correct_per_example, branch_loss), dim=1
                            ) / args.condition_contrastive_temperature
                            branch_losses.append(
                                torch.nn.functional.cross_entropy(
                                    branch_logits,
                                    torch.zeros(
                                        branch_logits.shape[0],
                                        device=device,
                                        dtype=torch.long,
                                    ),
                                )
                            )
                            branch_accuracies.append(
                                (branch_logits.argmax(dim=1) == 0).float().mean()
                            )
                        branch_contrastive = torch.stack(branch_losses).mean()
                        brain_branch_accuracy, graph_branch_accuracy = (
                            branch_accuracies
                        )
                if args.counterfactual_cycle_weight > 0:
                    wrong_clean = predict_clean_latent(
                        noisy,
                        wrong_prediction,
                        alpha,
                        prediction_type=scheduler.config.prediction_type,
                    ).permute(0, 2, 1, 3, 4)
                    critic_parameter = next(critic.parameters())
                    wrong_outputs = critic(
                        wrong_clean.to(dtype=critic_parameter.dtype)
                    )
                    counterfactual_cycle = sum(
                        soft_graph_cycle_components(
                            wrong_outputs, negative_graph_targets
                        ).values()
                    )
        batch_size = int(hidden.shape[0])
        examples += batch_size
        for name in ("diffusion", "cycle"):
            totals[name] = totals.get(name, 0.0) + float(
                objective.components[name].item()
            ) * batch_size
        for name, value in (
            ("condition_ranking", condition_ranking),
            ("wrong_diffusion", wrong_diffusion),
            ("counterfactual_cycle", counterfactual_cycle),
            ("prediction_separation", prediction_separation),
            ("prediction_distance", prediction_distance),
            ("condition_contrastive", condition_contrastive),
            ("condition_contrastive_accuracy", condition_contrastive_accuracy),
            ("branch_contrastive", branch_contrastive),
            ("brain_branch_accuracy", brain_branch_accuracy),
            ("graph_branch_accuracy", graph_branch_accuracy),
            ("semantic_alignment", semantic_alignment),
            ("semantic_alignment_accuracy", semantic_alignment_accuracy),
            ("semantic_counterfactual", semantic_counterfactual),
            ("semantic_counterfactual_accuracy", semantic_counterfactual_accuracy),
            ("semantic_response_distance", semantic_response_distance),
        ):
            totals[name] = totals.get(name, 0.0) + float(value.item()) * batch_size
        totals["condition_gap"] = totals.get("condition_gap", 0.0) + float(
            (wrong_diffusion - objective.components["diffusion"]).item()
        ) * batch_size
    if examples == 0:
        raise ValueError("validation loader is empty")
    metrics = {name: value / examples for name, value in totals.items()}
    metrics["selection_score"] = validation_selection_score(
        metrics, cycle_weight=args.cycle_weight
    )
    metrics["selection_score"] += (
        args.condition_ranking_weight * metrics["condition_ranking"]
        + args.counterfactual_cycle_weight * metrics["counterfactual_cycle"]
        + args.prediction_separation_weight * metrics["prediction_separation"]
        + args.condition_contrastive_weight * metrics["condition_contrastive"]
        + args.branch_contrastive_weight * metrics["branch_contrastive"]
        + args.semantic_alignment_weight * metrics["semantic_alignment"]
        + args.semantic_counterfactual_weight * metrics["semantic_counterfactual"]
    )
    metrics["step"] = float(global_step)
    metrics["examples"] = float(examples)
    conditioner.train()
    transformer.train()
    return metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--latent-root", type=Path, required=True)
    parser.add_argument("--condition-root", type=Path, required=True)
    parser.add_argument("--critic-checkpoint", type=Path)
    parser.add_argument("--semantic-aligner-checkpoint", type=Path)
    parser.add_argument("--split-contract-sha256", default="")
    parser.add_argument("--vae-snapshot-sha256", default="")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("brain_only", "graph_only", "no_cycle", "full"), required=True
    )
    parser.add_argument("--cycle-weight", type=float, default=0.0)
    parser.add_argument("--allow-smoke-critic", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--condition-dropout", type=float, default=0.1)
    parser.add_argument("--condition-ranking-weight", type=float, default=0.0)
    parser.add_argument("--condition-ranking-margin", type=float, default=0.02)
    parser.add_argument("--counterfactual-cycle-weight", type=float, default=0.0)
    parser.add_argument("--prediction-separation-weight", type=float, default=0.0)
    parser.add_argument("--prediction-separation-margin", type=float, default=0.001)
    parser.add_argument("--condition-contrastive-weight", type=float, default=0.0)
    parser.add_argument("--semantic-alignment-weight", type=float, default=0.0)
    parser.add_argument("--semantic-counterfactual-weight", type=float, default=0.0)
    parser.add_argument("--branch-contrastive-weight", type=float, default=0.0)
    parser.add_argument("--condition-contrastive-temperature", type=float, default=0.001)
    parser.add_argument("--contrastive-negative-count", type=int, default=1)
    parser.add_argument("--minimum-timestep-fraction", type=float, default=0.0)
    parser.add_argument("--validation-timestep-fraction", type=float, default=0.5)
    parser.add_argument("--latent-injection-scale", type=float, default=0.0)
    parser.add_argument(
        "--latent-pooling", choices=("mean", "typewise"), default="mean"
    )
    parser.add_argument(
        "--graph-token-pooling", choices=("dense", "temporal"), default="dense"
    )
    parser.add_argument("--latent-scale-ratio", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--validation-every", type=int, default=0)
    parser.add_argument("--validation-clips", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fixed-smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "full" and args.cycle_weight <= 0:
        parser.error("full mode requires a positive --cycle-weight")
    if args.mode != "full" and args.cycle_weight != 0:
        parser.error("only full mode may use a positive --cycle-weight")
    if args.cycle_weight > 0 and args.critic_checkpoint is None:
        parser.error("positive cycle weight requires --critic-checkpoint")
    if min(
        args.condition_ranking_weight,
        args.condition_ranking_margin,
        args.counterfactual_cycle_weight,
        args.prediction_separation_weight,
        args.prediction_separation_margin,
        args.condition_contrastive_weight,
        args.branch_contrastive_weight,
        args.semantic_alignment_weight,
        args.semantic_counterfactual_weight,
    ) < 0:
        parser.error("condition-dependence weights and margin must be non-negative")
    if args.condition_contrastive_temperature <= 0:
        parser.error("condition contrastive temperature must be positive")
    if (
        args.semantic_alignment_weight > 0 or args.semantic_counterfactual_weight > 0
    ) and args.semantic_aligner_checkpoint is None:
        parser.error("semantic objectives require --semantic-aligner-checkpoint")
    if (
        args.semantic_alignment_weight > 0 or args.semantic_counterfactual_weight > 0
    ) and args.mode == "brain_only":
        parser.error("semantic graph alignment is undefined in brain-only mode")
    if args.contrastive_negative_count <= 0:
        parser.error("contrastive negative count must be positive")
    if not 0.0 <= args.minimum_timestep_fraction < 1.0:
        parser.error("minimum timestep fraction must lie in [0, 1)")
    if not 0.0 < args.validation_timestep_fraction < 1.0:
        parser.error("validation timestep fraction must lie strictly between zero and one")
    if args.latent_injection_scale < 0:
        parser.error("latent injection scale must be non-negative")
    if args.counterfactual_cycle_weight > 0 and args.mode != "full":
        parser.error("counterfactual cycle loss requires full mode")
    if args.counterfactual_cycle_weight > 0 and args.critic_checkpoint is None:
        parser.error("counterfactual cycle weight requires --critic-checkpoint")
    if args.resume is not None and args.initialize_from is not None:
        parser.error("--resume and --initialize-from are mutually exclusive")
    if args.validation_every < 0:
        parser.error("--validation-every must be non-negative")
    if args.validation_every > 0 and args.validation_clips <= 0:
        parser.error("validation requires a positive --validation-clips")
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    if args.prefetch_factor <= 0:
        parser.error("--prefetch-factor must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = ClosedLoopDataset(
        latent_root=args.latent_root,
        condition_root=args.condition_root,
        split="train",
        condition_kind="full",
        max_clips=args.max_clips,
        contrastive_negative_count=args.contrastive_negative_count,
    )
    if args.fixed_smoke:
        dataset.arrays = {key: value[:1] for key, value in dataset.arrays.items()}
    identity = _identity(args)
    if args.dry_run:
        print(json.dumps({"status": "dry-run", "examples": len(dataset), **identity}))
        return 0
    device = torch.device(args.device)
    from diffusers import CogVideoXDDIMScheduler

    transformer = load_frozen_cogvideox(args.model, torch_dtype=torch.bfloat16)
    attach_matched_cross_attention_lora(
        transformer, rank=args.lora_rank, alpha=args.lora_alpha
    )
    transformer.enable_gradient_checkpointing()
    transformer.to(device).train()
    conditioner = NeuroSECIConditioner(
        brain_dim=384,
        conditioning_dim=int(transformer.config.text_embed_dim),
        internal_dim=256,
        brain_token_count=8,
        heads=8,
        layers=2,
        dropout=0.0,
        latent_channels=(
            int(transformer.config.in_channels)
            if args.latent_injection_scale > 0
            else None
        ),
        latent_injection_scale=args.latent_injection_scale,
        latent_pooling=args.latent_pooling,
        graph_token_pooling=args.graph_token_pooling,
    ).to(device).train()
    critic = _load_critic(args, device)
    semantic_aligner = _load_semantic_aligner(args, device)
    scheduler = CogVideoXDDIMScheduler.from_pretrained(
        args.model, subfolder="scheduler", local_files_only=True
    )
    valid_timesteps = valid_training_timesteps(scheduler.alphas_cumprod).to(device)
    minimum_timestep = round(
        (scheduler.config.num_train_timesteps - 1) * args.minimum_timestep_fraction
    )
    sampled_timesteps = valid_timesteps[valid_timesteps >= minimum_timestep]
    if sampled_timesteps.numel() == 0:
        raise ValueError("minimum timestep fraction excludes every valid timestep")
    parameters = list(conditioner.parameters()) + [
        value for value in transformer.parameters() if value.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        parameters, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loader_generator = torch.Generator().manual_seed(args.seed)
    loader_options: dict[str, Any] = {
        "num_workers": args.workers,
        "pin_memory": True,
    }
    if args.workers > 0:
        loader_options.update(
            persistent_workers=True,
            prefetch_factor=args.prefetch_factor,
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=loader_generator,
        **loader_options,
    )
    validation_loader: DataLoader | None = None
    if args.validation_every > 0:
        validation_dataset = ClosedLoopDataset(
            latent_root=args.latent_root,
            condition_root=args.condition_root,
            split="validation",
            condition_kind="full",
            max_clips=args.validation_clips,
            contrastive_negative_count=args.contrastive_negative_count,
        )
        selected = deterministic_one_subject_indices(
            validation_dataset.arrays["clip_id"],
            validation_dataset.arrays["subject_id"],
        )
        validation_dataset.arrays = {
            key: value[list(selected)] for key, value in validation_dataset.arrays.items()
        }
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            **loader_options,
        )
    global_step, curve, validation_curve = 0, [], []
    if args.initialize_from is not None:
        _load_initialization(
            args.initialize_from,
            conditioner=conditioner,
            transformer=transformer,
        )
    if args.resume is not None:
        global_step, curve, validation_curve = _load_resume(
            args.resume,
            conditioner=conditioner,
            transformer=transformer,
            optimizer=optimizer,
            identity=identity,
        )
    best_validation_score = (
        min(row["selection_score"] for row in validation_curve)
        if validation_curve
        else None
    )
    best_validation_step = (
        int(min(validation_curve, key=lambda row: row["selection_score"])["step"])
        if validation_curve
        else None
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run-config.json").write_text(
        json.dumps({**vars(args), **identity}, default=str, indent=2, sort_keys=True) + "\n"
    )
    (args.output_dir / "trainable-manifest.json").write_text(
        json.dumps(
            {
                "transformer": trainable_parameter_manifest(transformer),
                "conditioner_parameters": sum(value.numel() for value in conditioner.parameters()),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    optimizer.zero_grad(set_to_none=True)
    started = time.monotonic()
    epoch = 0
    fixed_noise: torch.Tensor | None = None
    while global_step < args.max_steps:
        epoch += 1
        for batch_index, batch in enumerate(loader):
            latent = batch["latent"].to(device, non_blocking=True).float()
            latent = latent * args.latent_scale_ratio
            hidden = latent.permute(0, 2, 1, 3, 4).to(torch.bfloat16)
            brain = batch["brain_embedding"].to(device, non_blocking=True)
            graph = {
                field: batch[field].to(device, non_blocking=True) for field in GRAPH_FIELDS
            }
            negative_brain = batch["negative_brain_embedding"].to(
                device, non_blocking=True
            )
            negative_graph = {
                field: batch[f"negative_{field}"].to(device, non_blocking=True)
                for field in GRAPH_FIELDS
            }
            graph_targets = {key: value for key, value in graph.items() if key != "modality_reliability"}
            negative_graph_targets = {
                key: value
                for key, value in negative_graph.items()
                if key != "modality_reliability"
            }
            brain, conditioned_graph = _neutralize(brain, graph, args.mode)
            negative_brain, negative_conditioned_graph = _neutralize(
                negative_brain, negative_graph, args.mode
            )
            tokens = conditioner(
                brain,
                conditioned_graph,
                dropout_probability=args.condition_dropout,
                dropout_seed=args.seed + global_step,
            )
            condition = condition_forward_inputs(
                tokens,
                expected_width=int(transformer.config.text_embed_dim),
                expected_length=int(transformer.config.max_text_seq_length),
            )["encoder_hidden_states"].to(torch.bfloat16)
            if args.fixed_smoke:
                if fixed_noise is None:
                    noise_generator = torch.Generator(device=device).manual_seed(args.seed + 997)
                    fixed_noise = torch.randn(
                        hidden.shape,
                        generator=noise_generator,
                        device=device,
                        dtype=hidden.dtype,
                    )
                noise = fixed_noise
                timesteps = torch.full(
                    (hidden.shape[0],),
                    scheduler.config.num_train_timesteps // 2,
                    device=device,
                    dtype=torch.long,
                )
            else:
                noise = torch.randn_like(hidden)
                timestep_indices = torch.randint(
                    0, len(sampled_timesteps), (hidden.shape[0],), device=device
                )
                timesteps = sampled_timesteps[timestep_indices].long()
            noisy = scheduler.add_noise(hidden, noise, timesteps)
            alpha = scheduler.alphas_cumprod.to(device=device)[timesteps]
            target = diffusion_target(
                hidden, noise, alpha, prediction_type=scheduler.config.prediction_type
            )
            rotary = prepare_cogvideox_rotary_embeddings(
                transformer,
                latent_frames=hidden.shape[1],
                latent_height=hidden.shape[3],
                latent_width=hidden.shape[4],
                device=device,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = transformer(
                    hidden_states=conditioner.inject_latent(noisy, tokens),
                    encoder_hidden_states=condition,
                    timestep=timesteps,
                    image_rotary_emb=rotary,
                    return_dict=False,
                )[0]
                clean = predict_clean_latent(
                    noisy,
                    prediction,
                    alpha,
                    prediction_type=scheduler.config.prediction_type,
                ).permute(0, 2, 1, 3, 4)
                pairs = cross_subject_pairs(batch["clip_id"], batch["subject_id"])
                objective = closed_loop_objective(
                    model_output=prediction,
                    diffusion_target_value=target,
                    predicted_clean_latent=clean,
                    critic=critic,
                    graph_targets=graph_targets,
                    cycle_weight=args.cycle_weight,
                    cross_subject_values=tokens.embeddings,
                    cross_subject_index_pairs=pairs,
                    cross_subject_weight=0.05,
                    regularized_parameters=[
                        value for value in transformer.parameters() if value.requires_grad
                    ],
                    regularization_weight=1e-6,
                )
                condition_ranking = objective.total.new_zeros(())
                wrong_diffusion = objective.total.new_zeros(())
                counterfactual_cycle = objective.total.new_zeros(())
                prediction_separation = objective.total.new_zeros(())
                prediction_distance = objective.total.new_zeros(())
                condition_contrastive = objective.total.new_zeros(())
                condition_contrastive_accuracy = objective.total.new_zeros(())
                branch_contrastive = objective.total.new_zeros(())
                brain_branch_accuracy = objective.total.new_zeros(())
                graph_branch_accuracy = objective.total.new_zeros(())
                semantic_alignment = objective.total.new_zeros(())
                semantic_alignment_accuracy = objective.total.new_zeros(())
                semantic_counterfactual = objective.total.new_zeros(())
                semantic_counterfactual_accuracy = objective.total.new_zeros(())
                semantic_response_distance = objective.total.new_zeros(())
                if semantic_aligner is not None:
                    semantic_negative_graphs = [negative_conditioned_graph]
                    for candidate_index in range(1, args.contrastive_negative_count):
                        candidate_graph = {
                            field: batch[f"contrastive_negative_{field}"][
                                :, candidate_index
                            ].to(device, non_blocking=True)
                            for field in GRAPH_FIELDS
                        }
                        _, candidate_graph = _neutralize(
                            torch.zeros_like(brain), candidate_graph, args.mode
                        )
                        semantic_negative_graphs.append(candidate_graph)
                    semantic_alignment, semantic_alignment_accuracy = (
                        _semantic_alignment_objective(
                            semantic_aligner,
                            clean,
                            conditioned_graph,
                            semantic_negative_graphs,
                        )
                    )
                if (
                    args.condition_ranking_weight > 0
                    or args.counterfactual_cycle_weight > 0
                    or args.prediction_separation_weight > 0
                    or args.condition_contrastive_weight > 0
                    or args.branch_contrastive_weight > 0
                    or args.semantic_counterfactual_weight > 0
                ):
                    negative_tokens = conditioner(
                        negative_brain,
                        negative_conditioned_graph,
                        dropout_probability=0.0,
                    )
                    negative_condition = condition_forward_inputs(
                        negative_tokens,
                        expected_width=int(transformer.config.text_embed_dim),
                        expected_length=int(transformer.config.max_text_seq_length),
                    )["encoder_hidden_states"].to(torch.bfloat16)
                    wrong_prediction = transformer(
                        hidden_states=conditioner.inject_latent(
                            noisy, negative_tokens
                        ),
                        encoder_hidden_states=negative_condition,
                        timestep=timesteps,
                        image_rotary_emb=rotary,
                        return_dict=False,
                    )[0]
                    wrong_diffusion = torch.nn.functional.mse_loss(
                        wrong_prediction.float(), target.float()
                    )
                    condition_ranking = torch.nn.functional.relu(
                        objective.components["diffusion"]
                        - wrong_diffusion
                        + args.condition_ranking_margin
                    )
                    prediction_distance = torch.nn.functional.mse_loss(
                        prediction.float(), wrong_prediction.float()
                    )
                    prediction_separation = torch.nn.functional.relu(
                        args.prediction_separation_margin - prediction_distance
                    )
                    if args.semantic_counterfactual_weight > 0:
                        wrong_clean = predict_clean_latent(
                            noisy,
                            wrong_prediction,
                            alpha,
                            prediction_type=scheduler.config.prediction_type,
                        ).permute(0, 2, 1, 3, 4)
                        (
                            semantic_counterfactual,
                            semantic_counterfactual_accuracy,
                            semantic_response_distance,
                        ) = _semantic_counterfactual_objective(
                            semantic_aligner,
                            clean,
                            wrong_clean,
                            conditioned_graph,
                            negative_conditioned_graph,
                        )
                    if (
                        args.condition_contrastive_weight > 0
                        or args.branch_contrastive_weight > 0
                    ):
                        correct_per_example = torch.nn.functional.mse_loss(
                            prediction.float(), target.float(), reduction="none"
                        ).flatten(1).mean(1)
                        wrong_per_example = torch.nn.functional.mse_loss(
                            wrong_prediction.float(), target.float(), reduction="none"
                        ).flatten(1).mean(1)
                        candidate_losses = [correct_per_example, wrong_per_example]
                        for candidate_index in range(
                            1,
                            args.contrastive_negative_count
                            if args.condition_contrastive_weight > 0
                            else 1,
                        ):
                            candidate_brain = batch[
                                "contrastive_negative_brain_embedding"
                            ][:, candidate_index].to(device, non_blocking=True)
                            candidate_graph = {
                                field: batch[f"contrastive_negative_{field}"][
                                    :, candidate_index
                                ].to(device, non_blocking=True)
                                for field in GRAPH_FIELDS
                            }
                            candidate_brain, candidate_graph = _neutralize(
                                candidate_brain, candidate_graph, args.mode
                            )
                            candidate_tokens = conditioner(
                                candidate_brain,
                                candidate_graph,
                                dropout_probability=0.0,
                            )
                            candidate_condition = condition_forward_inputs(
                                candidate_tokens,
                                expected_width=int(transformer.config.text_embed_dim),
                                expected_length=int(
                                    transformer.config.max_text_seq_length
                                ),
                            )["encoder_hidden_states"].to(torch.bfloat16)
                            candidate_prediction = transformer(
                                hidden_states=conditioner.inject_latent(
                                    noisy, candidate_tokens
                                ),
                                encoder_hidden_states=candidate_condition,
                                timestep=timesteps,
                                image_rotary_emb=rotary,
                                return_dict=False,
                            )[0]
                            candidate_losses.append(
                                torch.nn.functional.mse_loss(
                                    candidate_prediction.float(),
                                    target.float(),
                                    reduction="none",
                                ).flatten(1).mean(1)
                            )
                        if args.condition_contrastive_weight > 0:
                            retrieval_logits = -torch.stack(
                                candidate_losses, dim=1
                            ) / args.condition_contrastive_temperature
                            condition_contrastive = torch.nn.functional.cross_entropy(
                                retrieval_logits,
                                torch.zeros(
                                    retrieval_logits.shape[0],
                                    device=device,
                                    dtype=torch.long,
                                ),
                            )
                            condition_contrastive_accuracy = (
                                retrieval_logits.argmax(dim=1) == 0
                            ).float().mean()
                        if args.branch_contrastive_weight > 0:
                            branch_losses = []
                            branch_accuracies = []
                            for branch_brain, branch_graph in (
                                (negative_brain, conditioned_graph),
                                (brain, negative_conditioned_graph),
                            ):
                                branch_tokens = conditioner(
                                    branch_brain,
                                    branch_graph,
                                    dropout_probability=0.0,
                                )
                                branch_condition = condition_forward_inputs(
                                    branch_tokens,
                                    expected_width=int(
                                        transformer.config.text_embed_dim
                                    ),
                                    expected_length=int(
                                        transformer.config.max_text_seq_length
                                    ),
                                )["encoder_hidden_states"].to(torch.bfloat16)
                                branch_prediction = transformer(
                                    hidden_states=conditioner.inject_latent(
                                        noisy, branch_tokens
                                    ),
                                    encoder_hidden_states=branch_condition,
                                    timestep=timesteps,
                                    image_rotary_emb=rotary,
                                    return_dict=False,
                                )[0]
                                branch_loss = torch.nn.functional.mse_loss(
                                    branch_prediction.float(),
                                    target.float(),
                                    reduction="none",
                                ).flatten(1).mean(1)
                                branch_logits = -torch.stack(
                                    (correct_per_example, branch_loss), dim=1
                                ) / args.condition_contrastive_temperature
                                branch_losses.append(
                                    torch.nn.functional.cross_entropy(
                                        branch_logits,
                                        torch.zeros(
                                            branch_logits.shape[0],
                                            device=device,
                                            dtype=torch.long,
                                        ),
                                    )
                                )
                                branch_accuracies.append(
                                    (branch_logits.argmax(dim=1) == 0)
                                    .float()
                                    .mean()
                                )
                            branch_contrastive = torch.stack(branch_losses).mean()
                            brain_branch_accuracy, graph_branch_accuracy = (
                                branch_accuracies
                            )
                    if args.counterfactual_cycle_weight > 0:
                        wrong_clean = predict_clean_latent(
                            noisy,
                            wrong_prediction,
                            alpha,
                            prediction_type=scheduler.config.prediction_type,
                        ).permute(0, 2, 1, 3, 4)
                        critic_parameter = next(critic.parameters())
                        wrong_outputs = critic(
                            wrong_clean.to(dtype=critic_parameter.dtype)
                        )
                        counterfactual_cycle = sum(
                            soft_graph_cycle_components(
                                wrong_outputs, negative_graph_targets
                            ).values()
                        )
                total = (
                    objective.total
                    + args.condition_ranking_weight * condition_ranking
                    + args.counterfactual_cycle_weight * counterfactual_cycle
                    + args.prediction_separation_weight * prediction_separation
                    + args.condition_contrastive_weight * condition_contrastive
                    + args.branch_contrastive_weight * branch_contrastive
                    + args.semantic_alignment_weight * semantic_alignment
                    + args.semantic_counterfactual_weight * semantic_counterfactual
                )
                loss = total / args.gradient_accumulation
            loss.backward()
            if (batch_index + 1) % args.gradient_accumulation:
                continue
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            row = {"step": float(global_step), "total": float(total.item())}
            row.update({key: float(value.item()) for key, value in objective.components.items()})
            row.update(
                {
                    "condition_ranking": float(condition_ranking.item()),
                    "wrong_diffusion": float(wrong_diffusion.item()),
                    "condition_gap": float(
                        (wrong_diffusion - objective.components["diffusion"]).item()
                    ),
                    "counterfactual_cycle": float(counterfactual_cycle.item()),
                    "prediction_separation": float(prediction_separation.item()),
                    "prediction_distance": float(prediction_distance.item()),
                    "condition_contrastive": float(condition_contrastive.item()),
                    "condition_contrastive_accuracy": float(
                        condition_contrastive_accuracy.item()
                    ),
                    "branch_contrastive": float(branch_contrastive.item()),
                    "brain_branch_accuracy": float(brain_branch_accuracy.item()),
                    "graph_branch_accuracy": float(graph_branch_accuracy.item()),
                    "semantic_alignment": float(semantic_alignment.item()),
                    "semantic_alignment_accuracy": float(
                        semantic_alignment_accuracy.item()
                    ),
                    "semantic_counterfactual": float(
                        semantic_counterfactual.item()
                    ),
                    "semantic_counterfactual_accuracy": float(
                        semantic_counterfactual_accuracy.item()
                    ),
                    "semantic_response_distance": float(
                        semantic_response_distance.item()
                    ),
                }
            )
            curve.append(row)
            if global_step % args.log_every == 0 or global_step == 1:
                print(json.dumps(row, sort_keys=True), flush=True)
            should_validate = validation_loader is not None and (
                global_step % args.validation_every == 0 or global_step == args.max_steps
            )
            if should_validate:
                validation = _validation_pass(
                    loader=validation_loader,
                    conditioner=conditioner,
                    transformer=transformer,
                    critic=critic,
                    semantic_aligner=semantic_aligner,
                    scheduler=scheduler,
                    args=args,
                    device=device,
                    global_step=global_step,
                )
                validation_curve.append(validation)
                (args.output_dir / "validation.json").write_text(
                    json.dumps(validation_curve, indent=2, sort_keys=True) + "\n"
                )
                print(json.dumps({"validation": validation}, sort_keys=True), flush=True)
                if validation_is_improvement(
                    validation["selection_score"], best_validation_score
                ):
                    best_validation_score = validation["selection_score"]
                    best_validation_step = global_step
                    _save_checkpoint(
                        args.output_dir / "best.pt",
                        conditioner=conditioner,
                        transformer=transformer,
                        optimizer=optimizer,
                        identity=identity,
                        global_step=global_step,
                        curve=curve,
                        validation_curve=validation_curve,
                    )
            if global_step % args.save_every == 0 or global_step == args.max_steps:
                _save_checkpoint(
                    args.output_dir / "latest.pt",
                    conditioner=conditioner,
                    transformer=transformer,
                    optimizer=optimizer,
                    identity=identity,
                    global_step=global_step,
                    curve=curve,
                    validation_curve=validation_curve,
                )
            if global_step >= args.max_steps:
                break
    summary = {
        "status": "complete",
        "global_step": global_step,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device),
        "final": curve[-1],
        "best_total": min(row["total"] for row in curve),
        "best_validation_score": best_validation_score,
        "best_validation_step": best_validation_step,
        "validation_selection": "diffusion + cycle_weight * cycle",
        "validation_curve": validation_curve,
        "curve": curve,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
