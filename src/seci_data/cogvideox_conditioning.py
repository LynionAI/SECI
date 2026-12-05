"""Frozen CogVideoX loading and matched joint-attention LoRA injection.

CogVideoX concatenates video and conditioning tokens inside ``attn1``.  The
SECI adapters therefore train only the query, key, value, and output
projections of that joint-attention path.  Feed-forward and output projection
weights remain frozen so every ablation has the same generator capacity.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any


SUPPORTED_DIFFUSERS_VERSION = "0.35.2"
DEFAULT_JOINT_ATTENTION_LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out.0")


def assert_diffusers_compatibility(version: str) -> None:
    """Fail closed unless the runtime matches the audited Diffusers release."""

    if version != SUPPORTED_DIFFUSERS_VERSION:
        raise RuntimeError(
            "unsupported Diffusers version: "
            f"expected {SUPPORTED_DIFFUSERS_VERSION}, found {version}"
        )


def freeze_base_weights(model: Any) -> Any:
    """Freeze every existing parameter and return ``model`` for composition."""

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _joint_attention_module_names(model: Any) -> list[str]:
    suffixes = tuple(f".{target}" for target in DEFAULT_JOINT_ATTENTION_LORA_TARGETS)
    names = [
        name
        for name, module in model.named_modules()
        if ".attn1." in name
        and name.startswith("transformer_blocks.")
        and name.endswith(suffixes)
        and module.__class__.__name__ == "Linear"
    ]
    expected_blocks = len(getattr(model, "transformer_blocks", ()))
    expected_count = expected_blocks * len(DEFAULT_JOINT_ATTENTION_LORA_TARGETS)
    if not expected_blocks or len(names) != expected_count:
        raise ValueError(
            "CogVideoX joint-attention target mismatch: "
            f"expected {expected_count}, found {len(names)} ({names})"
        )
    return sorted(names)


def attach_matched_cross_attention_lora(
    model: Any,
    *,
    rank: int,
    alpha: int,
    dropout: float = 0.0,
    adapter_name: str = "seci_joint_attention",
) -> Any:
    """Attach LoRA only to CogVideoX joint-attention projections.

    The historic public API uses ``cross_attention`` in its name.  CogVideoX
    implements the same conditioning route as joint attention in ``attn1``;
    this function deliberately targets that audited path and nothing else.
    """

    if rank <= 0 or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("LoRA dropout must lie in [0, 1)")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("base weights must be frozen before LoRA injection")

    target_modules = _joint_attention_module_names(model)
    try:
        from peft import LoraConfig, inject_adapter_in_model
    except ImportError as error:  # pragma: no cover - exercised in deployment audit
        raise RuntimeError("PEFT is required for CogVideoX LoRA injection") from error

    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=target_modules,
    )
    inject_adapter_in_model(config, model, adapter_name=adapter_name)

    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError(f"unexpected trainable parameters after LoRA injection: {trainable}")
    return model


def trainable_parameter_manifest(model: Any) -> dict[str, Any]:
    """Return an auditable manifest of all and only trainable tensors."""

    entries = [
        {
            "name": name,
            "shape": list(parameter.shape),
            "parameters": int(parameter.numel()),
        }
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    entries.sort(key=lambda item: item["name"])
    return {
        "trainable_parameters": sum(item["parameters"] for item in entries),
        "trainable_tensors": len(entries),
        "entries": entries,
    }


def assert_matched_trainable_budgets(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> None:
    """Require identical trainable tensor names, shapes, and parameter count."""

    keys = ("trainable_parameters", "trainable_tensors", "entries")
    if any(left.get(key) != right.get(key) for key in keys):
        raise ValueError("trainable parameter budgets differ between ablations")


def condition_forward_inputs(
    tokens: Any, *, expected_width: int, expected_length: int | None = None
) -> dict[str, Any]:
    """Convert SECI tokens to the caption-free CogVideoX forward interface."""

    embeddings = tokens.embeddings
    attention_mask = tokens.attention_mask
    if embeddings.ndim != 3:
        raise ValueError(f"condition embeddings must be rank 3, found {embeddings.shape}")
    if embeddings.shape[-1] != expected_width:
        raise ValueError(
            f"conditioning width mismatch: expected {expected_width}, "
            f"found {embeddings.shape[-1]}"
        )
    if tuple(attention_mask.shape) != tuple(embeddings.shape[:2]):
        raise ValueError("condition attention mask shape mismatch")
    if not bool(attention_mask.all().item()):
        raise ValueError("masked condition tokens are unsupported by CogVideoX joint attention")
    if expected_length is not None:
        if embeddings.shape[1] > expected_length:
            raise ValueError(
                f"condition sequence length {embeddings.shape[1]} exceeds {expected_length}"
            )
        if embeddings.shape[1] < expected_length:
            padding = embeddings.new_zeros(
                embeddings.shape[0], expected_length - embeddings.shape[1], embeddings.shape[2]
            )
            embeddings = __import__("torch").cat([embeddings, padding], dim=1)
    return {"encoder_hidden_states": embeddings}


def prepare_cogvideox_rotary_embeddings(
    transformer: Any,
    *,
    latent_frames: int,
    latent_height: int,
    latent_width: int,
    device: Any,
) -> tuple[Any, Any] | None:
    """Build the audited CogVideoX 5B rotary grid directly in latent space."""

    if not bool(getattr(transformer.config, "use_rotary_positional_embeddings", False)):
        return None
    if min(latent_frames, latent_height, latent_width) <= 0:
        raise ValueError("latent rotary dimensions must be positive")
    from diffusers.models.embeddings import get_3d_rotary_pos_embed
    from diffusers.pipelines.cogvideo.pipeline_cogvideox import (
        get_resize_crop_region_for_grid,
    )

    patch = int(transformer.config.patch_size)
    patch_t = getattr(transformer.config, "patch_size_t", None)
    grid_height = latent_height // patch
    grid_width = latent_width // patch
    base_width = int(transformer.config.sample_width) // patch
    base_height = int(transformer.config.sample_height) // patch
    if patch_t is None:
        crops = get_resize_crop_region_for_grid(
            (grid_height, grid_width), base_width, base_height
        )
        return get_3d_rotary_pos_embed(
            embed_dim=int(transformer.config.attention_head_dim),
            crops_coords=crops,
            grid_size=(grid_height, grid_width),
            temporal_size=latent_frames,
            device=device,
        )
    base_frames = (latent_frames + int(patch_t) - 1) // int(patch_t)
    return get_3d_rotary_pos_embed(
        embed_dim=int(transformer.config.attention_head_dim),
        crops_coords=None,
        grid_size=(grid_height, grid_width),
        temporal_size=base_frames,
        grid_type="slice",
        max_size=(base_height, base_width),
        device=device,
    )


def load_frozen_cogvideox(
    model_path: str | Path,
    *,
    torch_dtype: Any = None,
    revision: str | None = None,
) -> Any:
    """Load a local CogVideoX transformer without network or text components."""

    path = Path(model_path)
    if not path.is_dir():
        raise FileNotFoundError(f"CogVideoX model directory does not exist: {path}")
    try:
        import diffusers
        from diffusers import CogVideoXTransformer3DModel
    except ImportError as error:  # pragma: no cover - deployment-only dependency
        raise RuntimeError("Diffusers is required to load CogVideoX") from error
    assert_diffusers_compatibility(diffusers.__version__)
    kwargs: dict[str, Any] = {"local_files_only": True}
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype
    if revision is not None:
        kwargs["revision"] = revision
    transformer = CogVideoXTransformer3DModel.from_pretrained(
        path, subfolder="transformer", **kwargs
    )
    if not isinstance(transformer, CogVideoXTransformer3DModel):
        raise TypeError("loaded model is not a CogVideoXTransformer3DModel")
    return freeze_base_weights(transformer)
