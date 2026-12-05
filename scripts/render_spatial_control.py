"""Render the matched and exchanged donor-grid conditions from the fixed 24-target panel."""
import argparse
import json
import os
from pathlib import Path

import torch
from diffusers import CogVideoXVideoToVideoPipeline
from safetensors.torch import load_file

from generate_neuroseci_videos_consistent import _export_video, _load_models, _sha256
from seci_data.cogvideox_conditioning import condition_forward_inputs
from seci_data.generation_evaluation import matched_generation_seed
from seci_data.generation_inference import load_selected_conditions, torch_condition_row

PANEL = Path(__file__).resolve().parents[1] / "benchmarks/spatial-reconstruction"


def donor_latent(cache, clip_id, device):
    record = json.loads((cache / "records" / f"{clip_id}.json").read_text())
    latent = load_file(str(cache / record["shard_path"]))[record["tensor_key"]]
    latent = latent.unsqueeze(0).permute(0, 2, 1, 3, 4).to(device=device, dtype=torch.bfloat16)
    return latent[:, [0, 0, 0, 0, 6, 6, 6, 6, 6, 6, 12, 12, 12]]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Trained 2B adapter run with config and best.pt")
    parser.add_argument("--condition-root", type=Path, required=True, help="A valid exported validation condition")
    parser.add_argument("--latent-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model", type=Path, help="Local CogVideoX-2B folder if the run has moved")
    args = parser.parse_args()
    cfg = json.loads((args.run_dir / "run-config.json").read_text())
    if args.model:
        cfg["model"] = str(args.model)
    pipe, conditioner, checkpoint = _load_models(args, cfg)
    video_pipe = CogVideoXVideoToVideoPipeline(**pipe.components)
    plan = json.loads((PANEL / "donors.json").read_text())
    exchange = json.loads((PANEL / "mismatch.json").read_text())
    example = load_selected_conditions(args.condition_root, split="validation", seed=20261123, max_clips=8)
    row = torch_condition_row(example, 0)
    null = conditioner(row["brain_embedding"].to(args.device),
                       {k: value.to(args.device) for k, value in row["graph"].items()},
                       dropout_probability=1.0)
    prompt = condition_forward_inputs(null, expected_width=4096, expected_length=226)["encoder_hidden_states"]
    prompt = prompt.to(torch.bfloat16)
    checkpoint_sha = _sha256(checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    for clip in sorted(plan):
        seed = matched_generation_seed(clip, plan[clip]["subject"], sample_index=0, base_seed=20261123)
        for mode in ("base", "base_wrong", "fix", "fix_wrong"):
            donor = plan[exchange[clip] if mode.endswith("_wrong") else clip][mode.split("_")[0]]
            dest = args.output / mode / f"{clip}.mp4"
            dest.parent.mkdir(exist_ok=True)
            generator = torch.Generator(device=args.device).manual_seed(seed)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                clean = donor_latent(args.latent_cache, donor, args.device)
                video_pipe.scheduler.set_timesteps(50, device=args.device)
                steps, _ = video_pipe.get_timesteps(50, video_pipe.scheduler.timesteps, 0.35, args.device)
                noise = torch.randn(clean.shape, device=args.device, dtype=clean.dtype, generator=generator)
                initial = video_pipe.scheduler.add_noise(clean, noise, steps[:1])
                result = video_pipe(latents=initial, prompt_embeds=prompt, negative_prompt_embeds=prompt,
                                    height=480, width=720, num_inference_steps=50, strength=0.35,
                                    guidance_scale=3.0, generator=generator)
            tmp = dest.with_suffix(".tmp.mp4")
            _export_video(result.frames[0], str(tmp), fps=12)
            os.replace(tmp, dest)
            dest.with_suffix(".json").write_text(json.dumps(dict(clip_id=clip, subject=plan[clip]["subject"],
                mode=mode, donor=donor, seed=seed, checkpoint_sha256=checkpoint_sha,
                video_sha256=_sha256(dest)), indent=2) + "\n")


if __name__ == "__main__":
    main()
