#!/usr/bin/env python3
"""Evaluate empirical-prior constant baselines on the graph target protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from seci_data.graph_gpu_model import MAX_ACTORS, evaluate, tune_thresholds


def metadata_only(path: Path):
    with np.load(path, allow_pickle=False) as value:
        return json.loads(str(value["metadata_json"]))


def fusion_metadata(eeg, fmri):
    eeg_lookup = {(str(row["subject"]), str(row["video_id"]).zfill(6)): row for row in eeg}
    fmri_keys = {(str(row["subject"]), str(row["video_id"]).zfill(6)) for row in fmri}
    return [eeg_lookup[key] for key in sorted(set(eeg_lookup) & fmri_keys)]


def _logit(probability):
    probability = np.clip(probability, 1e-4, 1 - 1e-4)
    return np.log(probability / (1 - probability)).astype(np.float32)


def constant_outputs(train, rows: int):
    node_prob = np.bincount(train["node_count"], minlength=MAX_ACTORS + 1).astype(np.float64)
    node_prob /= node_prob.sum()
    semantic = train["semantic"].mean(axis=0)
    semantic /= max(np.linalg.norm(semantic), 1e-8)
    affect_denominator = train["affect_mask"].sum(axis=0)[..., None]
    affect_probability = np.divide(
        train["affect"].sum(axis=0), affect_denominator,
        out=np.zeros_like(train["affect"][0]), where=affect_denominator > 0,
    )
    presence = train["presence"].astype(bool)
    pair_mask = presence[:, :, None, :] & presence[:, None, :, :]
    pair_mask &= ~np.eye(MAX_ACTORS, dtype=bool)[None, :, :, None]
    relation_denominator = pair_mask.sum(axis=0)[..., None]
    relation_probability = np.divide(
        train["relation"].sum(axis=0), relation_denominator,
        out=np.zeros_like(train["relation"][0]), where=relation_denominator > 0,
    )
    intensity_mask = train["intensity"] >= 0
    intensity = np.divide(
        np.where(intensity_mask, train["intensity"], 0).sum(axis=0), intensity_mask.sum(axis=0),
        out=np.zeros_like(train["intensity"][0]), where=intensity_mask.sum(axis=0) > 0,
    )

    def repeat(value):
        return np.repeat(value[None], rows, axis=0)

    return {
        "semantic": repeat(semantic.astype(np.float32)),
        "node_count": repeat(np.log(np.clip(node_prob, 1e-8, 1)).astype(np.float32)),
        "presence": repeat(_logit(train["presence"].mean(axis=0))),
        "affect": repeat(_logit(affect_probability)),
        "intensity": repeat(intensity.astype(np.float32)),
        "relation": repeat(_logit(relation_probability)),
        "speech": repeat(_logit(train["speech"].mean(axis=0))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-arrays", required=True, type=Path)
    parser.add_argument("--feature-cache-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    with np.load(args.target_arrays, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in (
            "semantic", "video_index", "node_count", "presence", "affect", "affect_mask",
            "intensity", "relation", "speech",
        )}
        video_ids = [str(value).zfill(6) for value in saved["video_ids"].tolist()]
    index_by_id = {value: index for index, value in enumerate(video_ids)}
    semantic_by_id = {value: arrays["semantic"][index] for index, value in enumerate(video_ids)}
    eeg = metadata_only(args.feature_cache_dir / "eeg_features.npz")
    fmri = metadata_only(args.feature_cache_dir / "fmri_features.npz")
    modes = {"eeg": eeg, "fmri": fmri, "fusion": fusion_metadata(eeg, fmri)}
    rows = []
    thresholds = {}
    for modality, metadata in modes.items():
        target_indices = np.asarray([index_by_id[str(row["video_id"]).zfill(6)] for row in metadata])
        split_indices = {
            split: np.asarray([index for index, row in enumerate(metadata) if row["split"] == split])
            for split in ("train", "validation", "test")
        }
        targets = {
            split: {key: value[target_indices[indices]] for key, value in arrays.items()}
            for split, indices in split_indices.items()
        }
        validation_output = constant_outputs(targets["train"], len(split_indices["validation"]))
        frozen = tune_thresholds(validation_output, targets["validation"])
        thresholds[modality] = frozen
        for split in ("validation", "test"):
            output = validation_output if split == "validation" else constant_outputs(
                targets["train"], len(split_indices[split])
            )
            subset = split_indices[split]
            query_ids = [str(metadata[index]["video_id"]).zfill(6) for index in subset]
            record, _ = evaluate(
                output, targets[split], query_ids, semantic_by_id, sorted(set(query_ids)), frozen
            )
            rows.append({"baseline": "empirical_prior_constant", "modality": modality,
                         "split": split, **record})
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "metrics.csv", index=False)
    summary = {
        "status": "complete", "baseline": "empirical_prior_constant",
        "description": "Training-split empirical priors with validation-frozen thresholds; no brain features.",
        "validation_tuned_thresholds": thresholds, "metrics": rows,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
