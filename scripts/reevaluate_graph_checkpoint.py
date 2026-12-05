#!/usr/bin/env python3
"""Re-evaluate saved graph checkpoints with predictions restored to row order."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from seci_data.graph_gpu_model import (
    _subject_train_zscore,
    build_graph_arrays,
    evaluate,
    graph_text,
    AFFECT_LABELS,
    GRAPH_RELEASE_SHA256,
    RELATION_TYPES,
    load_graph_reference,
    tune_thresholds,
)
from seci_data.graph_transformer_model import build_model, consensus_view, predict, select_eeg_channels
from seci_data.structured_gpu_baseline import filter_annotated, fusion_arrays, load_feature_cache


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--feature-cache-dir", required=True, type=Path)
    parser.add_argument("--graph-targets-jsonl", required=True, type=Path)
    parser.add_argument("--graph-target-release", choices=tuple(GRAPH_RELEASE_SHA256),
                        help="Require the specified evaluation-reference SHA-256")
    parser.add_argument("--frozen-training-graph-targets-jsonl", type=Path,
                        help="Replay original thresholds and semantic targets from the training reference")
    parser.add_argument("--frozen-thresholds-json", type=Path,
                        help="Archived per-modality thresholds from the corrected-row-order evaluation")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--modalities", nargs="+", choices=("eeg", "fmri", "fusion"))
    parser.add_argument("--eeg-rows", type=int, choices=(64, 69),
                        help="For archived checkpoints without input-protocol.json; defaults to 69")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def target_subset(target_arrays, selected):
    return {
        key: value[selected]
        for key, value in target_arrays.items()
        if key != "index_by_id"
    }


def required_cache_modalities(modalities):
    required = set()
    for modality in modalities:
        if modality == "fusion":
            required.update(("eeg", "fmri"))
        else:
            required.add(modality)
    return tuple(name for name in ("eeg", "fmri") if name in required)


def original_training_clip_ids(cache_dir, graphs):
    """The training entry point fits TF-IDF on train IDs from both cache manifests."""
    ids = set()
    for modality in ("eeg", "fmri"):
        with np.load(cache_dir / f"{modality}_features.npz", allow_pickle=False) as cache:
            metadata = json.loads(str(cache["metadata_json"]))
        ids.update(str(row["video_id"]).zfill(6) for row in metadata if row["split"] == "train")
    return sorted(ids.intersection(graphs))


def original_thresholds(summary, modalities):
    values = summary["validation_tuned_thresholds"]
    shapes = {"presence": (), "speech": (), "affect": (len(AFFECT_LABELS),),
              "relation": (len(RELATION_TYPES),)}
    for name in modalities:
        for head, shape in shapes.items():
            cut = np.asarray(values[name][head], dtype=float)
            if cut.shape != shape or not np.isfinite(cut).all() or ((cut < 0) | (cut > 1)).any():
                raise ValueError(f"invalid saved threshold for {name}/{head}")
    return {name: values[name] for name in modalities}


def main():
    args = parse_args()
    import pandas as pd
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer

    available = [
        name for name in (args.modalities or ["eeg", "fmri", "fusion"])
        if (args.run_dir / f"checkpoints/{name}_best.pt").is_file()
    ]
    if not available:
        raise FileNotFoundError("no requested checkpoints found")

    graphs, reference = load_graph_reference(args.graph_targets_jsonl, args.graph_target_release)
    semantic_graphs = graphs
    semantic_reference = reference
    saved_cuts = None
    cut_path, cut_sha256 = None, None
    if args.frozen_thresholds_json and not args.frozen_training_graph_targets_jsonl:
        raise ValueError("--frozen-thresholds-json requires the original training reference")
    if args.frozen_training_graph_targets_jsonl:
        semantic_graphs, semantic_reference = load_graph_reference(args.frozen_training_graph_targets_jsonl)
        if semantic_graphs.keys() != graphs.keys():
            raise ValueError("training and evaluation graph references cover different clips")
        cut_path = args.run_dir / "reports/summary.json"
        raw = cut_path.read_bytes()
        run_summary = json.loads(raw)
        saved_reference = run_summary.get("graph_reference")
        if saved_reference and saved_reference["sha256"] != semantic_reference["sha256"]:
            raise ValueError("frozen semantic reference differs from the training run fingerprint")
        if args.frozen_thresholds_json:
            cut_path = args.frozen_thresholds_json
            raw = cut_path.read_bytes()
            run_summary = {"validation_tuned_thresholds": json.loads(raw)}
        cut_sha256 = hashlib.sha256(raw).hexdigest()
        saved_cuts = original_thresholds(run_summary, available)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    protocol = args.run_dir / "input-protocol.json"
    if protocol.is_file():
        trained_rows = json.loads(protocol.read_bytes())["eeg_rows"]
        if args.eeg_rows is not None and args.eeg_rows != trained_rows:
            raise ValueError("EEG channel selection differs from training")
    else:
        trained_rows = args.eeg_rows if args.eeg_rows is not None else 69
    caches = {}
    for modality in required_cache_modalities(available):
        values, metadata = load_feature_cache(args.feature_cache_dir / f"{modality}_features.npz")
        if modality == "eeg":
            values = select_eeg_channels(values, trained_rows)
        caches[modality] = filter_annotated(values, metadata, graphs)
    modes = {}
    for modality in ("eeg", "fmri"):
        if modality in caches:
            modes[modality] = ([caches[modality][0]], caches[modality][1])
    if "fusion" in available:
        modes["fusion"] = fusion_arrays(
            caches["eeg"][0], caches["eeg"][1],
            caches["fmri"][0], caches["fmri"][1],
        )

    first = torch.load(
        args.run_dir / f"checkpoints/{available[0]}_best.pt",
        map_location="cpu", weights_only=False,
    )
    semantic_dim = int(first["arguments"]["semantic_dim"])
    train_ids = sorted({
        str(row["video_id"]).zfill(6)
        for _, metadata in caches.values() for row in metadata
        if row["split"] == "train"
    })
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 4), min_df=2,
        max_features=semantic_dim, sublinear_tf=True, norm="l2",
    )
    if saved_cuts is not None:
        train_ids = original_training_clip_ids(args.feature_cache_dir, semantic_graphs)
    vectorizer.fit([graph_text(semantic_graphs[clip_id]) for clip_id in train_ids])
    ordered_ids = sorted(graphs)
    semantic = vectorizer.transform([
        graph_text(semantic_graphs[clip_id]) for clip_id in ordered_ids
    ]).toarray().astype(np.float32)
    target_arrays = build_graph_arrays(graphs, semantic, ordered_ids)
    semantic_by_id = {clip_id: semantic[index] for index, clip_id in enumerate(ordered_ids)}
    device = torch.device(args.device)
    rows, frozen_thresholds = [], {}

    for name in available:
        checkpoint = torch.load(
            args.run_dir / f"checkpoints/{name}_best.pt",
            map_location="cpu", weights_only=False,
        )
        config = checkpoint["arguments"]
        arrays, metadata = modes[name]
        split = np.asarray([row["split"] for row in metadata])
        indices = {
            value: np.flatnonzero(split == value)
            for value in ("train", "validation", "test")
        }
        subject_lookup = {
            subject: index for index, subject in enumerate(checkpoint["subjects"])
        }
        subject_np = np.asarray([
            subject_lookup[str(row["subject"])] for row in metadata
        ])
        target_index = np.asarray([
            target_arrays["index_by_id"][str(row["video_id"]).zfill(6)]
            for row in metadata
        ])
        features = [
            torch.from_numpy(np.ascontiguousarray(value)).to(device) for value in arrays
        ]
        if config.get("feature_normalization") == "subject_train_zscore":
            features = _subject_train_zscore(features, metadata, indices["train"], device)
        subjects = torch.from_numpy(subject_np).to(device)
        model = build_model(
            checkpoint["input_dims"], len(checkpoint["subjects"]),
            int(config["hidden_dim"]), semantic_dim, float(config["dropout"]),
            int(config["encoder_layers"]), int(config["decoder_layers"]),
            int(config["heads"]), int(config["relation_rank"]),
            float(config["modality_dropout"]),
            not bool(config.get("disable_subject_film", False)),
            not bool(config.get("disable_reliability_gate", False)),
            int(config.get("eeg_adapter_dim", 0)),
            bool(config.get("shared_private", False)),
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        validation_index = indices["validation"]
        validation_output = predict(
            model, features, subjects, validation_index, metadata,
            int(config["batch_size"]), device,
        )
        validation_target = target_subset(
            target_arrays, target_index[validation_index]
        )
        thresholds = (saved_cuts[name] if saved_cuts is not None
                      else tune_thresholds(validation_output, validation_target))
        frozen_thresholds[name] = thresholds

        for split_name in ("validation", "test"):
            subset = indices[split_name]
            output = validation_output if split_name == "validation" else predict(
                model, features, subjects, subset, metadata,
                int(config["batch_size"]), device,
            )
            target = target_subset(target_arrays, target_index[subset])
            query_ids = [str(metadata[index]["video_id"]).zfill(6) for index in subset]
            individual, _ = evaluate(
                output, target, query_ids, semantic_by_id,
                sorted(set(query_ids)), thresholds,
            )
            rows.append({
                "modality": name, "split": split_name, "level": "individual",
                **individual,
            })
            consensus_output, consensus_target, consensus_ids = consensus_view(
                output, target, query_ids
            )
            consensus, _ = evaluate(
                consensus_output, consensus_target, consensus_ids,
                semantic_by_id, consensus_ids, thresholds,
            )
            rows.append({
                "modality": name, "split": split_name,
                "level": "cross_subject_consensus", **consensus,
            })
        del model, features, subjects
        torch.cuda.empty_cache()

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "metrics.csv", index=False)
    (args.output_dir / "thresholds.json").write_text(
        json.dumps(frozen_thresholds, indent=2) + "\n"
    )
    report = {
        "run_dir": str(args.run_dir),
        "status": "complete",
        "fix": "predictions restored from grouped batches to requested sample order",
        "graph_reference": reference,
        "semantic_reference": semantic_reference,
        "threshold_source": str(cut_path.resolve()) if cut_path else "validation refit",
        "threshold_source_sha256": cut_sha256,
        "semantic_fit_clips": len(train_ids),
        "metrics": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
