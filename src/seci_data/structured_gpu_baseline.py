"""GPU baseline for full-data brain-to-SECI semantic and structured prediction.

This is a discriminative stage-1 baseline.  It predicts a train-only semantic
text target plus observable auxiliary targets from cached EEG/fMRI features. It
does not implement the paper's graph-conditioned video diffusion stage.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np


TEXT_FIELDS = ("visual_summary_zh", "audio_summary_zh", "setting", "social_interaction")
FALSE_SOCIAL = {
    "", "无", "没有", "none", "no", "n/a", "not observable", "not_observable",
    "视频中没有显示任何人物互动。", "没有明显的社交互动。", "无明显社交互动。",
}
PEOPLE_CLASSES = 4
EVENT_CLASSES = 5


def load_annotations(path: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            clip_id = str(row["clip_id"]).zfill(6)
            annotation = row.get("annotation", row.get("parsed_response"))
            if not isinstance(annotation, dict):
                continue
            if clip_id in records:
                raise ValueError(f"duplicate annotation: {clip_id}")
            records[clip_id] = annotation
    if not records:
        raise ValueError("annotation file contains no usable records")
    return records


def semantic_text(annotation: dict) -> str:
    parts = [str(annotation.get(field) or "").strip() for field in TEXT_FIELDS]
    parts.extend(str(item).strip() for item in (annotation.get("observable_affect") or []))
    return "。".join(part for part in parts if part)


def people_class(value: object) -> int:
    chinese = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4}
    if isinstance(value, str):
        stripped = value.strip().replace("个人", "").replace("人", "")
        value = chinese.get(stripped, stripped)
    try:
        return min(max(int(value), 0), PEOPLE_CLASSES - 1)
    except (TypeError, ValueError):
        return 0


def speech_present(annotation: dict) -> int:
    value = annotation.get("speech_transcript")
    if value is None:
        return 0
    text = str(value).strip().casefold()
    return int(text not in {"", "none", "null", "n/a", "unknown", "not observable", "not_observable"})


def social_present(annotation: dict) -> int:
    text = str(annotation.get("social_interaction") or "").strip().casefold()
    if text in FALSE_SOCIAL:
        return 0
    negative_fragments = ("没有人物", "没有显示", "没有明显", "无人物", "no social", "no interaction")
    return int(not any(fragment in text for fragment in negative_fragments))


def structured_targets(annotation: dict) -> tuple[int, int, int, int, int]:
    people = people_class(annotation.get("visible_people_count"))
    speech = speech_present(annotation)
    social = social_present(annotation)
    uncertainty = int(bool(annotation.get("uncertainty") or []))
    event_count = min(len(annotation.get("audiovisual_events") or []), EVENT_CLASSES - 1)
    return people, speech, social, uncertainty, event_count


def load_feature_cache(path: Path) -> tuple[np.ndarray, list[dict]]:
    with np.load(path, allow_pickle=False) as cached:
        features = cached["features"].astype(np.float32, copy=False)
        metadata = json.loads(str(cached["metadata_json"]))
    if len(features) != len(metadata):
        raise ValueError(f"cache feature/metadata mismatch: {path}")
    return features, metadata


def filter_annotated(features: np.ndarray, metadata: list[dict], annotations: dict[str, dict]):
    keep = [index for index, row in enumerate(metadata) if str(row["video_id"]).zfill(6) in annotations]
    return features[np.asarray(keep)], [metadata[index] for index in keep]


def fusion_arrays(eeg_features, eeg_metadata, fmri_features, fmri_metadata):
    eeg_lookup = {(str(row["subject"]), str(row["video_id"]).zfill(6)): i for i, row in enumerate(eeg_metadata)}
    fmri_lookup = {(str(row["subject"]), str(row["video_id"]).zfill(6)): i for i, row in enumerate(fmri_metadata)}
    keys = sorted(set(eeg_lookup) & set(fmri_lookup))
    return (
        [eeg_features[[eeg_lookup[key] for key in keys]], fmri_features[[fmri_lookup[key] for key in keys]]],
        [deepcopy(eeg_metadata[eeg_lookup[key]]) for key in keys],
    )


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: int) -> float:
    scores = []
    for label in range(labels):
        tp = int(np.sum((y_true == label) & (y_pred == label)))
        fp = int(np.sum((y_true != label) & (y_pred == label)))
        fn = int(np.sum((y_true == label) & (y_pred != label)))
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2 * tp / denominator)
    return float(np.mean(scores))


def binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denominator = 2 * tp + fp + fn
    return 0.0 if denominator == 0 else float(2 * tp / denominator)


def retrieval_metrics(predicted, query_ids, target_by_id, candidate_ids):
    predicted = np.asarray(predicted, dtype=np.float32)
    predicted /= np.maximum(np.linalg.norm(predicted, axis=1, keepdims=True), 1e-8)
    candidates = np.stack([target_by_id[video_id] for video_id in candidate_ids]).astype(np.float32)
    candidates /= np.maximum(np.linalg.norm(candidates, axis=1, keepdims=True), 1e-8)
    candidate_index = {video_id: index for index, video_id in enumerate(candidate_ids)}
    ranks = []
    chunk = 1024
    for start in range(0, len(predicted), chunk):
        scores = predicted[start:start + chunk] @ candidates.T
        order = np.argsort(-scores, axis=1, kind="stable")
        for offset, row in enumerate(order):
            correct = candidate_index[query_ids[start + offset]]
            ranks.append(int(np.flatnonzero(row == correct)[0]) + 1)
    ranks_array = np.asarray(ranks)
    return {
        "recall_at_1": float(np.mean(ranks_array <= 1)),
        "recall_at_5": float(np.mean(ranks_array <= 5)),
        "recall_at_10": float(np.mean(ranks_array <= 10)),
        "median_rank": float(np.median(ranks_array)),
        "mean_rank": float(np.mean(ranks_array)),
        "queries": int(len(ranks_array)),
        "candidates": int(len(candidate_ids)),
    }, ranks_array


def build_model(input_dims: list[int], hidden_dim: int, semantic_dim: int, dropout: float):
    import torch
    from torch import nn

    class Encoder(nn.Module):
        def __init__(self, input_dim: int):
            super().__init__()
            self.layers = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )

        def forward(self, value):
            return self.layers(value)

    class StructuredModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoders = nn.ModuleList(Encoder(dim) for dim in input_dims)
            joined = hidden_dim * len(input_dims)
            self.fusion = nn.Sequential(
                nn.LayerNorm(joined), nn.Linear(joined, hidden_dim), nn.GELU(), nn.Dropout(dropout)
            )
            self.semantic = nn.Linear(hidden_dim, semantic_dim)
            self.people = nn.Linear(hidden_dim, PEOPLE_CLASSES)
            self.speech = nn.Linear(hidden_dim, 1)
            self.social = nn.Linear(hidden_dim, 1)
            self.uncertainty = nn.Linear(hidden_dim, 1)
            self.events = nn.Linear(hidden_dim, EVENT_CLASSES)

        def forward(self, *values):
            hidden = self.fusion(torch.cat([encoder(value) for encoder, value in zip(self.encoders, values)], dim=-1))
            return {
                "semantic": nn.functional.normalize(self.semantic(hidden), dim=-1),
                "people": self.people(hidden),
                "speech": self.speech(hidden).squeeze(-1),
                "social": self.social(hidden).squeeze(-1),
                "uncertainty": self.uncertainty(hidden).squeeze(-1),
                "events": self.events(hidden),
            }

    return StructuredModel()


def loss_function(outputs, targets, class_weights):
    import torch
    from torch.nn import functional as functional

    cosine = 1.0 - functional.cosine_similarity(outputs["semantic"], targets["semantic"], dim=-1).mean()
    logits = outputs["semantic"] @ targets["semantic"].T / 0.07
    positive = targets["video_index"][:, None].eq(targets["video_index"][None, :])
    positive_logits = logits.masked_fill(~positive, torch.finfo(logits.dtype).min)
    contrastive = -(torch.logsumexp(positive_logits, dim=1) - torch.logsumexp(logits, dim=1)).mean()
    semantic = cosine + 0.10 * contrastive
    people = functional.cross_entropy(outputs["people"], targets["people"], weight=class_weights["people"])
    speech = functional.binary_cross_entropy_with_logits(
        outputs["speech"], targets["speech"], pos_weight=class_weights["speech"])
    social = functional.binary_cross_entropy_with_logits(
        outputs["social"], targets["social"], pos_weight=class_weights["social"])
    uncertainty = functional.binary_cross_entropy_with_logits(
        outputs["uncertainty"], targets["uncertainty"], pos_weight=class_weights["uncertainty"])
    events = functional.cross_entropy(outputs["events"], targets["events"], weight=class_weights["events"])
    total = semantic + 0.30 * people + 0.15 * speech + 0.15 * social + 0.10 * uncertainty + 0.20 * events
    return total, {
        "semantic_loss": semantic.detach(), "cosine_loss": cosine.detach(),
        "contrastive_loss": contrastive.detach(), "people_loss": people.detach(),
        "speech_loss": speech.detach(), "social_loss": social.detach(),
        "uncertainty_loss": uncertainty.detach(), "event_loss": events.detach(),
    }


def batches(indices, batch_size, shuffle, device):
    import torch

    index = torch.as_tensor(indices, dtype=torch.long, device=device)
    if shuffle:
        index = index[torch.randperm(len(index), device=device)]
    return index.split(batch_size)


def predict(model, feature_tensors, indices, batch_size, device):
    import torch

    collected = {key: [] for key in ("semantic", "people", "speech", "social", "uncertainty", "events")}
    model.eval()
    with torch.no_grad():
        for batch in batches(indices, batch_size, False, device):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(*(tensor[batch] for tensor in feature_tensors))
            for key, value in output.items():
                collected[key].append(value.float().cpu())
    return {key: torch.cat(values).numpy() for key, values in collected.items()}


def run_one_modality(name, feature_arrays, metadata, target_arrays, target_by_id, output_dir, args, device):
    import pandas as pd
    import torch

    frame = pd.DataFrame(metadata)
    frame["video_id"] = frame["video_id"].astype(str).str.zfill(6)
    splits = frame["split"].astype(str).to_numpy()
    indices = {split: np.flatnonzero(splits == split) for split in ("train", "validation", "test")}
    if any(len(indices[split]) == 0 for split in indices):
        raise ValueError(f"{name}: an episode split is empty")
    if args.smoke_limit_per_split:
        rng = np.random.default_rng(args.seed)
        indices = {
            split: np.sort(rng.choice(value, min(len(value), args.smoke_limit_per_split), replace=False))
            for split, value in indices.items()
        }
        keep = np.concatenate(list(indices.values()))
        remap = {old: new for new, old in enumerate(keep)}
        feature_arrays = [value[keep] for value in feature_arrays]
        frame = frame.iloc[keep].reset_index(drop=True)
        indices = {split: np.asarray([remap[x] for x in value]) for split, value in indices.items()}

    feature_tensors = [torch.from_numpy(np.ascontiguousarray(value)).to(device) for value in feature_arrays]
    video_ids = frame["video_id"].tolist()
    target_tensors = {
        key: torch.from_numpy(np.ascontiguousarray(value[[target_arrays["index_by_id"][video_id] for video_id in video_ids]])).to(device)
        for key, value in target_arrays.items() if key != "index_by_id"
    }
    train_index = torch.as_tensor(indices["train"], dtype=torch.long, device=device)

    def multiclass_weight(values, classes):
        counts = torch.bincount(values[train_index], minlength=classes).float().clamp_min(1)
        weights = counts.sum() / (classes * counts)
        return weights / weights.mean()

    def positive_weight(values):
        positives = values[train_index].sum().clamp_min(1)
        negatives = len(train_index) - positives
        return (negatives / positives).clamp(0.25, 20.0)

    class_weights = {
        "people": multiclass_weight(target_tensors["people"], PEOPLE_CLASSES),
        "events": multiclass_weight(target_tensors["events"], EVENT_CLASSES),
        "speech": positive_weight(target_tensors["speech"]),
        "social": positive_weight(target_tensors["social"]),
        "uncertainty": positive_weight(target_tensors["uncertainty"]),
    }
    model = build_model([value.shape[1] for value in feature_arrays], args.hidden_dim,
                        target_tensors["semantic"].shape[1], args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    best_state = None
    best_validation = math.inf
    stale = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        training_losses = []
        for batch in batches(indices["train"], args.batch_size, True, device):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outputs = model(*(tensor[batch] for tensor in feature_tensors))
                targets = {key: value[batch] for key, value in target_tensors.items()}
                loss, _ = loss_function(outputs, targets, class_weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            training_losses.append(float(loss.detach()))
        model.eval()
        validation_losses = []
        with torch.no_grad():
            for batch in batches(indices["validation"], args.batch_size, False, device):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    outputs = model(*(tensor[batch] for tensor in feature_tensors))
                    targets = {key: value[batch] for key, value in target_tensors.items()}
                    value, _ = loss_function(outputs, targets, class_weights)
                validation_losses.append(float(value))
        scheduler.step()
        train_loss = float(np.mean(training_losses))
        validation_loss = float(np.mean(validation_losses))
        history.append({"modality": name, "epoch": epoch, "train_loss": train_loss,
                        "validation_loss": validation_loss, "learning_rate": optimizer.param_groups[0]["lr"],
                        "elapsed_seconds": time.perf_counter() - started})
        print(json.dumps(history[-1]), flush=True)
        if validation_loss < best_validation - args.min_delta:
            best_validation = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError(f"{name}: no model state was selected")
    model.load_state_dict(best_state)
    torch.save({"model_state": best_state, "input_dims": [value.shape[1] for value in feature_arrays],
                "hidden_dim": args.hidden_dim, "semantic_dim": target_tensors["semantic"].shape[1]},
               output_dir / "checkpoints" / f"{name}_best.pt")

    metrics = []
    rank_rows = []
    prediction_rows = []
    confusion_rows = []
    for split in ("validation", "test"):
        subset = indices[split]
        output = predict(model, feature_tensors, subset, args.batch_size, device)
        subset_ids = frame.iloc[subset]["video_id"].tolist()
        candidate_ids = sorted(set(subset_ids))
        retrieval, ranks = retrieval_metrics(output["semantic"], subset_ids, target_by_id, candidate_ids)
        people_true = target_tensors["people"][torch.as_tensor(subset, device=device)].cpu().numpy()
        people_pred = output["people"].argmax(axis=1)
        event_true = target_tensors["events"][torch.as_tensor(subset, device=device)].cpu().numpy()
        event_pred = output["events"].argmax(axis=1)
        record = {"modality": name, "split": split, **retrieval,
                  "semantic_cosine": float(np.mean(np.sum(
                      output["semantic"] * target_tensors["semantic"][torch.as_tensor(subset, device=device)].cpu().numpy(), axis=1))),
                  "people_accuracy": float(np.mean(people_true == people_pred)),
                  "people_macro_f1": macro_f1(people_true, people_pred, PEOPLE_CLASSES),
                  "event_accuracy": float(np.mean(event_true == event_pred)),
                  "event_macro_f1": macro_f1(event_true, event_pred, EVENT_CLASSES)}
        for key in ("speech", "social", "uncertainty"):
            truth = target_tensors[key][torch.as_tensor(subset, device=device)].cpu().numpy().astype(int)
            pred = (output[key] >= 0).astype(int)
            record[f"{key}_accuracy"] = float(np.mean(truth == pred))
            record[f"{key}_f1"] = binary_f1(truth, pred)
        metrics.append(record)
        for row_index, rank, truth, pred in zip(subset, ranks, people_true, people_pred):
            row = frame.iloc[int(row_index)]
            rank_rows.append({"modality": name, "split": split, "subject": row["subject"],
                              "video_id": row["video_id"], "rank": int(rank)})
            prediction_rows.append({"modality": name, "split": split, "subject": row["subject"],
                                    "video_id": row["video_id"], "people_true": int(truth),
                                    "people_pred": int(pred)})
        matrix = np.zeros((PEOPLE_CLASSES, PEOPLE_CLASSES), dtype=int)
        for truth, pred in zip(people_true, people_pred):
            matrix[int(truth), int(pred)] += 1
        for truth in range(PEOPLE_CLASSES):
            for pred in range(PEOPLE_CLASSES):
                confusion_rows.append({"modality": name, "split": split, "true": truth,
                                       "predicted": pred, "count": int(matrix[truth, pred])})
    elapsed = time.perf_counter() - started
    counts = {split: int(len(value)) for split, value in indices.items()}
    del feature_tensors, target_tensors, model, optimizer
    torch.cuda.empty_cache()
    return metrics, rank_rows, prediction_rows, confusion_rows, history, counts, elapsed


def render_figures(metrics_frame, history_frame, ranks_frame, confusion_frame, output_dir):
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for modality, group in history_frame.groupby("modality"):
        axes[0].plot(group["epoch"], group["train_loss"], label=f"{modality} train")
        axes[0].plot(group["epoch"], group["validation_loss"], linestyle="--", label=f"{modality} val")
    axes[0].set(title="Training curves", xlabel="Epoch", ylabel="Weighted loss")
    axes[0].legend(fontsize=8)
    test = metrics_frame[metrics_frame["split"] == "test"].set_index("modality")
    test[["recall_at_1", "recall_at_5", "recall_at_10"]].plot.bar(ax=axes[1])
    axes[1].set(title="Test semantic retrieval", xlabel="Modality", ylabel="Recall", ylim=(0, 1))
    figure.tight_layout()
    figure.savefig(output_dir / "figures" / "training_and_retrieval.png", dpi=180)
    plt.close(figure)

    auxiliary = metrics_frame[metrics_frame["split"] == "test"].set_index("modality")
    columns = ["people_macro_f1", "event_macro_f1", "speech_f1", "social_f1", "uncertainty_f1"]
    figure, axis = plt.subplots(figsize=(10, 4.8))
    auxiliary[columns].plot.bar(ax=axis)
    axis.set(title="Test structured prediction", xlabel="Modality", ylabel="F1", ylim=(0, 1))
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(output_dir / "figures" / "structured_f1.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    for modality, group in ranks_frame[ranks_frame["split"] == "test"].groupby("modality"):
        values = np.sort(group["rank"].to_numpy())
        axis.plot(values, np.arange(1, len(values) + 1) / len(values), label=modality)
    axis.set(title="Test retrieval-rank CDF", xlabel="Rank (lower is better)", ylabel="Cumulative fraction")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "figures" / "retrieval_rank_cdf.png", dpi=180)
    plt.close(figure)

    modalities = sorted(confusion_frame["modality"].unique())
    figure, axes = plt.subplots(1, len(modalities), figsize=(5 * len(modalities), 4))
    axes = np.atleast_1d(axes)
    for axis, modality in zip(axes, modalities):
        group = confusion_frame[(confusion_frame["split"] == "test") & (confusion_frame["modality"] == modality)]
        matrix = group.pivot(index="true", columns="predicted", values="count").fillna(0)
        sns.heatmap(matrix, annot=True, fmt="g", cmap="Blues", ax=axis)
        axis.set_title(f"{modality}: people count")
    figure.tight_layout()
    figure.savefig(output_dir / "figures" / "people_confusion_test.png", dpi=180)
    plt.close(figure)


def run(args) -> Path:
    import pandas as pd
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer

    started = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is required unless --allow-cpu is set")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    for child in ("tables", "figures", "reports", "checkpoints"):
        (args.output_dir / child).mkdir(parents=True, exist_ok=False)

    annotations = load_annotations(args.annotations_jsonl)
    caches = {}
    for modality in ("eeg", "fmri"):
        features, metadata = load_feature_cache(args.feature_cache_dir / f"{modality}_features.npz")
        caches[modality] = filter_annotated(features, metadata, annotations)
    train_ids = sorted({str(row["video_id"]).zfill(6) for _, metadata in caches.values()
                        for row in metadata if row["split"] == "train"})
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2,
                                 max_features=args.semantic_dim, sublinear_tf=True, norm="l2")
    vectorizer.fit([semantic_text(annotations[video_id]) for video_id in train_ids])
    annotation_ids = sorted(annotations)
    semantic = vectorizer.transform([semantic_text(annotations[video_id]) for video_id in annotation_ids]).toarray().astype(np.float32)
    structures = np.asarray([structured_targets(annotations[video_id]) for video_id in annotation_ids], dtype=np.int64)
    target_arrays = {
        "semantic": semantic,
        "people": structures[:, 0],
        "speech": structures[:, 1].astype(np.float32),
        "social": structures[:, 2].astype(np.float32),
        "uncertainty": structures[:, 3].astype(np.float32),
        "events": structures[:, 4],
        "video_index": np.arange(len(annotation_ids), dtype=np.int64),
        "index_by_id": {video_id: index for index, video_id in enumerate(annotation_ids)},
    }
    target_by_id = {video_id: semantic[index] for index, video_id in enumerate(annotation_ids)}
    np.savez_compressed(args.output_dir / "tables" / "semantic_targets.npz",
                        video_ids=np.asarray(annotation_ids), targets=semantic,
                        vocabulary=np.asarray(vectorizer.get_feature_names_out()))

    mode_inputs = {
        "eeg": ([caches["eeg"][0]], caches["eeg"][1]),
        "fmri": ([caches["fmri"][0]], caches["fmri"][1]),
    }
    mode_inputs["fusion"] = fusion_arrays(caches["eeg"][0], caches["eeg"][1],
                                           caches["fmri"][0], caches["fmri"][1])
    all_metrics, all_ranks, all_predictions, all_confusion, all_history = [], [], [], [], []
    sample_counts, modality_seconds = {}, {}
    for modality in args.modalities:
        arrays, metadata = mode_inputs[modality]
        result = run_one_modality(modality, arrays, metadata, target_arrays, target_by_id,
                                  args.output_dir, args, device)
        metrics, ranks, predictions, confusion, history, counts, elapsed = result
        all_metrics.extend(metrics); all_ranks.extend(ranks); all_predictions.extend(predictions)
        all_confusion.extend(confusion); all_history.extend(history)
        sample_counts[modality] = counts; modality_seconds[modality] = elapsed

    metrics_frame = pd.DataFrame(all_metrics)
    ranks_frame = pd.DataFrame(all_ranks)
    predictions_frame = pd.DataFrame(all_predictions)
    confusion_frame = pd.DataFrame(all_confusion)
    history_frame = pd.DataFrame(all_history)
    metrics_frame.to_csv(args.output_dir / "tables" / "metrics.csv", index=False)
    ranks_frame.to_csv(args.output_dir / "tables" / "retrieval_ranks.csv", index=False)
    predictions_frame.to_csv(args.output_dir / "tables" / "people_predictions.csv", index=False)
    confusion_frame.to_csv(args.output_dir / "tables" / "people_confusion.csv", index=False)
    history_frame.to_csv(args.output_dir / "tables" / "training_curves.csv", index=False)
    pd.DataFrame([{"modality": modality, **counts, "elapsed_seconds": modality_seconds[modality]}
                  for modality, counts in sample_counts.items()]).to_csv(
                      args.output_dir / "tables" / "sample_counts.csv", index=False)
    render_figures(metrics_frame, history_frame, ranks_frame, confusion_frame, args.output_dir)

    summary = {
        "status": "complete",
        "scope": "full_machine_preannotation_structured_gpu_baseline",
        "not_claimed": "This is not the graph-conditioned video diffusion stage of NeuroSECI.",
        "annotations": len(annotations),
        "semantic_dimensions": int(semantic.shape[1]),
        "modalities": args.modalities,
        "sample_counts": sample_counts,
        "modality_seconds": modality_seconds,
        "elapsed_seconds": time.time() - started,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "metrics": all_metrics,
    }
    (args.output_dir / "reports" / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Full structured GPU baseline", "",
             "This run predicts train-only semantic targets and observable structured targets from brain features.",
             "It is a full-data discriminative baseline, not the graph-conditioned video diffusion stage.", "",
             "```text", metrics_frame.to_string(index=False), "```", ""]
    (args.output_dir / "reports" / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return args.output_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-cache-dir", type=Path, required=True)
    parser.add_argument("--annotations-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--modalities", nargs="+", choices=("eeg", "fmri", "fusion"),
                        default=["eeg", "fmri", "fusion"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--semantic-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--smoke-limit-per-split", type=int, default=0)
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    output = run(args)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
