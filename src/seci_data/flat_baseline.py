"""Flat pilot SECI baseline over preprocessed CineBrain arrays.

The module deliberately labels its outputs as pilot evidence: the semantic
targets are machine preannotations rather than adjudicated graph annotations.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import tarfile
import time
from pathlib import Path
from typing import Iterable

import numpy as np


EEG_BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 80.0))
EEG_CHANNELS = 69
TEXT_FIELDS = ("visual_summary_zh", "audio_summary_zh", "setting", "social_interaction")


def people_bucket(value: object) -> int:
    """Map free-form machine person counts to the four classes 0, 1, 2, 3+."""
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, (int, float)):
        return min(max(int(value), 0), 3)
    text = str(value).strip().casefold()
    chinese = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
               "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    if any(token in text for token in ("多于", "超过", "以上", "+", "multiple", "several")):
        numbers = re.findall(r"\d+", text)
        return min(int(numbers[0]), 3) if numbers else 3
    match = re.search(r"\d+", text)
    if match:
        return min(int(match.group()), 3)
    for token, count in chinese.items():
        if token in text:
            return min(count, 3)
    return 0


def normalize_eeg_array(array: np.ndarray) -> np.ndarray:
    """Normalize the documented 69/70-channel archive variants to 69 channels."""
    data = np.asarray(array)
    if data.ndim != 2 or data.shape[1] != 800 or data.shape[0] not in (69, 70):
        raise ValueError(f"unsupported EEG archive array shape {data.shape}")
    return data[:EEG_CHANNELS]


def eeg_window_features(window: np.ndarray, sampling_rate: float = 1000.0) -> np.ndarray:
    """Return bin/channel moments and log band powers for a [bin, channel, time] window."""
    data = np.asarray(window, dtype=np.float64)
    if data.ndim != 3 or data.shape[0] != 5 or data.shape[-1] < 2:
        raise ValueError(f"EEG window must have shape [5, channel, time], got {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError("EEG window contains non-finite values")
    spectra = np.abs(np.fft.rfft(data, axis=-1)) ** 2
    frequencies = np.fft.rfftfreq(data.shape[-1], d=1.0 / sampling_rate)
    statistics = [data.mean(axis=-1), data.std(axis=-1)]
    for low, high in EEG_BANDS:
        mask = (frequencies >= low) & (frequencies < high)
        statistics.append(np.log1p(spectra[..., mask].mean(axis=-1)))
    # Preserve bin locality: [bin, statistic, channel].
    return np.stack(statistics, axis=1).astype(np.float32).reshape(-1)


def fmri_window_features(window: np.ndarray) -> np.ndarray:
    """Return voxel-wise temporal mean and standard deviation."""
    data = np.asarray(window, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] != 5:
        raise ValueError(f"fMRI window must have shape [5, voxel], got {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError("fMRI window contains non-finite values")
    return np.concatenate((data.mean(axis=0), data.std(axis=0))).astype(np.float32)


def fmri_temporal_window_features(window: np.ndarray) -> np.ndarray:
    """Preserve all five aligned fMRI time bins instead of temporal moments."""
    data = np.asarray(window, dtype=np.float32)
    if data.ndim != 2 or data.shape[0] != 5:
        raise ValueError(f"fMRI window must have five time bins, got {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError("fMRI window contains non-finite values")
    return np.ascontiguousarray(data).reshape(-1)


def _row_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, np.finfo(np.float64).eps)


def _markdown_table(frame) -> str:
    """Render a small DataFrame without making tabulate a runtime requirement."""
    columns = [str(column) for column in frame.columns]
    rows = [[str(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def retrieval_metrics(
    predicted: np.ndarray,
    query_video_ids: Iterable[str],
    candidate_targets: np.ndarray,
    candidate_video_ids: Iterable[str],
) -> tuple[dict[str, float], np.ndarray]:
    """Rank the matching video target by cosine similarity."""
    queries = [str(item) for item in query_video_ids]
    candidates = [str(item) for item in candidate_video_ids]
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate video IDs must be unique")
    if np.asarray(predicted).shape[0] != len(queries):
        raise ValueError("prediction/query row mismatch")
    candidate_index = {video_id: index for index, video_id in enumerate(candidates)}
    unknown = sorted(set(queries) - set(candidate_index))
    if unknown:
        raise ValueError(f"query video is absent from candidate set: {unknown[:3]}")
    similarities = _row_normalize(predicted) @ _row_normalize(candidate_targets).T
    order = np.argsort(-similarities, axis=1, kind="stable")
    ranks = np.empty(len(queries), dtype=np.int64)
    for row, video_id in enumerate(queries):
        ranks[row] = int(np.flatnonzero(order[row] == candidate_index[video_id])[0]) + 1
    metrics = {
        "recall_at_1": float(np.mean(ranks <= 1)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "recall_at_10": float(np.mean(ranks <= 10)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        "queries": int(len(ranks)),
        "candidates": int(len(candidates)),
    }
    return metrics, ranks


def _load_annotations(path: Path) -> dict[str, dict]:
    annotations: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            clip_id = str(record["clip_id"]).zfill(6)
            if clip_id in annotations:
                raise ValueError(f"duplicate annotation {clip_id}")
            annotations[clip_id] = record["annotation"]
    if not annotations:
        raise ValueError("annotation file is empty")
    return annotations


def _semantic_text(annotation: dict) -> str:
    parts = [str(annotation.get(field) or "") for field in TEXT_FIELDS]
    affect = annotation.get("observable_affect") or []
    parts.extend(str(item) for item in affect)
    return "。".join(part.strip() for part in parts if part.strip())


def _member_index(archive: tarfile.TarFile) -> dict[int, tarfile.TarInfo]:
    result: dict[int, tarfile.TarInfo] = {}
    for member in archive.getmembers():
        if not member.isfile() or not member.name.endswith(".npy"):
            continue
        try:
            index = int(Path(member.name).stem)
        except ValueError:
            continue
        if index in result:
            raise ValueError(f"duplicate numeric archive member index {index}")
        result[index] = member
    return result


def _read_npy(archive: tarfile.TarFile, member: tarfile.TarInfo) -> np.ndarray:
    stream = archive.extractfile(member)
    if stream is None:
        raise ValueError(f"could not read {member.name}")
    return np.load(io.BytesIO(stream.read()), allow_pickle=False)


def _extract_modality(dataset_root: Path, rows, modality: str) -> tuple[np.ndarray, list[dict]]:
    feature_rows: list[np.ndarray] = []
    metadata: list[dict] = []
    archive_name = "EEG_preprocessed_data.tar" if modality == "eeg" else "fMRI_preprocessed_data.tar"
    feature_function = eeg_window_features if modality == "eeg" else fmri_window_features
    for subject, subject_rows in rows.groupby("subject", sort=True):
        archive_path = dataset_root / str(subject) / archive_name
        if not archive_path.is_file():
            raise FileNotFoundError(archive_path)
        with tarfile.open(archive_path, "r") as archive:
            members = _member_index(archive)
            for row in subject_rows.itertuples(index=False):
                indices = range(int(row.brain_start_index), int(row.brain_end_index) + 1)
                missing = [index for index in indices if index not in members]
                if missing:
                    raise ValueError(f"{archive_path}: missing indices {missing}")
                arrays = [_read_npy(archive, members[index]) for index in indices]
                if modality == "eeg":
                    arrays = [normalize_eeg_array(array) for array in arrays]
                window = np.stack(arrays)
                feature_rows.append(feature_function(window))
                metadata.append({
                    "subject": str(row.subject),
                    "video_id": str(row.video_id).zfill(6),
                    "split": str(row.seci_episode_split_v1),
                    "season": int(row.season),
                    "episode": int(row.episode),
                })
    return np.stack(feature_rows), metadata


def _load_or_extract(dataset_root: Path, rows, modality: str, cache_path: Path):
    if cache_path.is_file():
        cached = np.load(cache_path, allow_pickle=False)
        metadata = json.loads(str(cached["metadata_json"]))
        return cached["features"], metadata
    features, metadata = _extract_modality(dataset_root, rows, modality)
    np.savez_compressed(cache_path, features=features, metadata_json=json.dumps(metadata))
    return features, metadata


def _fit_and_evaluate(name, features, metadata, texts, people, output_dir, seed):
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler

    frame = pd.DataFrame(metadata)
    split_episodes = {
        split: set(zip(group["season"], group["episode"]))
        for split, group in frame.groupby("split")
    }
    split_names = list(split_episodes)
    for i, left in enumerate(split_names):
        for right in split_names[i + 1:]:
            if split_episodes[left] & split_episodes[right]:
                raise ValueError(f"episode leakage between {left} and {right}")
    train_mask = frame["split"].eq("train").to_numpy()
    if not train_mask.any():
        raise ValueError(f"{name}: no training rows")
    train_video_ids = sorted(set(frame.loc[train_mask, "video_id"]))
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1, max_features=256)
    vectorizer.fit([texts[video_id] for video_id in train_video_ids])
    target_by_id = {video_id: vectorizer.transform([text]).toarray()[0]
                    for video_id, text in texts.items()}
    targets = np.stack([target_by_id[video_id] for video_id in frame["video_id"]])

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(features[train_mask])
    components = min(128, train_scaled.shape[0] - 1, train_scaled.shape[1])
    pca = PCA(n_components=max(1, components), random_state=seed)
    train_embedding = pca.fit_transform(train_scaled)
    embedding = np.empty((len(features), train_embedding.shape[1]), dtype=np.float32)
    embedding[train_mask] = train_embedding
    embedding[~train_mask] = pca.transform(scaler.transform(features[~train_mask]))
    regressor = Ridge(alpha=10.0).fit(embedding[train_mask], targets[train_mask])

    y_people = np.array([people_bucket(people[video_id]) for video_id in frame["video_id"]])
    classifier = None
    if len(np.unique(y_people[train_mask])) > 1:
        classifier = LogisticRegression(max_iter=10000, tol=1e-3,
                                        class_weight="balanced", random_state=seed)
        classifier.fit(embedding[train_mask], y_people[train_mask])

    records = []
    rank_rows = []
    for split in ("validation", "test"):
        mask = frame["split"].eq(split).to_numpy()
        if not mask.any():
            continue
        candidate_ids = sorted(set(frame.loc[mask, "video_id"]))
        candidates = np.stack([target_by_id[video_id] for video_id in candidate_ids])
        predictions = regressor.predict(embedding[mask])
        retrieval, ranks = retrieval_metrics(predictions, frame.loc[mask, "video_id"], candidates, candidate_ids)
        record = {"modality": name, "split": split, **retrieval,
                  "pca_components": int(embedding.shape[1]),
                  "pca_variance": float(pca.explained_variance_ratio_.sum())}
        if classifier is not None:
            predicted_people = classifier.predict(embedding[mask])
            record.update(people_accuracy=float(accuracy_score(y_people[mask], predicted_people)),
                          people_macro_f1=float(f1_score(y_people[mask], predicted_people,
                                                         average="macro", zero_division=0)))
        records.append(record)
        for index, rank in zip(frame.index[mask], ranks):
            rank_rows.append({"modality": name, "split": split,
                              "subject": frame.at[index, "subject"],
                              "video_id": frame.at[index, "video_id"], "rank": int(rank)})
    return records, rank_rows


def run_baseline(dataset_root: Path, alignment_csv: Path, annotations_jsonl: Path,
                 output_dir: Path, seed: int = 20261118) -> Path:
    """Extract cached features, fit pilot models, and publish a result package."""
    import pandas as pd

    started = time.time()
    if output_dir.exists():
        cache_complete = all((output_dir / "cache" / f"{modality}_features.npz").is_file()
                             for modality in ("eeg", "fmri"))
        published = (output_dir / "reports" / "summary.json").exists()
        if not cache_complete or published:
            raise FileExistsError(f"output already exists and is not a resumable cache-only run: {output_dir}")
        for child in ("tables", "figures", "reports", "cache"):
            (output_dir / child).mkdir(parents=True, exist_ok=True)
    else:
        for child in ("tables", "figures", "reports", "cache"):
            (output_dir / child).mkdir(parents=True, exist_ok=False)
    annotations = _load_annotations(annotations_jsonl)
    texts = {clip_id: _semantic_text(annotation) for clip_id, annotation in annotations.items()}
    people = {clip_id: annotation["visible_people_count"] for clip_id, annotation in annotations.items()}
    if any(not text for text in texts.values()):
        raise ValueError("empty semantic target")
    alignment = pd.read_csv(alignment_csv, dtype={"video_id": str})
    alignment["video_id"] = alignment["video_id"].str.zfill(6)
    alignment = alignment[alignment["video_id"].isin(annotations)].copy()
    modalities = {}
    for modality in ("eeg", "fmri"):
        eligible = f"recommended_{modality}_eligible"
        rows = alignment[alignment[eligible].astype(str).str.lower().eq("true")].copy()
        modalities[modality] = _load_or_extract(
            dataset_root, rows, modality, output_dir / "cache" / f"{modality}_features.npz")

    eeg_features, eeg_meta = modalities["eeg"]
    fmri_features, fmri_meta = modalities["fmri"]
    eeg_lookup = {(row["subject"], row["video_id"]): i for i, row in enumerate(eeg_meta)}
    fmri_lookup = {(row["subject"], row["video_id"]): i for i, row in enumerate(fmri_meta)}
    fusion_keys = sorted(set(eeg_lookup) & set(fmri_lookup))
    fusion_features = np.concatenate((
        eeg_features[[eeg_lookup[key] for key in fusion_keys]],
        fmri_features[[fmri_lookup[key] for key in fusion_keys]],
    ), axis=1)
    fusion_meta = [eeg_meta[eeg_lookup[key]] for key in fusion_keys]

    metrics, ranks = [], []
    for name, features, metadata in (
        ("eeg", eeg_features, eeg_meta), ("fmri", fmri_features, fmri_meta),
        ("fusion", fusion_features, fusion_meta),
    ):
        result, detail = _fit_and_evaluate(name, features, metadata, texts, people, output_dir, seed)
        metrics.extend(result)
        ranks.extend(detail)
    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(output_dir / "tables/metrics.csv", index=False)
    pd.DataFrame(ranks).to_csv(output_dir / "tables/query_ranks.csv", index=False)
    sample_counts = pd.DataFrame([
        {"modality": name, "rows": len(metadata),
         **{f"{split}_rows": sum(row["split"] == split for row in metadata)
            for split in ("train", "validation", "test")}}
        for name, _, metadata in (("eeg", eeg_features, eeg_meta),
                                  ("fmri", fmri_features, fmri_meta),
                                  ("fusion", fusion_features, fusion_meta))
    ])
    sample_counts.to_csv(output_dir / "tables/sample_counts.csv", index=False)

    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for modality, group in metrics_frame.groupby("modality"):
        axes[0].plot(group["split"], group["recall_at_5"], marker="o", label=modality)
        axes[1].plot(group["split"], group["median_rank"], marker="o", label=modality)
    axes[0].set(title="Pilot semantic retrieval", ylabel="Recall@5", ylim=(0, 1))
    axes[1].set(title="Pilot semantic retrieval", ylabel="Median rank")
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(output_dir / "figures/retrieval_summary.png", dpi=180)
    plt.close(figure)

    summary = {
        "status": "complete", "scope": "pilot_flat_machine_preannotation_baseline",
        "annotation_count": len(annotations), "seed": seed,
        "elapsed_seconds": time.time() - started,
        "inputs": {"dataset_root": str(dataset_root), "alignment_csv": str(alignment_csv),
                   "annotations_jsonl": str(annotations_jsonl)},
        "limitations": [
            "Targets are machine preannotations, not human-adjudicated ground truth.",
            "This predicts a flat text vector, not the final time-varying SECI graph.",
            "The 200-clip pilot gives high-variance estimates and is not a paper result.",
        ],
        "metrics": metrics,
    }
    (output_dir / "reports/summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Flat SECI pilot baseline", "",
             "This is an end-to-end engineering baseline over 200 machine-preannotated clips.",
             "It is not a final SECI graph result or human ground truth.", "", "## Metrics", "",
             _markdown_table(metrics_frame), "", "## Sample counts", "",
             _markdown_table(sample_counts), "", "## Limitations", ""]
    lines.extend(f"- {item}" for item in summary["limitations"])
    (output_dir / "reports/README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the flat 200-clip SECI pilot baseline")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--alignment-csv", type=Path, required=True)
    parser.add_argument("--annotations-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261118)
    arguments = parser.parse_args(argv)
    run_baseline(arguments.dataset_root.resolve(), arguments.alignment_csv.resolve(),
                 arguments.annotations_jsonl.resolve(), arguments.output_dir.resolve(), arguments.seed)
    print(arguments.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
