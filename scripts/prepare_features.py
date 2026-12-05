"""Build the EEG and temporal fMRI feature caches from CineBrain and the SECI manifest."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from seci_data.flat_baseline import (
    _member_index, _read_npy, eeg_window_features, fmri_temporal_window_features,
    normalize_eeg_array,
)

ARCHIVES = {"eeg": "EEG_preprocessed_data.tar", "fmri": "fMRI_preprocessed_data.tar"}
WIDTHS = {"eeg": 5 * 7 * 69, "fmri": 5 * 18946}
RANGES = Path(__file__).resolve().parents[1] / "configs" / "modality-ranges.json"


def select_rows(manifest, ranges):
    eligible = {
        (subject, clip) for subject, intervals in ranges.items()
        for first, last in intervals for clip in range(first, last + 1)
    }
    selected = {}
    for row in manifest:
        key = row["subject"], int(row["video_id"])
        if key not in eligible:
            continue
        if key in selected:
            raise ValueError(f"Duplicate observation {key}")
        selected[key] = row
    if selected.keys() != eligible:
        raise ValueError(f"Missing eligible observations: {len(eligible - selected.keys())}")
    return [selected[key] for key in sorted(selected)]


def build(modality, rows, cinebrain, stage):
    scratch = stage / "working.npy"
    features = np.lib.format.open_memmap(scratch, mode="w+", dtype=np.float32,
                                         shape=(len(rows), WIDTHS[modality]))
    metadata = []
    for subject, group in itertools.groupby(rows, key=lambda row: row["subject"]):
        with tarfile.open(cinebrain / subject / ARCHIVES[modality], "r:") as archive:
            members = _member_index(archive)
            for row in group:
                first, last = int(row["brain_start_index"]), int(row["brain_end_index"])
                if last - first != 4:
                    raise ValueError(f"Invalid five-bin interval for {subject}/{row['video_id']}")
                data = [_read_npy(archive, members[i]) for i in range(first, last + 1)]
                if modality == "eeg":
                    feature = eeg_window_features(np.stack([normalize_eeg_array(v) for v in data]))
                else:
                    feature = fmri_temporal_window_features(np.stack(data))
                features[len(metadata)] = feature
                metadata.append(dict(subject=subject, video_id=row["video_id"].zfill(6),
                                     split=row["seci_episode_split_v1"],
                                     season=int(row["season"]), episode=int(row["episode"])))
        print(f"{modality}: finished {subject} ({len(metadata)}/{len(rows)})", flush=True)
    features.flush()
    np.savez(stage / f"{modality}_features.npz", features=features, metadata_json=json.dumps(metadata))
    del features
    scratch.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cinebrain", type=Path, required=True, help="Folder containing sub-*/")
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.observations.open(newline="") as stream:
        manifest = list(csv.DictReader(stream))
    ranges = json.loads(RANGES.read_text())
    selections = {m: select_rows(manifest, ranges[m]) for m in ARCHIVES}
    paired = {(r["subject"], r["video_id"]) for r in manifest if r["used_for_paired_model"] == "1"}
    modalities = [{(r["subject"], r["video_id"]) for r in selected} for selected in selections.values()]
    if set.intersection(*modalities) != paired:
        raise ValueError("Released paired eligibility disagrees with the unimodal training manifests")
    with TemporaryDirectory(dir=args.output.parent, prefix=".seci-cache-") as temporary:
        stage = Path(temporary) / "features"
        stage.mkdir()
        for modality, rows in selections.items():
            build(modality, rows, args.cinebrain, stage)
        if args.output.exists():
            raise FileExistsError(args.output)
        os.rename(stage, args.output)


if __name__ == "__main__":
    main()
