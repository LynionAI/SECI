"""Define visually near and far within-episode graph pairs before opening predictions."""

import json
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def label_fields(graph):
    affect = {a["label"] for person in graph["characters"] for a in person["affect"]}
    relation = {r["type"] for r in graph["relations"]}
    speech = set()
    for segment in graph["speech_segments"]:
        speech.update(range(*segment["span"]))
    return {
        "people": len(graph["characters"]),
        "speech_bins": sorted(speech),
        "affect": sorted(affect),
        "relation": sorted(relation),
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/seci"), help="Downloaded SECI dataset directory")
    p.add_argument("--dino", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    graph_file = args.root / "graphs/revised.jsonl"
    episode_file = BENCHMARKS / "relation-scoring/test-episodes.json"
    exclusion_file = BENCHMARKS / "hard-pairs/exclusions.json"
    assert (
        sha256(graph_file.read_bytes()).hexdigest()
        == "1a7476e6bded73d71278df0cbf82dff0c06e0809b11dc0a826748f9832e16022"
    )
    episodes = json.loads(episode_file.read_text())
    excluded = json.loads(exclusion_file.read_text())
    graphs = {}
    for line in graph_file.open():
        row = json.loads(line)
        if row["clip_id"] in episodes:
            assert row["split"] == "test"
            graphs[row["clip_id"]] = label_fields(row["graph"])
    assert len(graphs) == len(episodes) == 810
    visual = np.load(args.dino)
    assert visual.shape == (8100, 768) and np.allclose(
        np.linalg.norm(visual, axis=1), 1, atol=1e-5
    )
    # Within the existing narrative window, blocks 6 through 16 each span one minute.
    blocks = defaultdict(list)
    for clip, graph in graphs.items():
        if clip not in excluded and graph["people"] >= 2:
            assert 90 <= int(clip) % 270 < 255
            blocks[(episodes[clip], (int(clip) % 270) // 15)].append(clip)
    candidates = defaultdict(list)
    for (episode, block), clips in sorted(blocks.items()):
        for a, b in combinations(sorted(clips), 2):
            if int(b) - int(a) < 2:
                continue
            x, y = graphs[a], graphs[b]
            if x["people"] != y["people"] or x["speech_bins"] != y["speech_bins"]:
                continue
            for task, held in [("relation", "affect"), ("affect", "relation")]:
                u, v = set(x[task]), set(y[task])
                if not u or not v or u == v or x[held] != y[held]:
                    continue
                if task == "affect" and (u | v) & {
                    "other",
                    "not_observable",
                    "uncertain",
                }:
                    continue
                candidates[task, episode].append(
                    {
                        "a": a,
                        "b": b,
                        "episode": episode,
                        "minute": block,
                        "task": task,
                        "people": x["people"],
                        "speech_bins": x["speech_bins"],
                        "held_field": x[held],
                        "labels_a": sorted(u),
                        "labels_b": sorted(v),
                        "dino": float(np.dot(visual[int(a)], visual[int(b)])),
                    }
                )
    selected = []
    cutoffs = {}
    for (task, episode), rows in sorted(candidates.items()):
        lower, upper = np.quantile([row["dino"] for row in rows], [0.25, 0.75])
        cutoffs[task + ":" + episode] = {
            "eligible_pairs": len(rows),
            "q25": lower,
            "q75": upper,
        }
        for difficulty in ("near", "far"):
            pool = [
                r
                for r in rows
                if (r["dino"] >= upper if difficulty == "near" else r["dino"] <= lower)
            ]
            order = sorted(
                pool,
                key=lambda r: (
                    (-1 if difficulty == "near" else 1) * r["dino"],
                    r["a"],
                    r["b"],
                ),
            )
            seen = set()
            for row in order:
                if row["a"] in seen or row["b"] in seen:
                    continue
                seen.update([row["a"], row["b"]])
                selected.append(dict(row, difficulty=difficulty))
    result = {
        "protocol": "Corrected graph v2 test labels, project narrative filter, >=2 annotated people, same episode and minute, >=8s onset separation. Exact match on actor count and five-bin speech mask. Change affect class set holding relation class set equal or change nonempty relation class set holding affect class set equal. Affect contrasts exclude other, uncertain and not_observable. Near/far = upper/lower quartile of eligible five-frame mean DINOv2 CLS cosine by task and episode. Greedy clip-disjoint matching per task, distance and episode in similarity order, ties by clip IDs. No neural data used in selection.",
        "inputs": {
            name: sha256(p.read_bytes()).hexdigest()
            for name, p in [
                (graph_file.name, graph_file),
                (exclusion_file.name, exclusion_file),
                (episode_file.name, episode_file),
                ("dino-matrix.npy", args.dino),
            ]
        },
        "test_clips": len(graphs),
        "narrative_visible": len(set(graphs) - set(excluded)),
        "narrative_two_or_more": sum(map(len, blocks.values())),
        "cutoffs": cutoffs,
        "pairs": selected,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for task in ["affect", "relation"]:
        for difficulty in ["near", "far"]:
            rows = [
                r
                for r in selected
                if r["task"] == task and r["difficulty"] == difficulty
            ]
            print(
                task,
                difficulty,
                len(rows),
                round(np.median([r["dino"] for r in rows]), 4),
            )


if __name__ == "__main__":
    main()
