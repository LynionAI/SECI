"""Train a fixed stimulus-side reference on the same class-set decision as the frozen neural heads."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
from benchmark_hardneg_pairs import label_fields
from benchmark_hardneg_score import AFFECT_LABELS, RELATION_TYPES, block_ci, credit
from sklearn.linear_model import LogisticRegression


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--dino", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("data/seci"), help="Downloaded SECI dataset directory")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    folder = BENCHMARKS / "hard-pairs"
    pairs = json.loads((folder / "pairs.json").read_text())
    d = np.load(args.dino)
    assert sha256(args.dino.read_bytes()).hexdigest() in pairs["inputs"].values()
    graphs = {}
    for line in (
        args.root / "graphs/revised.jsonl"
    ).open():
        row = json.loads(line)
        graphs[row["clip_id"]] = (row["split"], label_fields(row["graph"]))
    excluded = json.loads(
        (BENCHMARKS / "hard-pairs/exclusions.json").read_text()
    )
    test = sorted(c for c, (split, _) in graphs.items() if split == "test")
    assert len(test) == 810
    lookup = {s: i for i, s in enumerate(test)}
    result = []
    details = []
    train_manifest = {}
    for task, labels in [("affect", AFFECT_LABELS), ("relation", RELATION_TYPES)]:
        train = [
            c
            for c, (split, g) in sorted(graphs.items())
            if split == "train" and c not in excluded and g["people"] >= 2 and g[task]
        ]
        if task == "affect":
            train = [
                c
                for c in train
                if not set(graphs[c][1][task])
                & {"other", "not_observable", "uncertain"}
            ]
        assert not set(train) & set(test)
        X = d[np.asarray(train, dtype=int)]
        y = np.array(
            [[l in graphs[c][1][task] for l in labels] for c in train], dtype=np.int64
        )
        features = []
        for target in y.T:
            if len(np.unique(target)) == 1:
                counts = np.bincount(target, minlength=2) + 0.5
                features.append(np.full(len(test), np.log(counts[1] / counts[0])))
                continue
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, tol=1e-6)
            clf.fit(X, target)
            assert clf.n_iter_[0] < 500
            features.append(clf.decision_function(d[np.asarray(test, dtype=int)]))
        scores = np.array(features).T
        train_manifest[task] = {
            "train_count": len(train),
            "train_id_hash": sha256("\n".join(train).encode()).hexdigest(),
            "train_class_support": dict(zip(labels, map(int, y.sum(axis=0)))),
        }
        for group in ["near", "far"]:
            rows = []
            for r in pairs["pairs"]:
                if (r["task"], r["difficulty"]) != (task, group):
                    continue
                delta = np.array(
                    [int(l in r["labels_a"]) - int(l in r["labels_b"]) for l in labels]
                )
                a = scores[lookup[r["a"]]] @ delta
                b = scores[lookup[r["b"]]] @ delta
                row = {
                    k: r[k]
                    for k in ["a", "b", "task", "difficulty", "minute", "episode"]
                }
                row.update(
                    same_preference=bool(
                        (a > 1e-12 and b > 1e-12) or (a < -1e-12 and b < -1e-12)
                    ),
                    query=float((credit(a) + credit(-b)) / 2),
                    joint=float(credit(a - b)),
                )
                rows.append(row)
                details.append(row)
            samples = {
                key: float(np.mean([r[key] for r in rows]))
                for key in ["query", "joint", "same_preference"]
            }
            result.append(
                dict(
                    task=task,
                    difficulty=group,
                    pairs=len(rows),
                    **samples,
                    query_ci=block_ci(rows, "query"),
                    joint_ci=block_ci(rows, "joint"),
                    by_episode={
                        ep: float(
                            np.mean([r["query"] for r in rows if r["episode"] == ep])
                        )
                        for ep in sorted({r["episode"] for r in rows})
                    },
                )
            )
    args.out.write_text(
        json.dumps(
            {
                "method": "DINOv2-base five-frame mean normalized source CLS. Each task fits independent unweighted one-vs-rest logistic regressions on unit vectors from strictly training episodes only, matching the narrative and >=2-person filters and nonempty field eligibility. Fixed L2 C=1, no model selection, no test labels during fitting. All-zero training labels receive a constant Jeffreys-smoothed intercept. Predictions use the same class-set Bernoulli log-odds decision rule as the neural structured heads. Same visual representation used to select stimulus pairs, so this is a controlled stimulus reference, not a human reliability test or independent judge.",
                "pair_sha256": sha256((folder / "pairs.json").read_bytes()).hexdigest(),
                "training": train_manifest,
                "rows": result,
                "pair_outcomes": details,
            },
            indent=2,
        )
        + "\n"
    )
    for r in result:
        print(
            r["task"],
            r["difficulty"],
            r["pairs"],
            r["query"],
            r["query_ci"],
            r["joint"],
            r["joint_ci"],
        )


if __name__ == "__main__":
    main()
