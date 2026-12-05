"""Score fixed graph pairs with frozen class heads, independent of actor identities across clips."""

import gzip
import json
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
from scipy.special import expit, logit, softmax
from sklearn.feature_extraction.text import TfidfVectorizer

from seci_data.graph_gpu_model import (
    AFFECT_LABELS,
    RELATION_TYPES,
    graph_text,
    load_graph_reference,
)


def compress(path, out):
    """Pool probabilities over eligible slots/time using only neural outputs at inference."""
    with np.load(path, allow_pickle=False) as z:
        p = expit(z["presence"].astype(np.float64))
        affect = (softmax(z["affect"].astype(np.float64), axis=-1) * p[..., None]).max(
            axis=(1, 2)
        )
        edge = expit(z["edge"].astype(np.float64)) * p[:, :, None, :] * p[:, None, :, :]
        idx = np.arange(p.shape[1])
        edge[:, idx, idx] = 0
        relation = (
            softmax(z["relation"].astype(np.float64), axis=-1) * edge[..., None]
        ).max(axis=(1, 2, 3))
        np.savez_compressed(
            out,
            clip=z["clip"],
            subject=z["subject"],
            affect=affect,
            relation=relation,
            semantic=z["semantic"],
            input_sha256=sha256(path.read_bytes()).hexdigest(),
        )


def credit(margins):
    return (margins > 1e-12).astype(float) + 0.5 * (abs(margins) <= 1e-12)


def description_vectors(root, mode):
    table = root / "graphs"
    old, _ = load_graph_reference(
        table / "original.jsonl", expected_release="v1"
    )
    new, _ = load_graph_reference(
        table / "revised.jsonl", expected_release="v2"
    )
    train = json.loads(
        gzip.decompress(
            (BENCHMARKS / "relation-scoring/paired-split.json.gz").read_bytes()
        )
    )["vocabulary_training_ids"]
    if mode == "eeg":
        unavailable = json.loads(
            (BENCHMARKS / "hard-pairs/exclusions.json").read_text()
        )
        train = [c for c in train if unavailable.get(c) != "missing annotation"]
    expected = json.loads((BENCHMARKS / "hard-pairs/training-hashes.json").read_bytes())[mode]
    assert sha256("\n".join(train).encode()).hexdigest() == expected
    candidates = sorted(
        json.loads(
            (BENCHMARKS / "relation-scoring/test-episodes.json").read_text()
        )
    )
    enc = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=2,
        max_features=512,
        sublinear_tf=True,
        norm="l2",
    )
    enc.fit([graph_text(old[c]) for c in train])
    vs = enc.transform([graph_text(new[c]) for c in candidates]).toarray()
    return dict(zip(candidates, vs))


def evaluate(rows, z, descriptions):
    clips = np.array([str(c).zfill(6) for c in z["clip"]])
    subs = z["subject"].astype(str)
    by_key = {(s, c): i for i, (s, c) in enumerate(zip(subs, clips))}
    assert len(by_key) == len(subs) == 1620 and len(set(clips)) == 810
    # Use all 270 test clips for the episode/participant recording-exchange null.
    # ID order follows the sequential CineBrain clip index within each episode.
    grp = defaultdict(list)
    for i, (s, c) in enumerate(zip(subs, clips)):
        grp[(s, int(c) // 270)].append(i)
    assert sorted(map(len, grp.values())) == [270] * 6
    rng = np.random.default_rng(20261201)
    permutations = np.tile(np.arange(len(clips)), (101, 1))
    for k in range(1, 101):
        for key in sorted(grp):
            members = np.array(sorted(grp[key], key=lambda i: clips[i]))
            permutations[k, members] = np.roll(
                members, rng.integers(4, len(members) - 3)
            )
    lookup = {k: set(subs[clips == k]) for k in set(clips)}
    out = []
    for task, vocab in [("affect", AFFECT_LABELS), ("relation", RELATION_TYPES)]:
        # Binary log likelihood, up to a term common to both candidate label sets.
        if descriptions is None:
            score = logit(np.clip(z[task], 1e-9, 1 - 1e-9))
            assert score.shape == (len(clips), len(vocab)) and np.isfinite(score).all()
        else:
            score = z["semantic"]
        for i, row in enumerate(rows):
            if row["task"] != task:
                continue
            x, y = row["a"], row["b"]
            delta = np.array(
                [
                    float(c in row["labels_a"]) - float(c in row["labels_b"])
                    for c in vocab
                ]
            )
            assert np.any(delta) and lookup[x] and lookup[x] == lookup[y]
            if descriptions is not None:
                delta = descriptions[x] - descriptions[y]
                assert np.any(delta)
            for sub in sorted(lookup[x]):
                a = score[permutations[:, by_key[sub, x]]] @ delta
                b = score[permutations[:, by_key[sub, y]]] @ delta
                query = (credit(a) + credit(-b)) / 2
                joint = credit(a - b)
                same_preference = ((a > 1e-12) & (b > 1e-12)) | (
                    (a < -1e-12) & (b < -1e-12)
                )
                out.append((i, sub, query, joint, same_preference))
    return out


def block_ci(rows, field, seed=1201):
    # Sample contiguous one-minute blocks within each fixed episode. Every pair,
    # viewer and training seed belonging to a sampled block moves together.
    by_ep = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_ep[r["episode"]][r["minute"]].append(r[field])
    rng = np.random.default_rng(seed)
    numerator, denominator = np.zeros(5000), np.zeros(5000)
    for blocks in by_ep.values():
        units = [blocks[b] for b in sorted(blocks)]
        n = len(units)
        idx = rng.integers(0, n, (5000, n))
        numerator += np.array(list(map(np.sum, units)))[idx].sum(1)
        denominator += np.array(list(map(len, units)))[idx].sum(1)
    return np.quantile(numerator / denominator, [0.025, 0.975]).tolist()


def score_files(pairfile, folder, outdir, root, readout):
    protocol = json.loads(pairfile.read_text())
    pairs = protocol["pairs"]
    results, per_pair = [], []
    for mode in ["eeg", "fmri", "fusion"]:
        descriptions = (
            description_vectors(root, mode) if readout == "description" else None
        )
        payloads = []
        for seed in [20261121, 20261122, 20261123]:
            fname = folder / f"social-{mode}-{seed}.npz"
            with np.load(fname, allow_pickle=False) as z:
                payloads.append(evaluate(pairs, z, descriptions))
        assert all(
            [(a, b) for a, b, *_ in payloads[0]] == [(a, b) for a, b, *_ in p]
            for p in payloads[1:]
        )
        for task in ["affect", "relation"]:
            for difficulty in ["near", "far"]:
                ids = [
                    i
                    for i, p in enumerate(pairs)
                    if p["task"] == task and p["difficulty"] == difficulty
                ]
                i_set = set(ids)
                selected = [j for j, (i, *_) in enumerate(payloads[0]) if i in i_set]
                seed_summary = []
                for p in payloads:
                    viewers_by_pair = defaultdict(list)
                    for j in selected:
                        pair_id, _, query, joint, _ = p[j]
                        viewers_by_pair[pair_id].append([query[0], joint[0]])
                    scores = np.mean(
                        [np.mean(viewers_by_pair[i], axis=0) for i in ids], axis=0
                    )
                    seed_summary.append(
                        {"query": float(scores[0]), "joint": float(scores[1])}
                    )
                per_sub = defaultdict(list)
                grouped = defaultdict(list)
                for j in selected:
                    i, sub, *_ = payloads[0][j]
                    q = np.mean([p[j][2] for p in payloads], axis=0)
                    joint = np.mean([p[j][3] for p in payloads], axis=0)
                    same = np.mean([p[j][4] for p in payloads], axis=0)
                    grouped[i].append((q, joint, same))
                    per_sub[sub].append(q[0])
                rr = []
                shifts = []
                for i in ids:
                    q, joint, same = np.mean(grouped[i], axis=0)
                    row = {
                        k: pairs[i][k]
                        for k in ["episode", "minute", "a", "b", "task", "difficulty"]
                    }
                    row.update(
                        mode=mode,
                        same_preference=float(same[0]),
                        query=float(q[0]),
                        shifted=float(q[1:].mean()),
                        delta=float(q[0] - q[1:].mean()),
                        joint=float(joint[0]),
                        joint_shifted=float(joint[1:].mean()),
                        joint_delta=float(joint[0] - joint[1:].mean()),
                    )
                    shifts.append(q[1:])
                    per_pair.append(row)
                    rr.append(row)

                def avg(key, lst):
                    return float(np.mean([r[key] for r in lst]))

                true = avg("query", rr)
                null = np.mean(shifts, axis=0)
                results.append(
                    {
                        "mode": mode,
                        "task": task,
                        "difficulty": difficulty,
                        "pairs": len(rr),
                        "queries_per_seed": 2 * len(selected),
                        "minute_blocks": len({(r["episode"], r["minute"]) for r in rr}),
                        "dino_median": float(
                            np.median([pairs[i]["dino"] for i in ids])
                        ),
                        "query": true,
                        "query_ci": block_ci(rr, "query"),
                        "same_preference": avg("same_preference", rr),
                        "shifted": avg("shifted", rr),
                        "delta": avg("delta", rr),
                        "delta_ci": block_ci(rr, "delta"),
                        "joint": avg("joint", rr),
                        "joint_ci": block_ci(rr, "joint"),
                        "joint_shifted": avg("joint_shifted", rr),
                        "joint_delta_ci": block_ci(rr, "joint_delta"),
                        "per_seed_ascending": seed_summary,
                        "by_episode": {
                            ep: {
                                "pairs": len(loc),
                                "query": avg("query", loc),
                                "shifted": avg("shifted", loc),
                                "joint": avg("joint", loc),
                            }
                            for ep in sorted({r["episode"] for r in rr})
                            if (loc := [r for r in rr if r["episode"] == ep])
                        },
                        "by_subject": {
                            s: {"query": float(np.mean(q)), "pairs": len(q)}
                            for s, q in per_sub.items()
                        },
                        "aligned_vs_shifts_one_sided_p": (
                            1 + int(np.sum(null >= true - 1e-12))
                        )
                        / 101,
                    }
                )
    outdir.mkdir(exist_ok=True, parents=True)
    report = {
        "pair_sha256": sha256(pairfile.read_bytes()).hexdigest(),
        "scoring": "Clip-level class presence scored from each saved neural graph head. Gate affect softmax by sigmoid actor presence; gate relation softmax by sigmoid edge and both endpoint presence probabilities. Take the maximum over predicted times and actors (ordered nonself pairs for relations), then rank the two candidate sets by summed Bernoulli class log likelihood. Direction, identity, scene, transcript and onset do not enter candidate scores. Single-query accuracy averaged over both directions, viewers, three training seeds, then pairs. Joint assignment checks the sign of the paired difference of margins. Ties receive half credit. A recording-independent predictor earns exactly 50% for each balanced pair on both metrics. The exchange null independently rolls each of six viewer/episode streams 100 times by 4 to 266 clips. Averaged over shifts before aligned-minus-exchanged CI. Stratified 5000-draw one-minute-block percentile CIs condition on the three sampled episodes. Each viewer and seed for a clip travels with the clip. Near/far pairs may overlap across conditions. All comparisons descriptive, no multiplicity adjustment.",
        "seeds": [20261121, 20261122, 20261123],
        "baseline_fixed_prior": 0.5,
        "chance": 0.5,
        "rows": results,
    }
    report["readout"] = readout
    if readout == "description":
        report["scoring"] = (
            "Frozen 512-dimensional graph-text projection ranks the two full corrected graph descriptions by cosine. TF-IDF basis fitted to original-release training descriptions; exact archived training-ID fingerprint verified per mode. The descriptions include scene, people, affect, transcript and relation evidence. Single-query accuracy"
            + report["scoring"].split("Single-query accuracy")[1]
        )
    (outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (outdir / "pair-outcomes.json").write_text(json.dumps(per_pair, indent=2) + "\n")
    for r in results:
        print(
            r["mode"],
            r["task"],
            r["difficulty"],
            r["pairs"],
            r["query"],
            r["shifted"],
            r["delta_ci"],
            r["joint"],
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("compress")
    p.add_argument("prediction", type=Path)
    p.add_argument("output", type=Path)
    p = sub.add_parser("score")
    p.add_argument("pairs", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("--readout", choices=["heads", "description"], default="heads")
    p.add_argument("--root", type=Path, default=Path("data/seci"), help="Downloaded SECI dataset directory")
    p.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "compress":
        compress(args.prediction, args.output)
    else:
        score_files(args.pairs, args.features, args.output, args.root, args.readout)
