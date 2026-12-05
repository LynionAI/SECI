"""Replay held-out clip similarity, source identification and paired exchange tests."""
from itertools import product
import json
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent
scores = json.loads((folder / "clip-similarities.json").read_text())
clips = scores["clip_ids"]
exchange = json.loads((folder / "mismatch.json").read_text())
assert len(clips) == len(set(clips)) == 24
assert all(exchange[exchange[c]] == c and exchange[c] != c for c in clips)
pairs = [(i, clips.index(exchange[c])) for i, c in enumerate(clips) if c < exchange[c]]
assert len(pairs) == 12
for rule in ["base", "fix"]:
    paired = []
    for condition in [rule, rule + "_wrong"]:
        matrix = np.asarray(scores["matrices"][condition], dtype=float)
        assert matrix.shape == (24, 24)
        paired.append(np.diag(matrix))
        hits = (matrix.argmax(axis=1) == np.arange(len(clips))).sum()
        print(f"{condition}: mean={np.diag(matrix).mean():.5f}, top1={hits}/{len(clips)}")
    delta = paired[0] - paired[1]
    by_pair = np.array([delta[[i, j]].mean() for i, j in pairs])
    null = np.array([np.mean(np.array(signs) * by_pair)
                     for signs in product((-1, 1), repeat=len(pairs))])
    pvalue = np.mean(np.abs(null) >= abs(delta.mean()) - 1e-12)
    print(f"matched minus exchanged: {delta.mean():+.5f}, exact two-sided p={pvalue:.4f}")
