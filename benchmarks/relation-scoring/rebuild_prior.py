"""Fit the relation-frequency baseline using the v1 graphs in Online Resource 1."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path[:0] = [str(BASE / 'src'), str(BASE / 'scripts')]
from evaluate_seci_graph_baselines import constant_outputs
from seci_data.graph_gpu_model import build_graph_arrays, load_graph_reference, tune_thresholds


def main(graph_file):
    graphs, _ = load_graph_reference(graph_file, 'v1')
    ids = sorted(graphs)
    arrays = build_graph_arrays(graphs, np.zeros((len(ids), 1), dtype=np.float32), ids)
    lookup = arrays.pop('index_by_id')
    with gzip.open(HERE / 'paired-split.json.gz', 'rt') as src:
        rows = json.load(src)['paired']
    splits = {}
    for part, size in [('train', 12952), ('validation', 1620), ('test', 1620)]:
        selected = [lookup[clip] for _, clip, split in rows if split == part]
        assert len(selected) == size
        splits[part] = {key: value[selected] for key, value in arrays.items()}
    training = splits['train']
    thresholds = tune_thresholds(constant_outputs(training, 1620), splits['validation'])
    expected = json.loads((HERE / 'relation-candidate-sets.json').read_bytes())
    assert thresholds == expected['prior_thresholds']
    logits = constant_outputs(training, 1620)
    presence = 1 / (1 + np.exp(-logits['presence'])) >= thresholds['presence']
    calls = 1 / (1 + np.exp(-logits['relation'])) >= thresholds['relation']
    calls &= (presence[:, :, None, :] & presence[:, None, :, :])[..., None]
    with np.load(HERE / 'relation-scoring-decisions.npz', allow_pickle=False) as released:
        test_rows = [(s, c) for s, c, split in rows if split == 'test']
        assert list(zip(released['subject'].tolist(),released['clip'].tolist())) == test_rows
        assert np.array_equal(released['truth'], splits['test']['relation'].astype(bool))
        assert np.array_equal(released['prior_calls'], calls)
    print('Rebuilt the training-frequency baseline on 12,952 training observations.')
    print('All validation thresholds and 1,620 held-out predictions match the released decisions.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graphs', type=Path, help='Path to graphs/original.jsonl from Online Resource 1')
    main(parser.parse_args().graphs)
