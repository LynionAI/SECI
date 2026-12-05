"""Recompute the two candidate-set scores from released frozen test decisions. Requires NumPy."""
import argparse
from pathlib import Path

import numpy as np


def evaluate(data, candidates, name):
    truth = data['truth'][candidates]
    called = data[name][candidates]
    true_positive = (truth & called).sum(axis=0)
    support = truth.sum(axis=0)
    denominator = called.sum(axis=0) + support
    class_f1 = np.divide(2 * true_positive, denominator, out=np.zeros(len(support)), where=denominator > 0)
    attention = data['labels'].tolist().index('attention')
    return np.array([class_f1.mean(), 2 * true_positive.sum() / denominator.sum(), class_f1[attention]])


def main(path):
    with np.load(path, allow_pickle=False) as data:
        truth_shape = data['truth'].shape
        presence = data['reference_presence']
        distinct = np.broadcast_to((~np.eye(presence.shape[1], dtype=bool))[None, :, :, None], truth_shape[:-1])
        copresent = distinct & presence[:, :, None, :] & presence[:, None, :, :]
        assert len(set(zip(data['clip'].tolist(), data['subject'].tolist()))) == len(presence) == 1620
        assert not data['truth'][distinct & ~copresent].any()
        print('Eligibility / system / relation macro F1 / relation micro F1 / directed-attention F1')
        seeds = sorted(n for n in data.files if n.startswith('fusion_'))
        assert len(seeds) == 3
        for label, mask in [('reference co-presence', copresent), ('all ordered nonself pairs', distinct)]:
            prior = evaluate(data, mask, 'prior_calls')
            fusion = np.mean([evaluate(data, mask, seed) for seed in seeds], axis=0)
            for system, scores in [('training frequencies', prior), ('NeuroSECI', fusion)]:
                print(label, system, *(f'{v:.5f}' for v in scores), sep=' / ')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('decisions', nargs='?', type=Path, default=Path(__file__).with_name('relation-scoring-decisions.npz'))
    main(parser.parse_args().decisions)
