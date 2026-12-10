"""Evaluate frozen graph predictions on the original SECI held-out reference."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HEADS = ('presence', 'speech', 'affect', 'relation')

def softmax(x):
    ex = np.exp(x - x.max(-1, keepdims=True))
    return ex / ex.sum(-1, keepdims=True)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def logits_to_calls(file, cuts, test_rows):
    with np.load(file, allow_pickle=False) as z:
        assert list(zip(z['subject'].astype(str), z['clip'].astype(str))) == [(r['subject'],r['clip']) for r in test_rows]
        p = sigmoid(z['presence']) >= cuts['presence']
        aff = softmax(z['affect']) >= np.asarray(cuts['affect'])
        speech = sigmoid(z['speech']) >= cuts['speech']
        rel = sigmoid(z['edge'])[..., None] * softmax(z['relation']) >= np.asarray(cuts['relation'])
        rel &= (p[:,:,None,:] & p[:,None,:,:])[...,None]
        if 'relation_calls' in z:
            np.testing.assert_array_equal(z['relation_calls'],rel)
        return dict(presence=p, affect=aff, speech=speech, relation=rel)


def test_shifts(rows):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[(r['subject'],r['episode'])].append(i)
    groups = [np.asarray(sorted(group,key=lambda i:rows[i]['clip'])) for group in groups.values()]
    assert len(groups)==6 and all(len(group)==270 for group in groups)
    rng = np.random.default_rng(20261130)
    orders = [np.arange(len(rows))]
    for _ in range(100):
        perm=np.arange(len(rows))
        for group in groups:
            perm[group] = np.roll(group, int(rng.integers(4, len(group)-3)))
        orders.append(perm)
    return orders


def f1(y, x):
    den = y.sum(axis=0)+x.sum(axis=0)
    tp = (y & x).sum(axis=0)
    per = np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den>0)
    return per, float(2*tp.sum()/max(1,den.sum()))


def score(calls, truth, orders):
    p, speech = truth['presence'],truth['speech']
    aff_rows,act,ta = np.nonzero(truth['affect_mask'])
    pair = p[:,:,None,:] & p[:,None,:,:] & ~np.eye(6,dtype=bool)[None,:,:,None]
    rel_rows,a,b,tr = np.nonzero(pair)
    yrel = truth['relation'][rel_rows,a,b,tr]
    yaff = truth['affect'][aff_rows,act,ta]
    assert len(yrel)==21264 and yrel[:,0].sum()==612
    out=[]
    for order in orders:
        presence = calls['presence'][order]
        union=(p|presence).sum(-1); inter=(p&presence).sum(-1)
        ra,rm=f1(yrel,calls['relation'][order[rel_rows],a,b,tr])
        fa,_=f1(yaff,calls['affect'][order[aff_rows],act,ta])
        out.append(dict(presence_f1=f1(p.ravel(),presence.ravel())[1],
                        temporal_iou=float((inter[union>0]/union[union>0]).mean()),
                        speech_f1=f1(speech.ravel(),calls['speech'][order].ravel())[1],
                        affect_macro=float(fa.mean()),relation_macro=float(ra.mean()),
                        relation_micro=rm,attention_f1=float(ra[0]),communication_f1=float(ra[1])))
    return out


def signal_free(archive, train, test, truth, cuts):
    p=archive['presence'][train].astype(bool)
    pair=p[:,:,None,:]&p[:,None,:,:]&~np.eye(6,dtype=bool)[None,:,:,None]
    rel=archive['relation'][train].sum(0)/np.maximum(pair.sum(0)[...,None],1)
    aff=archive['affect'][train].sum(0)/np.maximum(archive['affect_mask'][train].sum(0)[...,None],1)
    # The archived predictor clips 0 or 1 and publishes calibrated thresholds.
    pp=p.mean(0)>=cuts['presence']
    rel=(rel>=np.asarray(cuts['relation'])) & (pp[:,None,:]&pp[None,:,:])[...,None]
    x=dict(presence=pp, affect=aff>=np.asarray(cuts['affect']), relation=rel,
           speech=archive['speech'][train].mean(0)>=cuts['speech'])
    pred={k:np.broadcast_to(v,(int(test.sum()),*v.shape)) for k,v in x.items()}
    v=score(pred,truth,[np.arange(test.sum())])[0]
    return dict(matched=v,exchanged=v,per_shift=None)


def main():
    p = argparse.ArgumentParser(description='Score a controlled refit or empirical prior on the held-out graph targets.')
    p.add_argument('--data', type=Path, required=True, help='Prepared rows.csv and targets.npz')
    p.add_argument('--out', type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--run', type=Path, help='Run folder with predictions.npz and selection.json')
    group.add_argument('--prior', action='store_true')
    a = p.parse_args()
    with (a.data/'rows.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    test = np.array([r['split'] == 'test' for r in rows])
    train = np.array([r['split'] == 'train' for r in rows])
    test_rows = [r for r in rows if r['split'] == 'test']
    with np.load(a.data/'targets.npz', allow_pickle=False) as targets:
        truth = {key:targets[key][test].astype(bool) for key in (*HEADS, 'affect_mask')}
        if a.prior:
            archive = Path(__file__).resolve().parents[1]/'relation-scoring'/'relation-candidate-sets.json'
            cuts = json.loads(archive.read_text())['prior_thresholds']
            result = signal_free(targets, train, test, truth, cuts)
        else:
            cuts = json.loads((a.run/'selection.json').read_text())['thresholds']
            calls = logits_to_calls(a.run/'predictions.npz', cuts, test_rows)
            scores = score(calls, truth, test_shifts(test_rows))
            result = dict(matched=scores[0], exchanged={k:float(np.mean([v[k] for v in scores[1:]])) for k in scores[0]}, per_shift=scores[1:])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
