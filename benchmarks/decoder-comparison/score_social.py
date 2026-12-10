"""Score the frozen interval-reversal trials and shared human dyad references. """
import argparse
import csv
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

def read_csv(path):
    with path.open() as data:
        return list(csv.DictReader(data))


def write_csv(path, rows):
    with path.open('w',newline='') as data:
        writer = csv.DictWriter(data, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def build_donors(keys, groups):
    # Direction: exhaustive forward circular shifts. F1: 100 locked assignments
    # using np.roll (roll's sign follows the published F1 replay script).
    offsets = np.array([0,*range(4,267)])
    exhaustive=np.empty((len(keys),len(offsets)),np.int32)
    for rows in groups.values():
        ix=np.asarray(rows)
        exhaustive[ix] = ix[(np.arange(len(ix))[:,None]+offsets)%len(ix)]
    sampled=np.tile(np.arange(len(keys)),(101,1))
    rng=np.random.default_rng(20261130)
    for p in sampled[1:]:
        for v in groups.values():
            ix=np.asarray(v)
            p[ix]=np.roll(ix,int(rng.integers(4,267)))
    return exhaustive,sampled


def score_direction(p, queries, labels, observations, exhaustive):
    by = defaultdict(list)
    @lru_cache(maxsize=None)
    def credit(a,b,lo,hi,k):
        d=p[:,a,b,lo:hi,k].mean(axis=1)-p[:,b,a,lo:hi,k].mean(axis=1)
        return (d>0).astype(float)+0.5*(d==0)
    for grp,ref,c,kind,a,b,lo,hi in queries:
        ab=credit(a,b,lo,hi,labels.index(kind))
        vals=ab[exhaustive[observations[c]]]
        v=np.array([vals[:,0].mean(), vals[:,1:].mean(), (vals[:,1:] != vals[:,:1]).mean()])
        for typ in ['all',kind]:
            by[grp,ref,typ].append((c,v))
    return by


def score_dyad(calls, out_path, queries, labels, observations, sampled):
    by=defaultdict(list)
    sufficient=defaultdict(dict)
    for grp,ref,c,kind,a,b,t,bits in queries:
        idx=sampled[:,observations[c]]
        k=labels.index(kind)
        for typ in ['all',kind]:
            both=np.stack((calls[idx,a,b,t,k],calls[idx,b,a,t,k]),axis=-1)
            counts=np.stack(((both&bits).sum((1,2)),np.full(101,sum(bits)*len(observations[c])),both.sum((1,2))),axis=-1)
            by[grp,ref,typ].append(counts)
            if typ=='attention' and grp=='r3':
                sufficient[ref][c]=counts.astype(np.int16)
    out={}
    for key,rows in by.items():
        tp,truth,called=np.stack(rows).sum(axis=0).T
        f=np.divide(2*tp,truth+called,out=np.zeros(101),where=(truth+called)>0)
        out[key]=(len(rows),float(f[0]),float(f[1:].mean()))
    ids=sorted(sufficient['machine'])
    assert len(ids)==37 and set(ids)==set(sufficient['human'])
    np.savez_compressed(out_path, clip=np.array(ids), **{ref:np.stack([d[c] for c in ids]) for ref,d in sufficient.items()})
    return out


def evaluate(p, calls, model, modality, seed, out, queries, observations, exhaustive, sampled):
    labels = queries["relation_types"]
    identity=dict(model=model,modality=modality,seed=seed)
    results=[]
    clips=[]
    for (grp,ref,typ),values in score_direction(p, queries['direction'], labels, observations, exhaustive).items():
        m,x,changed=np.mean([v for _,v in values],axis=0)
        results.append(dict(**identity,task='direction_accuracy',cohort=grp,reference=ref,relation=typ,clips=len(values),matched=m,exchanged=x,delta=m-x,choice_change=changed))
        if typ=='all':
            for c,(m,x,changed) in values:
                clips.append(dict(**identity,cohort=grp,reference=ref,clip=c,matched=m,exchanged=x,choice_change=changed))
    out.mkdir(exist_ok=True, parents=True)
    stem=f'{model}-{modality}-{seed}'
    for (grp,ref,typ),(n,m,x) in score_dyad(calls, out/f'{stem}-r3-f1.npz', queries['dyad'], labels, observations, sampled).items():
        results.append(dict(**identity,task='dyad_f1',cohort=grp,reference=ref,relation=typ,clips=n,matched=m,exchanged=x,delta=m-x,choice_change=''))
    write_csv(out/f'{stem}.csv',results)
    write_csv(out/f'{stem}-clips.csv',clips)
    return results

def main():
    p = argparse.ArgumentParser(description='Replay direction choices and shared dyad F1 on frozen machine and human query keys.')
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--queries', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--run', type=Path)
    group.add_argument('--prior', action='store_true')
    a = p.parse_args()
    queries = json.loads(a.queries.read_text())
    rows = [r for r in read_csv(a.rows) if r['split'] == 'test']
    keys = [(r['subject'],r['clip']) for r in rows]
    observations = defaultdict(list)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        observations[r['clip']].append(i)
        groups[r['subject'],r['episode']].append(i)
    assert len(set(keys)) == 1620 and len(groups) == 6
    assert all(len(g) == 270 and g == sorted(g, key=lambda i:keys[i][1]) for g in groups.values())
    exhaustive, sampled = build_donors(keys, groups)
    if a.prior:
        model, mode, seed = 'prior', 'none', 0
        prior = np.asarray(queries['direction_prior'])
        scores = np.broadcast_to(prior, (len(keys), *prior.shape))
        archive = Path(__file__).resolve().parents[1]/'relation-scoring'/'relation-scoring-decisions.npz'
        with np.load(archive, allow_pickle=False) as z:
            assert list(zip(z['subject'].tolist(), z['clip'].tolist())) == keys
            calls = z['prior_calls']
    else:
        metadata = json.loads((a.run/'selection.json').read_text())
        model, mode, seed = metadata['family'], metadata['mode'], metadata['seed']
        with np.load(a.run/'predictions.npz', allow_pickle=False) as z:
            source = list(zip(z['subject'].astype(str), np.char.zfill(z['clip'].astype(str), 6)))
            if len(source) != len(keys) or set(source) != set(keys):
                raise ValueError('Expected 1,620 unique paired held-out recordings.')
            lookup = {key:i for i,key in enumerate(source)}
            order = [lookup[key] for key in keys]
            logits = z['relation'][order].astype(np.float64)
            scores = np.exp(logits - logits.max(-1, keepdims=True))
            scores /= scores.sum(-1, keepdims=True)
            scores *= (1 / (1 + np.exp(-z['edge'][order].astype(np.float64))))[..., None]
            calls = z['relation_calls'][order]
    if scores.shape != (len(keys),6,6,5,9) or calls.shape != scores.shape:
        raise ValueError('Expected six actor slots, five bins and nine relation scores.')
    if not np.isfinite(scores).all() or not np.isin(calls,[0,1]).all():
        raise ValueError('Invalid scores or decisions.')
    evaluate(scores, calls.astype(bool), model, mode, seed, a.out, queries, observations, exhaustive, sampled)


if __name__ == '__main__':
    main()
