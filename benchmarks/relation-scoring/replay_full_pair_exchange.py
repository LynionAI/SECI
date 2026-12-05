"""Replay within-viewer, within-episode circular shifts on all directed nonself candidates."""
from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np


def replay(path, episode_map):
    episodes = json.loads(episode_map.read_bytes())
    with np.load(path) as data:
        ids, subjects = data['clip'].tolist(), data['subject'].tolist()
        groups = defaultdict(list)
        for i, (s,c) in enumerate(zip(subjects,ids)):
            groups[s,episodes[c]].append(i)
        assert len(groups) == 6 and all(len(indices)==270 for indices in groups.values())
        g = [np.array(sorted(ix,key=lambda j:ids[j])) for ix in groups.values()]
        rng=np.random.default_rng(20261130)
        shifts = [np.arange(len(ids))]
        for _ in range(100):
            ix = np.arange(len(ids))
            for members in g:
                ix[members] = np.roll(members,int(rng.integers(4, len(members)-3)))
            assert all(abs(int(ids[i])-int(ids[j]))>=4 for i,j in enumerate(ix))
            shifts.append(ix)
        truth=data['truth']
        gold_indices=np.nonzero(truth)
        obs, src, dst, bins, label = gold_indices
        k=truth.shape[-1]
        pos=np.bincount(label,minlength=k)
        assert (src!=dst).all() and pos.sum()==8932
        result={}
        for name in sorted(n for n in data.files if n.startswith('fusion_') or n=='prior_calls'):
            called=data[name].copy()
            for i in range(called.shape[1]):
                called[:,i,i] = False
            denom = called.sum(axis=(0,1,2,3)) + pos
            per_shift=[]
            for perm in shifts:
                hit=called[perm[obs],src,dst,bins,label]
                tp=np.bincount(label[hit],minlength=k)
                per_class=np.divide(2*tp,denom,out=np.zeros(k),where=denom>0)
                per_shift.append([per_class.mean(),2*tp.sum()/denom.sum(),per_class[data['labels'].tolist().index('attention')]])
            matched=np.array(per_shift[0]); exchange=np.mean(per_shift[1:],axis=0)
            result[name]={'matched':matched.tolist(),'exchanged':exchange.tolist(),'matched_minus_exchanged':(matched-exchange).tolist()}
        assert np.allclose(result['prior_calls']['matched_minus_exchanged'],0)
        print(json.dumps({'metrics':['relation_macro_f1','relation_micro_f1','attention_f1'],'per_model':result},indent=2))

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('decisions',type=Path);p.add_argument('episodes',type=Path)
    args=p.parse_args();replay(args.decisions,args.episodes)
