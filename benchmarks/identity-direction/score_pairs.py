"""Score sealed candidate alternatives under the archived matched and reciprocal recording assignments."""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def accuracy(a,b):
    return float(a>b)+0.5*float(a==b)

def summarize(rr,rule):
    n=len(rr)
    if not n:return {'n':0}
    val=[(r['rules'][rule]['matched']['credit'],r['rules'][rule]['exchanged']['credit']) for r in rr]
    a,b=zip(*val)
    deltas=defaultdict(float)
    for r,(m,e) in zip(rr,val):
        deltas[r['pair_id']]+=m-e
    obs=abs(sum(deltas.values()))
    perm=[abs(sum(k*v for k,v in zip(signs,deltas.values()))) for signs in itertools.product((-1,1),repeat=len(deltas))]
    return dict(n=n,episodes=len({r['episode'] for r in rr}),viewers=len({r['subject_id'] for r in rr}),groups=len(deltas),
                matched=sum(a),exchanged=sum(b),gain=sum(m>e for m,e in val),loss=sum(m<e for m,e in val),
                net_pp=100*(sum(a)-sum(b))/n,exact_two_sided=sum(v>=obs for v in perm)/len(perm),
                all_pairs_matched=float(np.mean([r['rules'][rule]['matched']['all_combinations'] for r in rr])),
                all_pairs_exchanged=float(np.mean([r['rules'][rule]['exchanged']['all_combinations'] for r in rr])))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores',type=Path)
    parser.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args();root=args.directory
    assert sha(args.scores)=='873e61bf993d6cb4188d14846b043d2c6bbcb31086cd84e9565fab573b8a30da'
    locked=root/'locked-pairs.json'; assert sha(locked)==(root/'locked-pairs.sha256').read_text().split()[0]
    rows=json.loads(locked.read_text());data=np.load(args.scores)
    clips=data['clips'].astype(str).tolist(); library={d:i for i,d in enumerate(data['ids'].astype(str))}
    assert len(library)==3949 and len(rows)==len(set(clips))==24
    byid={r['clip_id']:r for r in rows}
    for r in rows:
        c=r['clip_id'];i=clips.index(c);j=int(data['swap'][i]);other=byid[clips[j]]
        assert clips[j]==r['exchange'] and other['pair_id']==r['pair_id'] and other['exchange']==c
        assert str(data['subjects'][i])==str(data['subjects'][j])==r['subject_id'] and other['episode']==r['episode']
        pair=r['selected']
        if pair is None:continue
        r['rules']={}
        for rule in ('old','new'):
            s={}
            for arm,index in [('matched',i),('exchanged',j)]:
                scores=data[rule][index]
                def value(d):return float(scores[library[d]])
                a,b=value(pair['positive']),value(pair['reverse'])
                all_pairs=[accuracy(value(pos),value(neg)) for pos in r['accepted_positive'] for neg in r['accepted_reverse']]
                assert np.isfinite([a,b]).all()
                s[arm]=dict(positive_score=a,reverse_score=b,margin=a-b,credit=accuracy(a,b),all_combinations=float(np.mean(all_pairs)))
            r['rules'][rule]=s
    scene_file=root/'scene-pairs.json'; assert sha(scene_file)==(root/'scene-pairs.sha256').read_text().split()[0]
    clean=[]
    for sc in json.loads(scene_file.read_text()):
        if not sc['selected']: continue
        original=byid[sc['clip_id']]
        r={k:original[k] for k in ('clip_id','subject_id','episode','pair_id','exchange','bin','direction')}
        r['selected']=sc['selected'];r['rules']={}
        i=clips.index(r['clip_id'])
        for rule in ('old','new'):
            r['rules'][rule]={}
            for arm,j in [('matched',i),('exchanged',int(data['swap'][i]))]:
                nn=data[rule][j]
                def pair_score(p):
                    return [float(nn[library[p[k]]]) for k in ('positive','reverse')]
                a,b=pair_score(sc['selected'])
                r['rules'][rule][arm]=dict(positive_score=a,reverse_score=b,credit=accuracy(a,b),
                    all_combinations=float(np.mean([accuracy(*pair_score(p)) for p in sc['all_pairs']])))
        clean.append(r)
    groups={'two_only_same_setting':{rule:summarize(clean,rule) for rule in ('old','new')}}
    for group in ('primary','strict','screen_single'):
        sel=[r for r in rows if r[group] and r['selected']]
        groups[group]={rule:summarize(sel,rule) for rule in ('old','new')}
    (root/'scores.json').write_text(json.dumps(dict(locked_sha256=sha(locked),summary=groups,scene_rows=clean,rows=rows),indent=2)+'\n')
    print(json.dumps(groups,indent=2))
if __name__=='__main__':main()
