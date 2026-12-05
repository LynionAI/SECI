"""Score directed attention from public, local clip identifiers and anonymous actor slots."""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRATA=('representative','challenge')

def rows(data, name):
    with (data / (name+'.csv')).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def rates(n):
    n.update({
      'full_positive_f1':2*n['same']/(n['r1_edges']+n['r2_edges']),
      'aligned_positive_f1':2*n['same']/(n['aligned_r1']+n['aligned_r2']),
      'r1_edge_coverage':n['aligned_r1']/n['r1_edges'],
      'r2_edge_coverage':n['aligned_r2']/n['r2_edges'],
      'conditional_orientation_agreement':n['same_single_orientation']/n['both_single_orientation'],
      'coactive_bins_with_any_same_fraction':n['coactive_bins_with_same']/n['coactive_bins'],
    })


def clip_counts(raw, identity):
    # Map both readers to R1 language only when both endpoints have an independently matched identity.
    a,b=raw
    keys=set(identity); inv={v:k for k,v in identity.items()}
    first={(i,j,t) for i,j,t in a if i in keys and j in keys}
    second={(inv[i],inv[j],t) for i,j,t in b if i in inv and j in inv}
    same=first & second
    l=first-same;r=second-same
    opposite={(i,j,t) for i,j,t in l if (j,i,t) in r}
    active_a={t for _,_,t in a}; active_b={t for _,_,t in b}; sameb={t for _,_,t in same}
    assert all(i!=j and 0<=t<=4 for i,j,t in a|b)
    n=Counter(r1_edges=len(a),r2_edges=len(b),aligned_r1=len(first),aligned_r2=len(second),
        same=len(same),opposite=len(opposite),r1_only=len(l)-len(opposite),r2_only=len(r)-len(opposite),
        unaligned_r1=len(a)-len(first),unaligned_r2=len(b)-len(second),
        r1_positive_clips=bool(a),r2_positive_clips=bool(b),either_positive_clips=bool(a or b),
        r1_positive_bins=len(active_a),r2_positive_bins=len(active_b),coactive_bins=len(active_a&active_b),
        coactive_bins_with_same=len(sameb),coactive_clips=bool(active_a&active_b),
        same_single_orientation=0,both_single_orientation=0,paired_dyad_bins=0,
        either_bidirectional=0,clips_single_orientation=0,clips_any_same=bool(same))
    unordered=lambda i,j,t:(*sorted([i,j]),t)
    common={unordered(*e) for e in first}&{unordered(*e) for e in second}
    for i,j,t in common:
        possibilities={(i,j,t),(j,i,t)}; aa=first&possibilities; bb=second&possibilities
        n['paired_dyad_bins']+=1
        if len(aa)==1 and len(bb)==1:
            n['both_single_orientation']+=1;n['same_single_orientation']+=aa==bb
        else:n['either_bidirectional']+=1
    n['clips_single_orientation']=int(n['both_single_orientation']>0)
    assert n['same']+n['opposite']+n['r1_only']+n['unaligned_r1']==len(a)
    assert n['same']+n['opposite']+n['r2_only']+n['unaligned_r2']==len(b)
    return n

def calculate(data):
    clips=rows(data,'clips');cross=rows(data,'identity');events=rows(data,'attention');check=rows(data,'independent-check')
    pool={c['clip_id']:c for c in clips};assert len(pool)==len(clips)==245
    identity=defaultdict(dict);seen1=defaultdict(set);seen2=defaultdict(set)
    for z in cross:
        c=z['clip_id']; a=z['r1_actor'];b=z['r2_actor']; assert c in pool and (a or b)
        if a:assert a not in seen1[c];seen1[c].add(a)
        if b:assert b not in seen2[c];seen2[c].add(b)
        if a and b:assert z['outcome']=='matched';identity[c][a]=b
        else: assert z['outcome']!='matched'
    raw=defaultdict(lambda:[set(),set()]);counts={s:Counter() for s in STRATA}; per_clip=[]
    for z in events:
        c=z['clip_id']; reader=z['reader'];assert reader in ('R1','R2');i=0 if reader=='R1' else 1
        e=(z['source'],z['target'],int(z['bin_0based'])); target=raw[c][i];assert e not in target and c in pool
        identifiers=seen1[c] if i==0 else seen2[c]; assert set(e[:2])<=identifiers;target.add(e)
    for c,z in sorted(pool.items()):
        s=z['stratum']; maps=identity[c]; ref=raw[c];is_audited=bool(int(z['identity_audited']));assert is_audited==any(ref)
        r1,r2=int(z['r1_actor_count']),int(z['r2_actor_count']);ct=clip_counts(ref,maps)
        if is_audited:
            assert (len(seen1[c]),len(seen2[c]))==(r1,r2)
            ct.update(dict(audited_r1_actors=r1,audited_r2_actors=r2,matched_actors=len(maps),fully_matched_clips=int(r1==r2==len(maps))))
        ct['clips']=1;counts[s].update(ct);per_clip.append(dict(clip_id=c,stratum=s,**ct))
    for n in counts.values(): rates(n)
    selected=[]
    key=lambda c:hashlib.sha256(('SECI-attn-independent-identity-audit-v1|'+c).encode()).hexdigest()
    for s in STRATA: selected+=sorted([c for c,r in pool.items() if r['stratum']==s and int(r['identity_audited'])],key=key)[:6]
    assert {q['clip_id'] for q in check}==set(selected)
    rechecks=[]
    for c in sorted(selected):
        independent={z['r1_actor']:z['independent_r2_actor'] for z in check if z['clip_id']==c}
        assert set(independent)==seen1[c]
        n_same=sum(identity[c].get(a,'')==b for a,b in independent.items())
        rechecks.append(dict(clip_id=c,stratum=pool[c]['stratum'],r1_actors=len(independent),same_assignment=n_same,complete_match=int(n_same==len(independent)),prior_figure=int(c=='000173')))
    return counts,per_clip,rechecks

def write_csv(path,data):
    fields=list(dict.fromkeys(f for r in data for f in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(data)

def tests():
    ids={'a':'u','b':'v'};a=('a','b',0);b=('u','v',0);rev=('v','u',0)
    q=clip_counts([{a},{b,rev}],ids);assert (q['same'],q['opposite'],q['r2_only'],q['both_single_orientation'])==(1,0,1,0)
    q=clip_counts([{a},{rev}],ids);assert (q['same'],q['opposite'],q['both_single_orientation'],q['same_single_orientation'])==(0,1,1,0)
    q=clip_counts([{a},{('u','w',0)}],ids);assert (q['coactive_bins'],q['unaligned_r2'],q['paired_dyad_bins'])==(1,1,0)
    q=clip_counts([{a},{('u','v',1)}],ids);assert (q['same'],q['opposite'],q['coactive_bins'])==(0,0,0)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path);ap.add_argument('--data',type=Path,default=HERE/'data');args=ap.parse_args()
    tests();counts,clip,checks=calculate(args.data)
    summary=[dict(stratum=s,**n) for s,n in counts.items()]
    if args.output:
        args.output.mkdir(parents=True,exist_ok=True);write_csv(args.output/'stratum-summary.csv',summary);write_csv(args.output/'clip-counts.csv',clip);write_csv(args.output/'cross-check.csv',checks)
    for r in summary: print(r)
    print('Independent check:',sum(z['complete_match'] for z in checks),'/',len(checks),'clips;',sum(z['same_assignment'] for z in checks),'/',sum(z['r1_actors'] for z in checks),'R1 actor decisions.')
if __name__=='__main__':main()
