"""Align the frozen SECI inputs and original graph targets for the common paired cohort."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SPLITS = ['train', 'validation', 'test']
WIDTH = 483
SEED = 20261201

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def make_feature(out, src, rows, mode):
    from scipy.sparse import csr_matrix
    with np.load(src/(mode+'_features.npz'),allow_pickle=False) as archive:
        metadata=json.loads(str(archive['metadata_json']))
        lookup={(r['subject'],str(r['video_id']).zfill(6)):i for i,r in enumerate(metadata)}
        ids=np.array([lookup[r['subject'],r['clip']] for r in rows])
        assert len(lookup)==len(metadata)
        assert all(r['split']==metadata[i]['split'] for r,i in zip(rows,ids))
        print('Loading',mode,len(metadata),flush=True)
        raw=archive['features'].reshape(len(metadata),5,-1)
    d=raw.shape[-1]
    assert d=={'eeg':483,'fmri':18946}[mode] and raw.dtype==np.float32
    x=np.empty((len(rows),5,WIDTH),np.float32)
    if mode=='eeg':
        x[:]=raw[ids]
    else:
        # Same label-independent CountSketch as scripts/benchmark_hierarchy_linear.py.
        rng=np.random.default_rng(SEED)
        buckets=rng.permutation(np.arange(d)) % WIDTH
        signs=rng.choice(np.array([-1,1],np.float32),d)
        projection=csr_matrix((signs,(buckets,np.arange(d))),shape=(WIDTH,d))
        for lo in range(0,len(ids),128):
            which=ids[lo:lo+128]
            x[lo:lo+len(which)]=(projection @ raw[which].reshape(-1,d).T).T.reshape(-1,5,WIDTH)
    del raw
    sub=np.array([r['subject'] for r in rows]); train=np.array([r['split']=='train' for r in rows])
    for s in np.unique(sub):
        matched=(sub==s);fit=matched & train
        x[matched]=(x[matched]-x[fit].mean(axis=0))/np.maximum(x[fit].std(axis=0),1e-5)
    assert x.shape==(16192,5,WIDTH) and np.isfinite(x).all()
    with (out/(mode+'.tmp')).open('wb') as f:np.save(f,x,allow_pickle=False)
    (out/(mode+'.tmp')).replace(out/(mode+'.npy'))
    return {'shape':list(x.shape),'input':mode+'_features.npz', 'input_width':d,
            'numpy_sha256':digest(out/(mode+'.npy')), 'countsketch_seed':SEED if mode=='fmri' else None}

def make_targets(out, graphs_file, rows):
    from seci_data.graph_gpu_model import load_graph_reference,build_graph_arrays,AFFECT_LABELS,RELATION_TYPES
    graphs,info=load_graph_reference(graphs_file,'v1')
    clips=[r['clip'] for r in rows]
    unique=sorted(set(clips))
    values=build_graph_arrays(graphs,np.zeros((len(unique),0),dtype=np.float32),unique)
    idx=np.array([values['index_by_id'][c] for c in clips])
    fields=['node_count','presence','affect','affect_mask','intensity','relation','speech']
    packed={k:values[k][idx].astype(np.float32 if k=='intensity' else np.uint8) for k in fields}
    assert np.array_equal(packed['node_count'],values['node_count'][idx])
    with (out/'targets.tmp').open('wb') as f: np.savez_compressed(f,**packed)
    (out/'targets.tmp').replace(out/'targets.npz')
    return {'source_sha256':info['sha256'],'source_clips':info['clips'],'release':'v1','shape':{k:list(v.shape) for k,v in packed.items()},'affect_labels':AFFECT_LABELS,'relation_types':RELATION_TYPES,'numpy_sha256':digest(out/'targets.npz')}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['targets', 'eeg', 'fmri'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rows', type=Path, required=True, help='Released benchmark data/rows.csv')
    p.add_argument('--cache', type=Path, help='Outputs of scripts/prepare_features.py')
    p.add_argument('--graphs', type=Path, help='Released graphs/original.jsonl')
    a = p.parse_args()
    source = a.graphs if a.action == 'targets' else a.cache
    if source is None:
        p.error('Specify --graphs for targets or --cache for neural features.')
    if digest(a.rows) != 'dc6ad529d38298b2a9980fff1f4495264503b54396488006e315983d5fef621f':
        raise ValueError('Expected the frozen decoder-comparison/data/rows.csv')
    a.out.mkdir(parents=True, exist_ok=True)
    with a.rows.open() as stream:
        rows = list(csv.DictReader(stream))
    counts = [sum(r['split'] == split for r in rows) for split in SPLITS]
    assert counts == [12952, 1620, 1620]
    if a.action == 'targets':
        report = make_targets(a.out, source, rows)
    else:
        report = make_feature(a.out, source, rows, a.action)
    (a.out/'rows.csv').write_bytes(a.rows.read_bytes())
    report['paired_row_sha256'] = digest(a.rows)
    (a.out/(a.action+'.json')).write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
