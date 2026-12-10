"""Train five-bin graph readouts with validation-only selection and calibration.

Runs are trained on the common paired episode split. The static baselines read
one bin at a time. TCN and Transformer can condition on all five viewed bins.
All four emit class-specific coefficients for the same ordered actor slots.
"""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from seci_data.graph_gpu_model import tune_thresholds
from seci_data.graph_transformer_model import (
    _probability_logit, _sigmoid, _softmax, balanced_validation_score,
)

SLOTS = 6
BINS = 5
AFFECT = 14
RELATIONS = 9
HIDDEN = 96
HEADS = ("presence", "affect", "edge", "relation", "speech")
SEEDS = (20261121, 20261122, 20261123)


class Readout(nn.Module):
    def __init__(self, family, width, n_subjects):
        super().__init__()
        self.family = family
        if family == "logistic":
            self.in_projection = nn.Identity()
            self.encoder = nn.Identity()
            out_dim = width
        else:
            self.in_projection = nn.Sequential(
                nn.Linear(width, HIDDEN), nn.LayerNorm(HIDDEN), nn.GELU())
            out_dim = HIDDEN
            if family == "mlp":
                self.encoder = nn.Sequential(nn.Linear(HIDDEN,HIDDEN),nn.GELU(),nn.Dropout(0.1))
            elif family == "tcn":
                self.encoder = nn.Sequential(nn.Conv1d(HIDDEN,HIDDEN,3,padding=1),nn.GELU(),
                                             nn.Dropout(0.1),nn.Conv1d(HIDDEN,HIDDEN,3,padding=1))
            elif family == "transformer":
                layer = nn.TransformerEncoderLayer(HIDDEN, 4, 2*HIDDEN, dropout=0.1,
                                                   batch_first=True, norm_first=True, activation="gelu")
                self.encoder = nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
                self.position = nn.Parameter(torch.empty(1,BINS,HIDDEN))
                nn.init.normal_(self.position,std=0.02)
            else:
                raise ValueError(family)
        self.sizes = (SLOTS, SLOTS*AFFECT, SLOTS*SLOTS,SLOTS*SLOTS*RELATIONS,1)
        size = sum(self.sizes)
        self.head = nn.Linear(out_dim,size)
        self.bin_bias = nn.Parameter(torch.zeros(1,BINS,size))
        self.viewer_bias = nn.Embedding(n_subjects,size)
        nn.init.zeros_(self.viewer_bias.weight)

    def forward(self,x,subject):
        z=self.in_projection(x)
        if self.family=="tcn":
            z=z+self.encoder(z.transpose(1,2)).transpose(1,2)
        elif self.family=="transformer":
            z=self.encoder(z+self.position)
        else:
            z=self.encoder(z)
        n=x.shape[0]
        logits=self.head(z)+self.bin_bias+self.viewer_bias(subject)[:,None,:]
        p,a,e,r,s=logits.split(self.sizes,dim=-1)
        return {"presence":p.transpose(1,2),
                "affect":a.reshape(n,BINS,SLOTS,AFFECT).permute(0,2,1,3),
                "edge":e.reshape(n,BINS,SLOTS,SLOTS).permute(0,2,3,1),
                "relation":r.reshape(n,BINS,SLOTS,SLOTS,RELATIONS).permute(0,2,3,1,4),
                "speech":s.squeeze(-1)}


def json_write(data,path):
    tmp=path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def masked_mean(values,mask):
    return (values*mask).sum()/mask.sum().clamp_min(1)


def graph_loss(raw, y, w):
    presence=y["presence"].float()
    pm=y["pair_mask"]
    edge=y["edge"]
    affmask=y["affect_mask"]
    rt=y["relation"].float()
    at=y["affect"].float()
    lp=F.binary_cross_entropy_with_logits(raw["presence"],presence,pos_weight=w["presence"])
    ls=F.binary_cross_entropy_with_logits(raw["speech"],y["speech"].float(),pos_weight=w["speech"])
    le=masked_mean(F.binary_cross_entropy_with_logits(raw["edge"],edge.float(),
                   pos_weight=w["edge"],reduction="none"),pm)
    la=masked_mean(-(F.log_softmax(raw["affect"],-1)*at*w["affect"]).sum(-1)/at.sum(-1).clamp_min(1),affmask)
    lr=masked_mean(-(F.log_softmax(raw["relation"],-1)*rt*w["relation"]).sum(-1)/rt.sum(-1).clamp_min(1),edge & pm)
    return .20*lp+.25*la+.20*le+.25*lr+.10*ls


def class_weight(positives, count):
    return ((count-positives)/positives.clamp_min(1)).clamp(.25,40).sqrt()


def read_data(path,mode,device):
    rows=list(csv.DictReader((path/"rows.csv").open()))
    groups=sorted({r["subject"] for r in rows}); assert len(groups)==3
    subjects=np.array([r["subject"] for r in rows]); clips=np.array([str(r["clip"]).zfill(6) for r in rows])
    assert len({(s,c) for s,c in zip(subjects,clips)})==len(rows)
    idx={s:np.array([k for k,r in enumerate(rows) if r["split"]==s]) for s in ("train","validation","test")}
    assert [len(q) for q in idx.values()]==[12952,1620,1620]
    for s in idx:
        assert len({r["episode"] for r in rows if r["split"]==s})>0
    for s,t in (("train","validation"),("train","test"),("validation","test")):
        assert not set(clips[idx[s]]).intersection(clips[idx[t]])
    arrays=[np.load(path/(name+".npy"),mmap_mode="r") for name in (("eeg","fmri") if mode=="fusion" else (mode,))]
    assert all(a.shape==(len(rows),BINS,483) for a in arrays)
    x=np.concatenate(arrays,axis=-1) if len(arrays)==2 else np.array(arrays[0],copy=True)
    assert np.isfinite(x).all()
    x=torch.from_numpy(x).to(device)
    subject=torch.tensor([groups.index(r["subject"]) for r in rows],device=device)
    with np.load(path/"targets.npz",allow_pickle=False) as f:
        # Test labels never enter the trainer or early-stopping/calibration code.
        y={k:torch.as_tensor(f[k][idx["train"]].astype(bool),device=device)
           for k in ("presence","affect","affect_mask","relation","speech")}
        val={k:f[k][idx["validation"]].astype(bool) for k in y}
    assert y["relation"].shape==(12952,6,6,5,9)
    present=y["presence"]
    y["pair_mask"]=present[:,:,None,:] & present[:,None,:,:] & ~torch.eye(SLOTS,device=device,dtype=torch.bool)[None,:,:,None]
    y["edge"]=y["relation"].any(-1)
    positives=lambda key:y[key].sum(dtype=torch.float32)
    w={k:class_weight(positives(k),y[k].numel()) for k in ("presence","speech")}
    for key,mask in [("affect",y["affect_mask"]),("relation",y["edge"] & y["pair_mask"])]:
        v=y[key][mask]; w[key]=class_weight(v.sum(0,dtype=torch.float32),len(v))
    w["edge"]=class_weight((y["edge"]&y["pair_mask"]).sum(dtype=torch.float32),y["pair_mask"].sum())
    return x,subject,y,w,val,idx,subjects,clips,groups


@torch.inference_mode()
def predict(model,x,subject,indices):
    model.eval(); values={k:[] for k in HEADS}
    for start in range(0,len(indices),256):
        batch=torch.as_tensor(indices[start:start+256],device=x.device)
        res=model(x[batch],subject[batch])
        for k in HEADS: values[k].append(res[k].float().cpu().numpy())
    return {k:np.concatenate(v) for k,v in values.items()}


def probability(logits):
    return _sigmoid(logits["edge"])[...,None]*_softmax(logits["relation"],axis=-1)


def export(model,path,x,subject,idx,subjects,clips,val,record):
    vr=predict(model,x,subject,idx["validation"])
    calibration=dict(vr)
    calibration["relation"]=_probability_logit(probability(vr))
    calibration["affect"]=_probability_logit(_softmax(vr["affect"],axis=-1))
    thresholds=tune_thresholds(calibration,val)
    record["thresholds"]=thresholds
    json_write(record,path/"selection.json")
    pred=predict(model,x,subject,idx["test"])
    flags=_sigmoid(pred["presence"])>=thresholds["presence"]
    joint=probability(pred)
    calls=(joint>=np.asarray(thresholds["relation"])) & (flags[:,:,None,:]&flags[:,None,:,:])[...,None]
    final=path/"predictions.npz"
    tmp=path/"predictions.npz.tmp"
    with tmp.open("wb") as fp:
        # Uncompressed transfer format. Use compressed rsync between hosts.
        np.savez(fp,**pred,relation_calls=calls,subject=subjects[idx["test"]],clip=clips[idx["test"]])
    tmp.replace(final)


def main(args):
    torch.set_num_threads(2); torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32=True
    dev=torch.device(args.device)
    x,subject,y,w,val,idx,subjects,clips,groups=read_data(args.data,args.mode,dev)
    tr=torch.as_tensor(idx["train"],device=dev)
    file_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for family in args.families:
        for seed in args.seeds:
            path=args.output/f"{family}-{args.mode}-{seed}"
            if (path/"predictions.npz").is_file() and (path/"selection.json").is_file():
                assert json.loads((path/"selection.json").read_text())["code_sha256"]==file_sha
                continue
            path.mkdir(parents=True,exist_ok=True)
            torch.manual_seed(seed);np.random.seed(seed)
            if family=="neuro":
                from neuro_control import NeuroControl
                model=NeuroControl(x.shape[-1],args.mode).to(dev)
            else: model=Readout(family,x.shape[-1],len(groups)).to(dev)
            opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
            best=-1.; best_epoch=0; history=[]; started=time.time()
            for epoch in range(1,args.epochs+1):
                model.train(); losses=torch.zeros((),device=dev)
                order=torch.randperm(len(tr),device=dev)
                for batch in order.split(args.batch_size):
                    opt.zero_grad(set_to_none=True)
                    absolute=tr[batch]
                    raw=model(x[absolute],subject[absolute])
                    loss=graph_loss(raw,{k:v[batch] for k,v in y.items()},w)
                    loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    opt.step(); losses+=loss.detach()*len(batch)
                output=predict(model,x,subject,idx["validation"])
                vscore,parts=balanced_validation_score(output,val)
                history.append({"epoch":epoch,"loss":float(losses/len(tr)),
                                "validation_score":float(vscore),**{k:float(v) for k,v in parts.items()}})
                print(f"{family} {args.mode} {seed} epoch={epoch} validation={vscore:.5f}", flush=True)
                if vscore>best+1e-5:
                    best=vscore;best_epoch=epoch
                    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                if epoch-best_epoch>=args.patience: break
            model.load_state_dict(state)
            record={"family":family,"mode":args.mode,"seed":seed,"hidden":HIDDEN,"subjects":groups,
                    "batch_size":args.batch_size,"max_epochs":args.epochs,"patience":args.patience,
                    "learning_rate":args.lr,"weight_decay":.01,"selection":"0.4*val_affect_supported_top1_F1 + 0.4*val_relation_supported_top1_F1 + 0.2*val_edge_F1",
                    "epoch":best_epoch,"validation_score":float(best),"history":history,
                    "parameters":sum(p.numel() for p in model.parameters()),"train_seconds":round(time.time()-started,2),
                    "device":torch.cuda.get_device_name() if dev.type=="cuda" else str(dev),"pytorch":torch.__version__,"code_sha256":file_sha}
            torch.save({"state_dict":state,"mode":args.mode,"family":family,"seed":seed,
                        "width":x.shape[-1],"subject_names":groups,"best_epoch":best_epoch},path/"checkpoint.pt")
            export(model,path,x,subject,idx,subjects,clips,val,record)
            print("FINISHED",path,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mode",choices=("eeg","fmri","fusion"),required=True)
    parser.add_argument("--families",nargs="+",default=["logistic","mlp","tcn","transformer"],
                        choices=("logistic","mlp","tcn","transformer","neuro"))
    parser.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));parser.add_argument("--device",default="cuda")
    parser.add_argument("--epochs",type=int,default=20);parser.add_argument("--patience",type=int,default=5)
    parser.add_argument("--lr",type=float,default=.0005);parser.add_argument("--batch-size",type=int,default=256)
    main(parser.parse_args())
