"""Score untuned graph readouts on paired, episode-held-out recordings using the corrected machine reference."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from seci_data.graph_gpu_model import AFFECT_LABELS, RELATION_TYPES, build_graph_arrays, load_graph_reference

# Only labels with an explicit, conventional polarity enter this diagnostic.
GROUPS = [["neutral"], ["joy", "amusement"], ["anger", "sadness", "fear_anxiety", "disgust"]]
MAP = np.array([[label in group for group in GROUPS] for label in AFFECT_LABELS], dtype=float)
SEEDS = [20261121, 20261122, 20261123]


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def rank_binary(y, score, w):
    # Compute exact rank statistics with half credit for a tied positive-negative pair.
    idx = np.argsort(score, kind="stable")
    y, s, w = y[idx], score[idx], w[idx]
    group = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    pos = np.add.reduceat(w * y, group)
    neg = np.add.reduceat(w * (1 - y), group)
    if min(pos.sum(), neg.sum()) == 0:
        return np.nan, np.nan
    auc = (pos * (np.cumsum(neg) - 0.5 * neg)).sum() / (pos.sum() * neg.sum())
    cp = np.cumsum(pos[::-1])
    cn = np.cumsum(neg[::-1])
    ap = (pos[::-1] * np.divide(cp, cp + cn, out=np.zeros_like(cp), where=cp+cn>0)).sum() / pos.sum()
    return float(auc), float(ap)


def score_task(task, weights):
    row, y, p, kind = task
    w = weights[row]
    eligible = w > 0
    if not eligible.any():
        return np.nan
    w, y, p = w[eligible], y[eligible], p[eligible]
    if kind == "accuracy":
        return np.average(p, weights=w)
    if kind == "macro_f1":
        f1 = []
        for i in range(3):
            pred, true = p == i, y == i
            denom = (w * pred).sum() + (w * true).sum()
            if denom == 0:
                return np.nan
            f1.append(2 * (w * pred * true).sum() / denom)
        return np.mean(f1)
    a, b = rank_binary(y, p, w)
    return a if kind == "auroc" else b


def target_index(target):
    relation = target["relation"].astype(bool)
    presence = target["presence"].astype(bool)
    pairs = presence[:, :, None] & presence[:, None, :]
    pairs &= (~np.eye(6, dtype=bool))[None, :, :, None]
    unilateral = relation[..., RELATION_TYPES.index("attention")] & pairs
    direction = np.where(unilateral & ~unilateral.swapaxes(1, 2))
    pos = relation & pairs[..., None]
    neg = ~relation & pairs[..., None]
    # Evaluate localization conditional on a named, ordered relation; both bins must have both actors.
    track = np.where(pos.any(axis=3) & neg.any(axis=3))
    ra, i, j, k = track
    a = pos[ra, i, j, :, k]
    b = neg[ra, i, j, :, k]
    times = a[:, :, None] & b[:, None, :]
    original = target["affect"].astype(bool)
    mapped = original @ MAP
    unmapped = original[..., MAP.sum(axis=1) == 0].any(axis=-1)
    valence_mask = ((mapped > 0).sum(axis=-1) == 1) & ~unmapped
    return dict(direction=direction, track=track, times=times, valence=np.where(valence_mask),
                yvalence=mapped[valence_mask].argmax(axis=1), anyrel=relation.any(axis=(1, 2, 4)),
                multiple=target["node_count"] >= 2, speech=target["speech"].astype(bool))


def prior_predictions(train, n):
    presence = train["presence"].astype(bool)
    pairs = presence[:, :, None] & presence[:, None, :]
    denom = pairs.sum(axis=0)[..., None]
    relation = np.divide(train["relation"].sum(axis=0), denom,
                         out=np.zeros_like(train["relation"][0]), where=denom > 0)
    affect = np.divide(train["affect"].sum(axis=0), train["affect_mask"].sum(axis=0)[..., None],
                       out=np.zeros_like(train["affect"][0]), where=train["affect_mask"].sum(axis=0)[..., None] > 0)
    base = {"speech": train["speech"].mean(axis=0), "multiple": (train["node_count"] >= 2).mean(),
            "anyrel": train["relation"].any(axis=(1,2,4)).mean(axis=0), "rel": relation, "aff": affect}
    return {key: np.broadcast_to(value, (n,) + np.shape(value)) for key, value in base.items()}


def graph_predictions(raw):
    condition = sigmoid(raw["edge"])
    relations = condition[..., None] * softmax(raw["relation"])
    presence = sigmoid(raw["presence"])
    pair_gate = presence[:, :, None] * presence[:, None, :]
    pair_gate *= (~np.eye(6, dtype=bool))[None, :, :, None]
    return {"rel": relations, "aff": softmax(raw["affect"]), "speech": sigmoid(raw["speech"]),
            "multiple": softmax(raw["node_count"])[:, 2:].sum(axis=1),
            "anyrel": (condition * pair_gate).max(axis=(1,2))}


def tasks(index, prediction, order):
    n = len(order)
    result = {}
    for target, name in [("multiple", "multiple_actors"), ("speech", "speech_bin"), ("anyrel", "any_relation_bin")]:
        y = index[target]
        x = prediction[target][order]
        row = np.arange(n).repeat(y.size // n)
        for metric in ["auroc", "ap"]:
            result[name+"_"+metric] = row, y.ravel(), x.ravel(), metric
    a, i, t = index["valence"]
    labels = (prediction["aff"][order[a], i, t] @ MAP).argmax(axis=1)
    result["valence_macro_f1"] = a, index["yvalence"], labels, "macro_f1"
    a, i, j, t = index["direction"]
    rel = prediction["rel"]
    k = RELATION_TYPES.index("attention")
    # Scores of the two directions are compared for the same unordered pair at the same time.
    correct = rel[order[a], i, j, t, k]
    reverse = rel[order[a], j, i, t, k]
    pref = (correct > reverse) + 0.5 * (correct == reverse)
    result["unilateral_attention_direction_acc"] = a, np.ones(len(a)), pref, "accuracy"
    a, i, j, k = index["track"]
    active = rel[order[a], i, j, :, k]
    delta = active[:, :, None] - active[:, None, :]
    pref = (delta > 0) + 0.5 * (delta == 0)
    mask = index["times"]
    concordance = (pref * mask).sum(axis=(1,2)) / mask.sum(axis=(1,2))
    result["within_relation_temporal_concordance"] = a, np.ones(len(a)), concordance, "accuracy"
    return result


def describe(task, clips):
    rows, y, _, kind = task
    info = {"recording_decisions": len(rows), "unique_clips": len(np.unique(clips[rows]))}
    _, inverse, n = np.unique(clips, return_inverse=True, return_counts=True)
    clip_weight = 1 / n[inverse[rows]]
    info["unique_stimulus_decisions"] = int(round(clip_weight.sum()))
    if kind in {"auroc", "ap"}:
        info["unique_positive_decisions"] = int(round((clip_weight * y).sum()))
        info["positive_recording_decisions"] = int(y.sum())
        info["weighted_prevalence"] = None
    if kind == "macro_f1":
        info["class_counts"] = np.bincount(y, minlength=3).tolist()
        info["unique_class_counts"] = np.rint(np.bincount(y, weights=clip_weight, minlength=3)).astype(int).tolist()
    return info


def jsonout(x):
    if isinstance(x, (float, np.floating)) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {str(k):jsonout(v) for k,v in x.items()}
    if isinstance(x, list):
        return [jsonout(v) for v in x]
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["graphs", "split", "episodes", "predictions", "out"]:
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--linear", type=Path, help="Directory with three direct linear test-score archives.")
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()
    graphs, release = load_graph_reference(args.graphs, "v2")
    splits = json.loads(gzip.decompress(args.split.read_bytes()))["paired"]
    episodes = json.loads(args.episodes.read_text())
    keys = sorted(graphs)
    arrays = build_graph_arrays(graphs, np.zeros((len(keys),1), np.float32), keys)
    lookup = arrays.pop("index_by_id")
    train, val, test = [[(s,c) for s,c,k in splits if k == part] for part in ["train","validation","test"]]
    assert [len(k) for k in (train,val,test)] == [12952,1620,1620]
    ids = [set(c for _,c in k) for k in (train,val,test)]
    assert not any(ids[i]&ids[j] for i,j in [(0,1),(0,2),(1,2)])
    subjects, clips = map(np.asarray, zip(*test))
    ep = np.asarray([episodes[c] for c in clips])
    unique, inv, count = np.unique(clips, return_inverse=True,return_counts=True)
    weights = 1/count[inv]
    def subset(rows):
        use = [lookup[c] for _, c in rows]
        return {k:v[use] for k,v in arrays.items() if k in ["node_count","presence","affect","affect_mask","relation","speech"]}
    prior = prior_predictions(subset(train),len(test))
    index = target_index(subset(test))
    order = np.arange(len(test))
    shift = order.copy()
    for subject, episode in set(zip(subjects,ep)):
        block = order[(subjects==subject) & (ep==episode)]
        block = block[np.argsort(clips[block])]
        assert len(block) == 270
        shift[block] = np.roll(block,135)
    assert np.all(subjects == subjects[shift]) and np.all(ep == ep[shift]) and np.all(clips != clips[shift])
    groups = {"all":np.ones(len(clips), dtype=bool), **{e:ep==e for e in sorted(set(ep))}}
    methods = {"prior":None}
    for mode in ["eeg","fmri","fusion"]:
        for seed in SEEDS:
            methods[f"{mode}-{seed}"] = args.predictions / f"pred-{mode}-{seed}.npz"
    all_tasks = {}
    summary = {"reference":release,"n_clips":len(unique),"n_recordings":len(test),"tasks":{},
               "runs":{},"seeds":SEEDS,"valence_groups":GROUPS}
    for method, path in methods.items():
        if path is None:
            pred = prior
            source = "paired training target frequencies"
        else:
            with np.load(path, allow_pickle=False) as raw:
                assert np.array_equal(raw["subject"], subjects) and np.array_equal(raw["clip"], clips)
                pred = graph_predictions(raw)
                source = str(raw["checkpoint_sha256"])
        conditions = {}
        for name, perm in [("matched",order),("mismatched",shift)]:
            small = tasks(index,pred,perm)
            all_tasks[method,name] = small
            conditions[name] = {group:{metric:score_task(task, weights*mask) for metric,task in small.items()}
                                for group,mask in groups.items()}
            if not summary["tasks"]:
                summary["tasks"] = {k:describe(task,clips) for k,task in small.items()}
                for k, (r,y,_,kind) in small.items():
                    if kind in {"auroc","ap"}:
                        summary["tasks"][k]["weighted_prevalence"] = np.average(y,weights=weights[r])
        fixed_bin = {}
        for target in ["speech","anyrel"]:
            fixed_bin[target] = {}
            for condition, perm in [("matched",order),("mismatched",shift)]:
                aligned = pred[target][perm]
                cells = []
                for e in sorted(set(ep)):
                    keep = ep == e
                    for b in range(5):
                        auc, _ = rank_binary(index[target][keep,b], aligned[keep,b], weights[keep])
                        cells.append(auc)
                fixed_bin[target][condition] = {"mean_auroc":float(np.nanmean(cells)),
                                               "estimable_episode_bins":int(np.isfinite(cells).sum())}
        summary["runs"][method] = {"source":source,"fixed_episode_bin":fixed_bin,**conditions}
    # Build exact additive sufficient statistics for rank comparisons if a block occurs several times.
    # A frozen ensemble is not evaluated: point estimates and contrasts average the three individual seed scores.
    unique_eps = np.asarray([episodes[c] for c in unique])
    block_by_clip = np.empty(len(unique), dtype=int)
    for num, episode in enumerate(sorted(set(ep))):
        ii = np.flatnonzero(unique_eps == episode)
        assert len(ii)==270
        block_by_clip[ii] = num*27 + np.arange(270)//10
    block = block_by_clip[inv]
    rng = np.random.default_rng(20261201)
    multiplicity = np.ones((args.bootstrap+1,81))
    for j in range(args.bootstrap):
        draw = (rng.integers(0,27,size=(3,27))+27*np.arange(3)[:,None]).ravel()
        multiplicity[j+1] = np.bincount(draw, minlength=81)
    ci = {}
    for metric in summary["tasks"]:
        vals = {}
        for method in ["prior", *(f"fusion-{s}" for s in SEEDS)]:
            for cond in ["matched","mismatched"] if method!="prior" else ["matched"]:
                task = all_tasks[method,cond][metric]
                vals[method,cond] = block_scores(task, weights, block, multiplicity)
                assert np.isclose(vals[method,cond][0],summary["runs"][method][cond]["all"][metric],atol=1e-8)
        good = np.mean([vals[f"fusion-{s}","matched"] for s in SEEDS],axis=0)
        bad = np.mean([vals[f"fusion-{s}","mismatched"] for s in SEEDS],axis=0)
        ci[metric] = {}
        for name, vector in [("fusion_matched",good),("fusion_minus_prior",good-vals["prior","matched"]),("fusion_minus_exchanged",good-bad)]:
            finite=np.isfinite(vector[1:])
            ci[metric][name] = {"estimate":vector[0], "interval":np.quantile(vector[1:][finite],[.025,.975]).tolist(),
                                "valid_bootstraps":int(finite.sum())}
    if args.linear:
        linear_report = {}
        for mode in ["eeg", "fmri", "fusion"]:
            with np.load(args.linear / f"linear-{mode}.npz", allow_pickle=False) as ar:
                assert np.array_equal(ar["clip"], clips) and np.array_equal(ar["subject"], subjects)
                outcomes = {}
                for taskname in ["multiple_actors", "speech_bin", "any_relation_bin"]:
                    for kind in ["auroc", "ap"]:
                        name = taskname + "_" + kind
                        row, true, _, _ = all_tasks["prior", "matched"][name]
                        aligned = row, true, ar[taskname].ravel(), kind
                        swap = row, true, ar[taskname][shift].ravel(), kind
                        base = all_tasks["prior", "matched"][name]
                        correct = block_scores(aligned, weights, block, multiplicity)
                        wrong = block_scores(swap, weights, block, multiplicity)
                        prior_rank = block_scores(base, weights, block, multiplicity)
                        outcomes[name] = {"matched":correct[0], "exchanged":wrong[0],
                                          "matched_by_group":{k: score_task(aligned,weights*g) for k,g in groups.items()}}
                        for key, delta in [("linear_minus_prior",correct-prior_rank),("linear_minus_exchanged",correct-wrong)]:
                            outcomes[name][key] = {"estimate":delta[0],"interval":np.quantile(delta[1:],[.025,.975]).tolist()}
            linear_report[mode] = outcomes
        summary["linear"] = linear_report
    summary["intervals"] = ci
    summary["pooling"] = "Inverse viewer multiplicity per stimulus, same 810 clips per method. Each valid decision weighted equally after averaging its viewer contributions."
    summary["bootstrap"] = {"repeats":args.bootstrap,"rng":20261201,"clips_per_block":10,"blocks_per_episode":27,
                            "note":"Nonoverlapping consecutive ten-clip blocks resampled within each of three fixed test episodes; identical samples for all viewers, seeds and conditions."}
    summary["exchange"] = "One fixed circular half-episode shift of 135 clips separately in each viewer and test episode."
    args.out.mkdir(parents=True, exist_ok=True)
    support = {}
    for metric, item in summary["tasks"].items():
        row, _, _, _ = all_tasks["prior", "matched"][metric]
        by_episode = {e:len(np.unique(clips[row][ep[row] == e])) for e in sorted(set(ep))}
        support[metric] = {**item,"unique_counts_per_episode":by_episode,
                           "weighted_prior":summary["runs"]["prior"]["matched"]["all"][metric]}
    (args.out/"reference-support.json").write_text(json.dumps(jsonout(support),indent=2,allow_nan=False)+"\n")
    bin_prevalence = {}
    for split_name, keys in zip(["train","validation","test"],ids):
        unique_index = [lookup[c] for c in sorted(keys)]
        speech = arrays["speech"][unique_index].mean(axis=0)
        anyrel = arrays["relation"][unique_index].any(axis=(1,2,4)).mean(axis=0)
        bin_prevalence[split_name] = {"speech_bin_prevalence":speech.tolist(),
                                      "any_relation_bin_prevalence":anyrel.tolist()}
    (args.out/"bin-prevalence.json").write_text(json.dumps(bin_prevalence,indent=2)+"\n")
    (args.out/"hierarchy.json").write_text(json.dumps(jsonout(summary),indent=2,allow_nan=False)+"\n")
    with (args.out/"hierarchy-by-episode.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["episode","metric","prior","eeg","fmri","fusion","fusion_exchanged"])
        for group in groups:
            if group == "all":
                continue
            for metric in ci:
                runs = summary["runs"]
                def mean_mode(mode, condition):
                    return np.mean([runs[f"{mode}-{seed}"][condition][group][metric] for seed in SEEDS])
                writer.writerow([group,metric,runs["prior"]["matched"][group][metric],
                                 *(mean_mode(mode,"matched") for mode in ["eeg","fmri","fusion"]),
                                 mean_mode("fusion","mismatched")])
    with (args.out/"hierarchy.tsv").open("w") as f:
        writer=csv.writer(f,delimiter="\t")
        writer.writerow(["metric","prior","eeg","fmri","fusion","fusion_seed_sd","fusion_shifted","matched_minus_shifted","lo95","hi95","matched_minus_prior","lo95","hi95"])
        runs=summary["runs"]
        for metric,rows in ci.items():
            values=lambda m: np.array([runs[f"{m}-{s}"]["matched"]["all"][metric] for s in SEEDS])
            d=rows["fusion_minus_exchanged"]; d0=rows["fusion_minus_prior"]
            writer.writerow([metric,runs["prior"]["matched"]["all"][metric],values("eeg").mean(),values("fmri").mean(),
                             values("fusion").mean(),values("fusion").std(ddof=1),values("fusion").mean()-d["estimate"],
                             d["estimate"],*d["interval"],d0["estimate"],*d0["interval"]])


def block_scores(task, weights, blocks, mult):
    row, y, score, kind = task
    b = blocks[row]
    w = weights[row]
    def totals(values):
        return mult @ np.bincount(b, weights=w*values, minlength=81)
    if kind == "accuracy":
        return totals(score)/totals(np.ones_like(score))
    if kind == "macro_f1":
        out=[]
        for i in range(3):
            pos=y==i; pred=score==i
            out.append(2*totals(pos&pred)/(totals(pos)+totals(pred)))
        return np.mean(out,axis=0)
    idx=np.argsort(score,kind="stable")
    s, p, u, b = score[idx], y[idx], w[idx], b[idx]
    group = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    # Chunk the bootstrap to bound memory even for multi-bin readouts.
    output=[]
    for m in np.array_split(mult, max(1,(len(mult)+31)//32)):
        v=m[:,b]*u[None,:]
        pos=np.add.reduceat(v*p[None,:],group,axis=1)
        neg=np.add.reduceat(v*(1-p)[None,:],group,axis=1)
        if kind=="auroc":
            val=(pos*(np.cumsum(neg,axis=1)-0.5*neg)).sum(axis=1)/(pos.sum(axis=1)*neg.sum(axis=1))
        else:
            cp=np.cumsum(pos[:,::-1],axis=1);cn=np.cumsum(neg[:,::-1],axis=1)
            val=(pos[:,::-1]*np.divide(cp,cp+cn,out=np.zeros_like(cp),where=cp+cn>0)).sum(axis=1)/pos.sum(axis=1)
        output.extend(val)
    return np.array(output)


if __name__ == "__main__":
    main()
