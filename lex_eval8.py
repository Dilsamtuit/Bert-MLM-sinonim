"""Fixed full-mask comparisons on pre-existing and additional Digitaluz panels."""
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

import cluster8
from evaluate8 import raw, syn, lex, metrics, ranked, variants, context
from fresh8 import fresh, recovery_case
from morphology import TOKEN, norm
from app import load_model
from validate8 import ident

MODELS = {"stage1":"models/mlm8", "stage2":"models/span8",
          **{f"s{i}": f"models/lex8-{i}" for i in (39, 40, 41)}}


@torch.inference_mode()
def predict(path, rows, diagnostics=None):
    tok, m = load_model(path)
    out = [[] for _ in rows]
    unknown = []
    jobs = [(i, x, t.start, t.start+len(w))
            for i,(s,t,opts,_) in enumerate(rows)
            for x,w in zip(variants(s,t,opts), opts)]
    for off in range(0,len(jobs),32):
        group = jobs[off:off+32]
        inp = tok([v[1] for v in group], padding=True, return_tensors='pt', return_offsets_mapping=True)
        offsets = inp.pop("offset_mapping")
        mask = torch.stack([(z[:,0]<b)&(z[:,1]>a) for z,(_,_,a,b) in zip(offsets,group)])
        for k in ((inp.input_ids==tok.unk_token_id)&mask).any(1).nonzero().flatten().tolist():
            unknown.append(group[k][0])
        if not mask.any(1).all():
            raise ValueError("Unscorable candidate")
        gold = inp.input_ids[mask].to(m.device)
        inp.input_ids[mask] = tok.mask_token_id
        hidden = m.bert(**inp.to(m.device)).last_hidden_state[mask.to(m.device)]
        values = m.cls(hidden).log_softmax(1).gather(1,gold[:,None]).flatten().cpu()
        for (i,*_),v in zip(group,values.split(mask.sum(1).tolist())):
            out[i].append(v.mean().item())
    if diagnostics is not None:
        diagnostics.update(unknown_candidates=len(unknown),affected_rows=sorted(set(unknown)))
    return out


def rank_options(rows, scores):
    out = []
    for (_, _, opts, gold), vals in zip(rows, scores, strict=True):
        assert len(opts)==len(vals)
        out.append(next(k for k,i in enumerate(ranked(vals),1) if opts[i] in gold))
    return out


def local(row):
    s, t, opts, _ = row
    words = [norm(x.group()) for x in TOKEN.finditer(s)]
    i = len(list(TOKEN.finditer(s[:t.start])))
    return [context(words,i,w,raw) for w in opts]


def compare(rows, model_scores):
    freq = [[raw[w,] for w in opts] for _,_,opts,_ in rows]
    ctx = [local(row) for row in rows]
    controls = {'unigram':freq, 'context':ctx,
                'backoff':[list(zip(g,f)) for g,f in zip(ctx,freq)]}
    scores = dict(controls, **model_scores)
    for name in ("s39", "s40", "s41"):
        scores[name+"_G"] = [[v+.30*g for v,g in zip(vs,gs)]
                             for vs,gs in zip(model_scores[name],ctx)]
    ranks = {k:rank_options(rows, vals) for k,vals in scores.items()}
    labels = [t.lemma for _,t,_,_ in rows]
    components = cluster8.connected_components(syn)
    groups = [components[x] for x in labels]
    unique, idx = np.unique(labels,return_inverse=True)
    results = {}
    for name, r in ranks.items():
        hit = np.array(r)==1
        results[name] = dict(**metrics(r), macro=float(np.mean(
            np.bincount(idx,weights=hit) / np.bincount(idx))))
    report = dict(n=len(rows), lemmas=len(unique), families=len(set(groups)), models=results,
                  target_hash=hashlib.sha256(json.dumps(
                  [[cluster8.digest(s),t.start,t.end,opts,sorted(g)] for s,t,opts,g in rows]
                  ).encode()).hexdigest())
    report["seeds"] = {}
    for suffix in ("","_G"):
        a = [results[f"s{x}"+suffix]["top1"]/len(rows) for x in (39,40,41)]
        report["seeds"]["fused" if suffix else "mlm"]=dict(mean=statistics.mean(a),sd=statistics.stdev(a))
    if len(rows)>60:
        report["contrasts"] = {}
        for method,base in [("s39","stage2"),("s39","backoff"),("s39_G","backoff"),("s39_G","s39")]:
            delta = (np.array(ranks[method])==1)*1 - (np.array(ranks[base])==1)*1
            _, ids = np.unique(groups,return_inverse=True)
            n = np.bincount(ids)
            ix = np.random.default_rng(37).integers(0,len(n),size=(10000,len(n)))
            sampled = np.bincount(ids,weights=delta)[ix].sum(1)/n[ix].sum(1)
            report["contrasts"][method+"-"+base] = dict(
                gains=int((delta>0).sum()), losses=int((delta<0).sum()),
                delta=float(delta.mean()), ci95=np.quantile(sampled,[.025,.975]).tolist())
        report["by_route"] = {route:{k:sum(y==1 for y,(_,t,_,_) in zip(r,rows)
                                             if t.route==route) for k,r in ranks.items()}
                              for route in ("exact","fsm")}
    report["ranks"] = ranks
    return report


def main():
    panels = {"original":cluster8.recovery_rows(syn,lex),
              "probe":cluster8.probe_rows(syn,lex), "fresh":[recovery_case(s) for _,s in fresh()]}
    old = cluster8.read("validated8.json")
    diagnostics = {}
    output = {}
    for name, path in MODELS.items():
        fingerprint = (old[path] if path in old else cluster8.read(f"lex_training_{name[1:]}.json"))["sha256"]
        if ident(path)!=fingerprint:
            raise ValueError("Checkpoint hash mismatch")
        for label, rows in panels.items():
            scores = predict(path, rows,diagnostics.setdefault(label,{}))
            if name in ("stage1","stage2") and label!="fresh":
                assert rank_options(rows,scores)==old[path]["ranks" if label=="original" else "alternative"]
            output.setdefault(label,{})[name]=scores
            print(name,label,metrics(rank_options(rows,scores)),flush=True)
    report = {label:compare(rows, output[label]) for label, rows in panels.items()}
    for label,r in report.items():
        r["tokenizer"]=diagnostics[label]
        print(label,r["models"], diagnostics[label])
    Path("lex_eval8.json").write_text(json.dumps(report), encoding="utf8")


if __name__=="__main__":
    main()
