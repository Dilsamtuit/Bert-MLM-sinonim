"""Matched final-stage ablation on the same rows as lex_eval8 and alternative8."""
import json
import statistics
from pathlib import Path
import numpy as np

from lex_eval8 import predict, rank_options, metrics, cluster8, syn, lex, ident, fresh, recovery_case
from attested8 import rows as attested_rows


def main():
    previous = cluster8.read("lex_eval8.json")
    previous.update(cluster8.read("alternative8.json"))
    panels = {"original":cluster8.recovery_rows(syn,lex), "fresh":[recovery_case(s) for _,s in fresh()],
              "probe":cluster8.probe_rows(syn,lex), **{k:attested_rows(k) for k in ("trigram","bigram")}}
    results={}
    for seed in (39,40,41):
        checkpoint=f"models/control8-{seed}"
        control=cluster8.read(f"mlm_control_{seed}.json")
        run=cluster8.read(f"lex_training_{seed}.json")
        assert ident(checkpoint)==control['sha256']
        for key in ["counts","steps","seed","init","batch","lr","n"]:
            assert control[key]==run[key]
        for label,rows in panels.items():
            old=previous[label]
            assert old["target_hash"]==cluster8.digest(json.dumps(
                [[cluster8.digest(s),t.start,t.end,opts,sorted(g)] for s,t,opts,g in rows]))
            r=rank_options(rows,predict(checkpoint,rows))
            rec=results.setdefault(label,{})
            rec[str(seed)]=dict(**metrics(r),ranks=r)
            print(seed,label,metrics(r),flush=True)
    comp=cluster8.connected_components(syn)
    for label,res in results.items():
        old=previous[label]
        rows=panels[label]
        control=np.array([res[str(i)]["ranks"] for i in (39,40,41)])==1
        joint=np.array([old["ranks"][f"s{i}"] for i in (39,40,41)])==1
        res["control_mean"]=float(control.mean())
        res["control_sd"]=statistics.stdev(control.mean(1))
        res["joint_mean"]=float(joint.mean())
        res["joint_sd"]=statistics.stdev(joint.mean(1))
        delta=joint.astype(float).mean(0)-control.mean(0)
        res["delta"]=float(delta.mean())
        if label!="probe":
            _,idx=np.unique([comp[t.lemma] for _,t,_,_ in rows],return_inverse=True)
            n=np.bincount(idx)
            draw=np.random.default_rng(37).integers(0,len(n),size=(10000,len(n)))
            pairs=np.bincount(idx,weights=delta)[draw].sum(1)/n[draw].sum(1)
            res["ci95"]=np.quantile(pairs,[.025,.975]).tolist()
        excluded=set(old["tokenizer"]["affected_rows"])
        res["valid_top1"]={k:sum(x==1 for i,x in enumerate(v) if i not in excluded)
                           for k,v in old["ranks"].items()}
    Path("control_eval8.json").write_text(json.dumps(results), encoding="utf8")


if __name__=="__main__":
    main()
