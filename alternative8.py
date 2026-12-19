"""Alternative-only ranking against disjoint co-occurrence evidence and the local probe."""
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModel

import attested8
from lex_eval8 import MODELS, predict, compare, cluster8, syn, lex, variants
from gloss8 import ENCODER
from app import hub_options


@torch.inference_mode()
def semantic(rows):
    tok = AutoTokenizer.from_pretrained(ENCODER, **hub_options(ENCODER))
    enc = AutoModel.from_pretrained(ENCODER, **hub_options(ENCODER)).to(
        "cuda" if torch.cuda.is_available() else "cpu").eval()
    scores = []
    for i in range(0,len(rows),12):
        group = rows[i:i+12]
        texts = [v for s,t,opts,_ in group for v in [s,*variants(s,t,opts)]]
        x = tok(texts,padding=True,truncation=True,max_length=128,return_tensors="pt").to(enc.device)
        mask = x.attention_mask.unsqueeze(-1)
        z = torch.nn.functional.normalize((enc(**x).last_hidden_state*mask).sum(1)/mask.sum(1))
        scores.extend((v[1:]@v[0]).tolist() for v in z.split([len(r[2])+1 for r in group]))
    return scores


if __name__=="__main__":
    panels = {k:attested8.rows(k) for k in ("trigram","bigram")}
    panels["probe"] = cluster8.probe_rows(syn,lex)
    results = {}
    for label, rows in panels.items():
        scores = {"alphabetical":[[0]*len(r[2]) for r in rows],
                  "sbert":semantic(rows)}
        diagnostics = {}
        for key,path in MODELS.items():
            scores[key]=predict(path,rows,diagnostics)
        for seed in (39,40,41):
            name=f"s{seed}"
            scores[name+"_sem"]=[[a+2*b for a,b in zip(v,h)]
                                for v,h in zip(scores[name],scores["sbert"])]
        result = compare(rows,scores)
        result["tokenizer"]=diagnostics
        result["choice_rows"]={name:sum(r==1 for r,row in zip(ranks,rows) if set(row[2])-set(row[3]))
                               for name,ranks in result["ranks"].items()}
        results[label]=result
        print(label,{k:m["top1"] for k,m in result["models"].items()},diagnostics,flush=True)
    Path("alternative8.json").write_text(json.dumps(results),encoding="utf-8")
