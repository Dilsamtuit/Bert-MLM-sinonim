from functools import lru_cache
import app
app.load_model = lru_cache(maxsize=2)(app.load_model.__wrapped__)
import json
from pathlib import Path
from app import suggest, normalize, MissingWord
from compare_sbert import compare

def rank_all(text, word):
    try:
        prior = [r[1] for r in suggest(text,word,model_name=None)]
        xl = [r[1] for r in suggest(text,word,model_name="xlm-roberta-base")]
    except MissingWord:
        return [],[],[]
    mlm,sem,_ = compare(text,word)
    orders = [prior,mlm,sem,xl]
    def rr(w):
        return sum(1/(1+r.index(w)) for r in orders if w in r)
    return xl, sorted(mlm,key=rr,reverse=True),sorted(mlm,key=lambda w:sum(r.index(w) if w in r else len(r) for r in orders))

if __name__ == "__main__":
    import sys
    if len(sys.argv)==3:
        print(rank_all(*sys.argv[1:]))
        sys.exit()
    out={}
    for key in ["digitaluz","test"]:
        out[key]=[[],[],[]]
        for line in Path("data",key+".tsv").read_text(encoding="utf-8-sig").strip().splitlines():
            t,w,g=line.split("\t")
            for ranks,preds in zip(out[key],rank_all(t,w)):
                ranks.append(next((i for i,x in enumerate(preds,1) if normalize(x) in normalize(g).split("|")),0))
        print(key,[r.count(1) for r in out[key]])
    Path("xl_final_results.json").write_text(json.dumps(out))
