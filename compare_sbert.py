import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModel
from app import suggest, normalize, MissingWord

name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
tok = AutoTokenizer.from_pretrained(name)
enc = AutoModel.from_pretrained(name).cuda().eval()

@torch.no_grad()
def compare(text, word):
    try:
        rows = suggest(text, word, model_name="models/digitaluz-mlm")
    except MissingWord:
        return [[], [], []]
    inputs = tok([text]+[r[2] for r in rows], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
    hidden = enc(**inputs).last_hidden_state
    mask = inputs.attention_mask.unsqueeze(-1)
    vectors = (hidden*mask).sum(1)/mask.sum(1)
    scores = torch.cosine_similarity(vectors[:1], vectors[1:]).tolist()
    order = sorted(range(len(rows)), key=scores.__getitem__, reverse=True)
    hybrid = sorted(range(len(rows)), key=lambda i: i+order.index(i))
    return [[rows[i][1] for i in idx] for idx in (range(len(rows)), order, hybrid)]

if __name__ == "__main__":
    output = {}
    for dataset in ["digitaluz","test"]:
        stats = {k:[] for k in ("mlm","sbert","hybrid")}
        for line in Path("data",dataset+".tsv").read_text(encoding="utf-8-sig").strip().splitlines():
            t,w,g = line.split("\t")
            for key, preds in zip(stats,compare(t,w)):
                stats[key].append(next((i for i,x in enumerate(preds,1) if normalize(x) in normalize(g).split("|")),0))
        output[dataset] = stats
        print(dataset,stats)
    Path("sbert_results.json").write_text(json.dumps(output))
