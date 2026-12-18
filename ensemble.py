from pathlib import Path
import json
from app import suggest, normalize, MissingWord
from compare_sbert import compare

def recommend(text, word):
    try:
        prior = [r[1] for r in suggest(text, word, model_name=None)]
    except MissingWord:
        return []
    mlm, semantic, _ = compare(text, word)
    return sorted(mlm, key=lambda w: prior.index(w)+mlm.index(w)+semantic.index(w))

if __name__ == "__main__":
    result = {}
    for dataset in ["digitaluz", "test"]:
        ranks = []
        for line in Path("data",dataset+".tsv").read_text(encoding="utf-8-sig").strip().splitlines():
            text, word, gold = line.split("\t")
            candidates = recommend(text, word)
            ranks.append(next((i for i,w in enumerate(candidates,1) if normalize(w) in normalize(gold).split("|")),0))
        result[dataset]=ranks
        print(dataset, ranks, ranks.count(1))
    Path("ensemble_results.json").write_text(json.dumps(result))
