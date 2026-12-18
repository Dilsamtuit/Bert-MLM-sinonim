import argparse
import json
import time
from pathlib import Path
from app import suggest, load_model, normalize, MODEL, MissingWord


def evaluate(lines, model, wide=False):
    if model:
        load_model(model)
    ranks = []
    sizes = []
    covered = 0
    start = time.perf_counter()
    for line in lines:
        text, word, answers = line.split("\t")
        gold = set(normalize(answers).split("|"))
        try:
            rows = suggest(text, word, model_name=model, wide=wide)
        except MissingWord:
            rows = []
        covered += bool(rows)
        sizes.append(len(rows))
        ranks.append(next((i for i, (_, w, _) in enumerate(rows, 1)
                           if normalize(w) in gold), 0))
    n = len(ranks)
    return dict(n=n, coverage=covered/n, max_candidates=max(sizes),
                **{f"top{k}": sum(0 < r <= k for r in ranks)/n for k in (1,3,5,10)},
                mrr=sum(1/r for r in ranks if r)/n,
                ms_per_query=1000*(time.perf_counter()-start)/n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, default=Path("data/test.tsv"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    lines = args.file.read_text(encoding="utf-8-sig").strip().splitlines()
    for name in ([None] if args.offline else [None, "unigram", "bigram", "trigram", args.model]):
        print(json.dumps({name or "dictionary": evaluate(lines, name, args.wide)}), flush=True)
