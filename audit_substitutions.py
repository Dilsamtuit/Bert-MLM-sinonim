"""Check each substitution against the fixed TSV labels. Do not publish raw test sentences."""
import json
from pathlib import Path
from app import MODEL, MissingWord, normalize, suggest

def read(key):
    return json.loads(Path(key + ".json").read_text(encoding="utf8"))

def assess(line, name):
    text, target, answers = line.split("\t")
    gold = set(normalize(answers).split("|"))
    try:
        values = suggest(text, target, model_name=name)
    except MissingWord:
        values = []
    rank = next((i for i, (_, w, _) in enumerate(values, 1) if normalize(w) in gold), 0)
    return rank, values

def main():
    stages = [("base", MODEL), ("step200", "models/digitaluz-mlm"), ("step400", "models/round2")]
    reports = [read("mlm_results")["before"], read("mlm_results")["after"], read("round2_results")["after"]]
    output = {}
    for key in ["digitaluz", "test"]:
        lines = Path("data", key + ".tsv").read_text(encoding="utf-8-sig").strip().splitlines()
        result = {}
        output[key] = result
        counts = [len(assess(line, None)[1]) for line in lines]
        result["candidate_counts"] = counts
        targets = [normalize(line.split("\t")[1]) for line in lines]
        print(key, "distinct", len(set(targets)), "counts", counts, flush=True)
        for (label, name), report in zip(stages, reports):
            rows = [assess(line, name) for line in lines]
            ranks = [r for r, _ in rows]
            assert [len(values) for _, values in rows] == counts
            assert ranks.count(1) == round(report[key]["top1"]*len(lines))
            assert abs(sum(1/r for r in ranks if r)/len(lines) - report[key]["mrr"]) < 1e-7
            grouped = {}
            for target, rank in zip(targets, ranks):
                grouped.setdefault(target, []).append(rank == 1)
            macro = sum(sum(v)/len(v) for v in grouped.values()) / len(grouped)
            result[label] = {"ranks": ranks, "macro_top1": macro}
            print(label, ranks, "macro", round(macro, 5), "multiple",sum(r==1 and c>1 for r,c in zip(ranks,counts)))
            if key == "digitaluz":
                scores = {str(i+1): {w:round(s,5) for s,w,_ in values}
                          for i, (r,values) in enumerate(rows) if targets[i] == "katta"}
                result[label]["katta"] = scores
                print(scores)
            if label == "step200":
                print([values[0][2] if values else '-' for rank,values in rows][:6])
    Path("substitution_results.json").write_text(json.dumps(output, indent=2), encoding="utf8")

if __name__ == "__main__":
    main()
