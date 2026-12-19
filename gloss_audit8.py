"""End-to-end coverage audit. Count source words, never uppercase output strings."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from fresh8 import fresh
from held8 import held
from morphology import TOKEN
from gloss8 import GlossEngine, POLICY
from gloss_policy import render

EXAMPLE = "Dunyo sportining rivojlanib borish tendensiyasida"
EXPECTED = "DUNYO SPORT RIVOJLANISH DAVOM ETISH YO‘NALISHI"


def evaluate(engine, sentences):
    count = Counter()
    matched = []
    for sentence in sentences:
        result = engine.translate(sentence)
        units = []
        for row, out in zip(result["tokens"],result["glosses"],strict=True):
            a,b = row["span"]
            assert sentence[a:b] == row["surface"]
            width = len(list(TOKEN.finditer(row["surface"])))
            if row["route"]=="fingerspell":
                assert row["gloss"] is None and out == row["surface"].lower()
                assert "".join(row["letters"]) == out
            else:
                assert row["gloss"] in engine.idx and out==render(row["gloss"])
            count[row["route"]] += width
            units.extend([int(row["gloss"] is not None)]*width)
        assert len(units)==len(list(TOKEN.finditer(sentence)))
        matched.extend(units)
    return dict(routes=dict(count),words=len(matched),matched=sum(matched),
                heads=len(engine.heads)),matched


def main():
    panels = dict(original=[s for _,s in held()],fresh=[s for _,s in fresh()])
    report = {}
    baseline = {}
    for label,model,policy in [("legacy","models/mlm8",None),
                               ("trained","models/lex8-39",None),
                               ("project","models/lex8-39",POLICY)]:
        engine=GlossEngine(checkpoint=model,policy=policy)
        print(label,engine.translate(EXAMPLE)["gloss_text"],flush=True)
        section = {}
        for name, sentences in panels.items():
            result, matches = evaluate(engine,sentences)
            if label=="legacy":
                baseline[name]=matches
            result["gains"]=sum(a<b for a,b in zip(baseline[name],matches,strict=True))
            result["losses"]=sum(a>b for a,b in zip(baseline[name],matches,strict=True))
            print(name,result,flush=True)
            section[name]=result
        report[label]=section
    for label, eng in (("full",engine),("light",GlossEngine(light=True))):
        result = eng.translate(EXAMPLE)
        assert result["gloss_text"]==EXPECTED
        report[label]=dict(output=result["gloss_text"],routes=[t["route"] for t in result["tokens"]])
    report["policy_sha256"]=hashlib.sha256(POLICY.read_text(encoding="utf-8-sig").replace("\r\n","\n").encode()).hexdigest()
    Path("gloss_audit8.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
