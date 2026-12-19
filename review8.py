"""Make a blinded local review sheet from the extra Digitaluz panel.

The blank sheet contains real source contexts and unranked candidate words.
Use only aggregate statistics for publication. No source sentences enter Git.
"""
import csv
import hashlib
import io
import random
import re
from collections import Counter
from pathlib import Path
from fresh8 import fresh, recovery_case

OUT = Path("data/blind_review_uz.tsv")
HEADERS = ["ID", "Asl gap", "Nishon", "Boshlanish", "Muqobil",
           "Ma’no (0/1/?)", "Grammatika (0/1/?)", "Tabiiylik (0/1/?)", "Izoh"]


def cell(value):
    value = str(value).replace("\t"," ").replace("\n"," ").replace("\r"," ")
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def rows():
    pool=[]
    for _,text in fresh():
        _,t,options,gold=recovery_case(text)
        alternatives=sorted(set(options)-set(gold))
        if len(alternatives)>=2 and not re.search(r"[\r\n\t]",text):
            pool.append((text,t,alternatives))
    rng=random.Random(42)
    rng.shuffle(pool)
    selected=Counter()
    total=0
    for text,t,options in pool:
        if selected[t.lemma]>=8:
            continue
        selected[t.lemma]+=1
        total+=1
        rng.shuffle(options)
        uid=hashlib.sha256(f"{text}|{t.start}".encode()).hexdigest()[:16]
        for opt in options:
            if t.surface[0].isupper():
                opt=opt.capitalize()
            yield [uid,cell(text),cell(t.surface),t.start,cell(opt),"","","",""]
        if total>=200:
            return


if __name__=="__main__":
    values=list(rows())
    buf=io.StringIO(newline="")
    csv.writer(buf,delimiter="\t").writerows([HEADERS,*values])
    payload=buf.getvalue().encode("utf-8-sig")
    if OUT.exists() and OUT.read_bytes()!=payload:
        raise FileExistsError("Existing review sheet differs. Preserve any ratings before regenerating.")
    if not OUT.exists():
        OUT.write_bytes(payload)
    print(OUT,len({r[0] for r in values}),"occurrences,",len(values),"candidates")
