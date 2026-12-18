"""Local Digitaluz sample and smoothed bigram model."""
from collections import Counter
from pathlib import Path
import json
import math
import re
import time

DATA = Path(__file__).with_name("data")
URL = "https://datasets-server.huggingface.co/rows"
SOURCE = "Digitaluz/uzbek-language-corpus"


def words(text):
    return re.findall(r"\w+(?:'\w+)*", text.lower().replace("ʻ", "'").replace("ʼ", "'")
                      .replace("‘", "'").replace("’", "'"))


def fit(documents):
    counts = Counter()
    for doc in documents:
        tokens = ["<s>", *words(doc), "</s>"]
        counts.update(tokens)
        counts.update(a+" "+b for a, b in zip(tokens, tokens[1:]))
    return counts


def rank(counts, left, word, right, model="bigram"):
    a = (words(left) or ["<s>"])[-1]
    b = words(word)[0]
    c = (words(right) or ["</s>"])[0]
    if model == "unigram":
        return math.log1p(counts.get(b,0))
    if model == "trigram":
        return math.log1p(counts.get(f"{a} {b} {c}",0))
    return (math.log(counts.get(a+" "+b, 0)+0.1)
            + math.log(counts.get(b+" "+c, 0)+0.1)
            - math.log(counts.get(b, 0)+1000))


def download(offset):
    import requests
    path = DATA / f"{offset}.json"
    if not path.exists():
        response = requests.get(URL, params=dict(dataset=SOURCE, config="default", split="train",
                                                 offset=offset, length=100), timeout=60)
        response.raise_for_status()
        rows = response.json()["rows"]
        path.write_text(json.dumps([r["row"]["text"] for r in rows], ensure_ascii=False),
                        encoding="utf8")
        time.sleep(.25)
    return json.loads(path.read_text(encoding="utf8"))


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    test = set(download(10000))
    docs = set()
    for offset in range(20000, 22000, 100):
        docs.update(download(offset))
    docs -= test
    counts = fit(docs)
    (DATA/"counts.json").write_text(json.dumps(counts, ensure_ascii=False), encoding="utf8")
    print(len(docs), "training documents,", len(test), "reserved")
