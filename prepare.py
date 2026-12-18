"""Normalize and deduplicate Digitaluz documents, train lexicon-focused n-grams."""
import hashlib
import json
import re
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from corpus import DATA, words
from app import LEXICON

ROOT = DATA/"shards"
CLEAN = DATA/"clean"
APOS = str.maketrans({c:"'" for c in "‘’ʻʼ`´ʹ"})
SPACE = re.compile(r"\s+")


def clean(text):
    text = unicodedata.normalize("NFKC", text or "").lower()
    return SPACE.sub(" ", text.replace("\u200b"," ").replace("\ufeff","").translate(APOS)).strip()


def key(text):
    return hashlib.blake2b(text.encode(),digest_size=16).digest()


def normalize_file(filename):
    path = ROOT/Path(filename).name
    out = CLEAN/path.name
    fields = pa.schema([("hash",pa.binary(16)),("text",pa.string())])
    with pq.ParquetWriter(out,fields,compression="zstd",use_dictionary=False) as writer:
        for batch in pq.ParquetFile(path).iter_batches(1024,columns=["text"]):
            texts = [clean(s) for s in batch.column(0).to_pylist()]
            writer.write_table(pa.Table.from_arrays([[key(s) for s in texts],texts],schema=fields))
    return out


def train(args):
    path, keep = args
    lex = set(words(LEXICON.read_text(encoding="utf8")))
    signs = LEXICON.with_name("imo_ishora_lugati.txt")
    if signs.exists():
        lex.update(words(signs.read_text(encoding="utf-8-sig")))
    counts = Counter()
    n = 0
    output = path.with_suffix(".tmp")
    with pq.ParquetWriter(output,pa.schema([("text",pa.string())]),compression="zstd",
                          use_dictionary=False) as writer:
        for batch in pq.ParquetFile(path).iter_batches(1024,columns=["text"]):
            mask = keep[n:n+len(batch)]
            n += len(mask)
            batch = batch.filter(pa.array(mask))
            writer.write_batch(batch)
            for text in batch.column(0).to_pylist():
                tokens = ["<s>", *words(text), "</s>"]
                for i,w in enumerate(tokens):
                    if w in lex:
                        a,b = tokens[i-1],tokens[i+1]
                        counts[w] += 1
                        counts[a+" "+w] += 1
                        if b not in lex:
                            counts[w+" "+b] += 1
                        counts[a+" "+w+" "+b] += 1
    output.replace(path)
    return counts


if __name__ == "__main__":
    CLEAN.mkdir(exist_ok=True)
    rev, files = json.loads((ROOT/"manifest.json").read_text(encoding="utf8"))
    reserved = json.loads((DATA/"10000.json").read_text(encoding="utf8"))
    seen = {key(clean(t)) for t in reserved} | {key("")}
    total = kept = 0
    counts = Counter()
    with ProcessPoolExecutor(9) as pool:
        tasks = []
        for path in pool.map(normalize_file,[f[0] for f in files]):
            keep = []
            for h in pq.read_table(path,columns=["hash"]).column(0).to_pylist():
                keep.append(h not in seen)
                seen.add(h)
            total += len(keep)
            kept += sum(keep)
            print(path.name, sum(keep), flush=True)
            tasks.append(pool.submit(train,(path,keep)))
        for task in tasks:
            counts.update(task.result())
            print("distinct ngrams",len(counts),flush=True)
    stats = dict(revision=rev,bytes=sum(f[1] for f in files),documents=total,kept=kept,
                 distinct=Counter(k.count(" ")+1 for k in counts))
    print(stats)
    (DATA/"ngrams.json").write_text(json.dumps(counts,ensure_ascii=False),encoding="utf8")
    (DATA/"stats.json").write_text(json.dumps(stats),encoding="utf8")
