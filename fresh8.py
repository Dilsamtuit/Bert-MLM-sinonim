"""Rebuild an additional, disjoint Digitaluz original-form recovery panel.

Run from the project directory. The local index contains locations and hashes
only. Public aggregates identify the order of items without publishing text.
"""
import hashlib
import json
import re
from collections import Counter
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq

from morphology import Dictionary, dictionaries, norm, restore
from stream8 import items, lemma, lex, revision, root, samples, words

INDEX = Path("data/fresh_ids.json")
REPORT = Path("fresh8.json")
PREVIOUS = Path("data/ids8.json")
PROBES = Path("data/digitaluz.tsv")
LIMIT, CAP = 20_000, 400
ACCEPTANCE = "dunyo sportining rivojlanib borish tendensiyasida"
SYN = dictionaries()[0]
TARGETS = Dictionary(SYN)


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalized(text):
    return " ".join(words(norm(text)))


def recovery_case(sentence):
    """Use the same first target and closed candidate set as validate8.py."""
    target = next((t for t in TARGETS.scan(sentence) if t.route != "unknown"), None)
    if target is None:
        return None
    choices = sorted({restore(w, target.affixes[0])
                      for w in SYN[target.lemma] | {target.lemma}})
    gold = norm(target.surface)
    if len(choices) < 2 or gold not in choices:
        return None
    return sentence, target, choices, [gold]


def records(shard):
    name, size, _ = items[shard]
    path = root / Path(name).name
    if path.stat().st_size != size:
        raise ValueError(f"Source size mismatch in {name}")
    source = pq.ParquetFile(path)
    for batch in source.iter_batches(512, columns=["id", "text"]):
        yield from zip(*(col.to_pylist() for col in batch.columns))


def segments(text):
    return re.split(r"(?<=[.!?])\s+", (text or "")[:1800])


def previous():
    expected = json.loads(PREVIOUS.read_text(encoding="utf8"))
    old_ids, old_hashes, recovered = set(), set(), {}
    for shard, doc, s, _ in samples():
        old_ids.add(doc)
        old_hashes.add(sha(normalized(s)))
        if shard >= 60:
            recovered[doc] = sha(s)
    if expected != recovered:
        raise ValueError("Run audit8.py first and verify the original panel.")
    return old_ids, old_hashes


def fingerprint(rows):
    return sha(json.dumps(rows, separators=(",", ":")))


def build():
    prior_ids, prior_hashes = previous()
    probes = [line.partition("\t")[0] for line in
              PROBES.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    forbidden = [normalized(s) for s in probes] + [ACCEPTANCE]
    seen_ids, seen_hashes = set(), set()
    rows, by_shard = [], {}
    lemmas, routes = Counter(), Counter()
    for shard in range(60, len(items)):
        stats = Counter(scanned=0, selected=0)
        for number, (doc, raw) in enumerate(islice(records(shard), LIMIT)):
            stats["scanned"] += 1
            if doc in prior_ids or doc in seen_ids:
                stats["excluded_id"] += 1
                continue
            if not raw or any(probe in raw for probe in probes):
                continue
            for k, s in enumerate(segments(raw)):
                if not 50 <= len(s) <= 240 or re.search("[а-яА-Я]", s):
                    continue
                t = words(s)
                if not 9 <= len(t) <= 32 or sum(w.isalpha() for w in t) < 8:
                    continue
                if not any(lemma(w)[0] in lex for w in t):
                    continue
                key = normalized(s)
                digest = sha(key)
                if digest in prior_hashes or digest in seen_hashes:
                    stats["excluded_text"] += 1
                    continue
                if any(p in key for p in forbidden):
                    continue
                case = recovery_case(s)
                if case is None:
                    continue
                target = case[1]
                rows.append([shard, number, k, doc, sha(s)])
                lemmas[target.lemma] += 1
                routes[target.route] += 1
                seen_ids.add(doc)
                seen_hashes.add(digest)
                stats["selected"] += 1
                break
            if stats["selected"] == CAP:
                break
        by_shard[shard] = dict(stats)
        print(shard, stats, flush=True)
    if not rows or len(seen_ids) != len(rows) or len(seen_hashes) != len(rows):
        raise ValueError("Empty panel or duplicate item.")
    result = dict(revision=revision, n=len(rows), shard_cap=CAP,
                  scan_limit=LIMIT, by_manifest_index=by_shard,
                  distinct_target_lemmas=len(lemmas), routes=dict(routes),
                  previous_ids=len(prior_ids), previous_hashes=len(prior_hashes),
                  probe_sentences=len(probes), shared_ids=len(prior_ids & seen_ids),
                  shared_normalized_texts=len(prior_hashes & seen_hashes),
                  index_sha256=fingerprint(rows))
    INDEX.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf8")
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    return result


def fresh():
    """Stream verified (document ID, original text) pairs in manifest order."""
    if not INDEX.exists() or not REPORT.exists():
        build()
    report = json.loads(REPORT.read_text(encoding="utf8"))
    rows = json.loads(INDEX.read_text(encoding="utf8"))
    if (report["revision"] != revision or len(rows) != report["n"]
            or fingerprint(rows) != report["index_sha256"]):
        raise ValueError("Rebuild the fresh index with python fresh8.py.")
    it = iter(rows)
    row = next(it, None)
    for shard in range(60, len(items)):
        if row is None or row[0] != shard:
            continue
        for number, (doc, raw) in enumerate(records(shard)):
            if number != row[1]:
                continue
            s = segments(raw)[row[2]]
            if doc != row[3] or sha(s) != row[4]:
                raise ValueError(f"Document or text changed at {shard}/{number}")
            yield doc, s
            row = next(it, None)
            if row is None or row[0] != shard:
                break
    if row is not None:
        raise ValueError("Incomplete replay of the additional panel.")


if __name__ == "__main__":
    report = build()
    replayed = sum(1 for _, s in fresh() if recovery_case(s) is not None)
    if replayed != report["n"]:
        raise ValueError("Replay mismatch")
    print(f"Verified {replayed} new Digitaluz sentences.")
