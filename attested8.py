"""Audit alternate forms only, using disjoint Digitaluz documents as evidence.

This is a local co-occurrence proxy. An attested alternative need not preserve
meaning, and absence of evidence does not make an alternative incorrect.
Run after audit8.py and fresh8.py. No model or training shard is read here.
"""
from collections import Counter
from itertools import islice
import json
from pathlib import Path

from fresh8 import INDEX, REPORT, fingerprint, records
from held8 import held
from morphology import Dictionary, TOKEN, dictionaries, norm, restore
from stream8 import revision


OUTPUT = Path("attested8.json")
LIMIT, CHARS = 20_000, 10_000
SYN = dictionaries()[0]
LEXICON = Dictionary(SYN)


def queries():
    """Recreate every eligible occurrence, with no source form in the choices."""
    pool = dict(held())
    if len(pool) != 1404:
        raise ValueError("Incomplete held8 panel")
    query = []
    stats = Counter(documents=len(pool))
    for doc, sentence in pool.items():
        tokens = list(LEXICON.scan(sentence))
        for i, token in enumerate(tokens):
            if token.route == "unknown":
                continue
            stats["targets"] += 1
            if (len(token.affixes) != 1 or
                    restore(token.lemma, token.affixes[0]) != norm(token.surface)):
                continue
            opts = sorted({restore(w, token.affixes[0]) for w in SYN[token.lemma]
                           if w != token.lemma} - {norm(token.surface)})
            if len(opts) < 2 or not all(TOKEN.fullmatch(w) for w in opts):
                continue
            stats["two_or_more_others"] += 1
            if i == 0 or i + 1 == len(tokens):
                continue
            left, right = tokens[i-1], tokens[i+1]
            if not (sentence[left.end:token.start].isspace() and
                    sentence[token.end:right.start].isspace()):
                continue
            query.append((doc, sentence, token, opts, norm(left.surface), norm(right.surface)))
    stats["eligible"] = len(query)
    return pool, query, dict(stats)


def query_hash(query):
    # Hash the complete contexts and option order but never serialize source text to disk.
    return fingerprint([[doc, s, t.start, t.end, opts, left, right]
                        for doc, s, t, opts, left, right in query])


def evidence(query, excluded):
    """Count literal normalized matches, rejecting punctuation across each link."""
    left_pairs, right_pairs, triples = set(), set(), set()
    for _, _, _, options, left, right in query:
        for word in options:
            left_pairs.add((left, word))
            right_pairs.add((word, right))
            triples.add((left, word, right))
    candidates = {w for _, w in left_pairs}
    lc, rc, tc = Counter(), Counter(), Counter()
    seen = set()
    by_shard = {}
    for shard in range(60, 66):
        stats = Counter()
        for doc, raw in islice(records(shard), LIMIT):
            stats["scanned"] += 1
            if doc in excluded:
                stats["excluded"] += 1
                continue
            if not raw or doc in seen:
                stats["empty_or_duplicate"] += 1
                continue
            seen.add(doc)
            stats["used"] += 1
            text = norm(raw[:CHARS])
            prev = left_match = None
            end = 0
            for match in TOKEN.finditer(text):
                cur = match[0]
                previous_left = left_match
                left_match = None
                if (cur in candidates or prev in candidates) and text[end:match.start()].isspace():
                    pair = (prev, cur)
                    if pair in left_pairs:
                        lc[pair] += 1
                        left_match = prev
                    if pair in right_pairs:
                        rc[pair] += 1
                        key = previous_left, prev, cur
                        if key in triples:
                            tc[key] += 1
                prev, end = cur, match.end()
        by_shard[shard] = dict(stats)
        print(shard, stats, flush=True)
    return tc, lc, rc, by_shard


def select(counts):
    """Primary and secondary strata are disjoint at the target occurrence level."""
    exact = [i for i, (n, _, _) in enumerate(counts) if n]
    either = [i for i, (_, l, r) in enumerate(counts) if l or r]
    endpoint, hit = ("trigram", exact) if exact else ("bigram", either)
    if not hit:
        return "unsupported", []
    if len(hit) == len(counts):
        return "all_" + endpoint, []
    return endpoint, hit


def build():
    pool, query, stats = queries()
    panel = json.loads(INDEX.read_text(encoding="utf-8"))
    fresh = json.loads(REPORT.read_text(encoding="utf-8"))
    if fresh["revision"] != revision or fingerprint(panel) != fresh["index_sha256"]:
        raise ValueError("Rebuild fresh8.py before the audit")
    excluded = set(pool) | {row[3] for row in panel}
    tc, lc, rc, shards = evidence(query, excluded)
    labels = []
    distribution = Counter()
    summaries = {}
    for doc, sentence, token, options, left, right in query:
        counts = [[tc[left, w, right], lc[left, w], rc[w, right]] for w in options]
        endpoint, hit = select(counts)
        distribution[endpoint] += 1
        labels.append(counts)
        if hit:
            entry = summaries.setdefault(endpoint, dict(docs=set(), lemmas=set(), options=0,
                                                        supported=0, chance=0, n=0))
            entry["docs"].add(doc)
            entry["lemmas"].add(token.lemma)
            entry["options"] += len(options)
            entry["supported"] += len(hit)
            entry["chance"] += len(hit) / len(options)
            entry["n"] += 1
    for entry in summaries.values():
        entry["docs"] = len(entry["docs"])
        entry["lemmas"] = len(entry["lemmas"])
        entry["chance"] /= entry["n"]
    meta = dict(revision=revision, documents_per_shard=LIMIT, characters_per_document=CHARS,
                queries=stats, excluded_ids=len(excluded), fresh_index_sha256=fingerprint(panel),
                evidence_by_shard=shards, query_sha256=query_hash(query),
                distribution=dict(distribution), summaries=summaries,
                count_order=["trigram", "left_bigram", "right_bigram"],
                counts_sha256=fingerprint(labels))
    OUTPUT.write_text(json.dumps(dict(meta, counts=labels), separators=(",", ":")) + "\n",
                      encoding="utf-8")
    return meta


def rows(endpoint="trigram"):
    """Return validate8.measure input rows. The answers are corpus proxies only."""
    if endpoint not in {"trigram", "bigram"}:
        raise ValueError("Choose trigram or bigram")
    data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    _, query, _ = queries()
    if (revision != data["revision"] or query_hash(query) != data["query_sha256"] or
            fingerprint(data["counts"]) != data["counts_sha256"]):
        raise ValueError("Changed texts, options or counts. Rebuild attested8.py.")
    result = []
    for (_, sentence, token, options, _, _), counts in zip(query, data["counts"], strict=True):
        group, indices = select(counts)
        if group == endpoint:
            result.append((sentence, token, options, [options[k] for k in indices]))
    return result


if __name__ == "__main__":
    report = build()
    print(json.dumps(report, indent=2), flush=True)
    for group in ["trigram", "bigram"]:
        if len(rows(group)) != report["distribution"].get(group, 0):
            raise ValueError("Replay failed")
