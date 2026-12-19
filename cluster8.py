"""Post-hoc count controls and paired cluster intervals for the saved Digitaluz ranks.

Run from the project directory with python cluster8.py. No model is trained or
queried here. All frequencies are recomputed from the Stage 1 training split.
"""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from app import candidates
from corpus import words
from held8 import held
from morphology import Dictionary, TOKEN, dictionaries, norm, restore
from stream8 import grams, samples

SEED = 37
DRAWS = 10_000
# Original held() order, text hashes, target offsets, lemmas and candidate lists.
ROW_HASH = "3b19f014c0520507b06f07713334ccb9ecad47dab6c9f498cf1ec524138b4f88"
PROBE_HASH = "636a9e77541b75aaa75b94fcf63f6c974ce9b9e64c7729e06d9eeea070f95bd6"
SYSTEMS = ("unigram", "context", "context_then_unigram", "stage1", "stage2")


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read(name):
    return json.loads(Path(name).read_text(encoding="utf-8-sig"))


def recovery_rows(syn, lex):
    # Mirror validate8.py. A change in row order would invalidate the pairing.
    ids = read("data/ids8.json")
    rows, keys = [], []
    for doc, s in held():
        t = next((x for x in lex.scan(s) if x.route != "unknown"), None)
        if t is None:
            continue
        opts = sorted({restore(w, t.affixes[0]) for w in syn[t.lemma] | {t.lemma}})
        if norm(t.surface) in opts and len(opts) > 1:
            keys.append([doc, digest(s), t.start, t.end, t.lemma, opts])
            rows.append((s, t, opts, {norm(t.surface)}))
    fingerprint = digest(json.dumps(keys, separators=(",", ":")))
    if ([k[0] for k in keys] != list(ids) or len(rows) != 1404
            or fingerprint != ROW_HASH):
        raise ValueError("Recovery row identity or candidate order changed")
    return rows


def probe_rows(syn, lex):
    rows = []
    for line in Path("data/digitaluz.tsv").read_text(encoding="utf-8-sig").splitlines():
        s, w, answers = line.split("\t")
        t = next(x for x in lex.scan(s) if x.lemma == norm(w))
        rows.append((s, t, sorted(syn[t.lemma]), set(norm(answers).split("|"))))
    keys = [[digest(s), t.start, t.end, t.lemma, opts, sorted(g)] for s, t, opts, g in rows]
    if len(rows) != 18 or digest(json.dumps(keys, separators=(",", ":"))) != PROBE_HASH:
        raise ValueError("Substitution probes, candidate order or labels changed")
    return rows


def training_counts(held_out):
    forbidden = {tuple(words(s)) for s, *_ in held_out}
    counts = Counter()
    passages = 0
    for shard, _, _, tokens in samples():
        if shard >= 60:
            break
        if tuple(tokens) in forbidden:
            raise ValueError("Training fragment duplicated in evaluation")
        counts.update(grams(tokens))
        passages += 1
    if passages != read("training8.json")["n"]:
        raise ValueError("Training set size changed")
    return counts, passages


def controls(row, counts):
    s, target, opts, gold = row
    tokens = [norm(x.group()) for x in TOKEN.finditer(s)]
    i = len(list(TOKEN.finditer(s[:target.start])))
    left = tokens[i - 1] if i else "<s>"
    right = tokens[i + 1] if i + 1 < len(tokens) else "</s>"

    def unigram(c):
        return counts[c,]

    def context(c):
        return (0.25 * math.log1p(counts[left, c])
                + 0.25 * math.log1p(counts[c, right])
                + 0.50 * math.log1p(counts[left, c, right]))

    # max breaks residual ties by the original sorted candidate order.
    keys = [unigram, context, lambda c: (context(c), unigram(c))]
    local = list(map(context, opts))
    tied = local.count(max(local)) > 1
    return [max(opts, key=f) in gold for f in keys], tied


def connected_components(syn):
    # Overlapping synonym lists share a cluster, including through unobserved words.
    labels = {}
    for seed in sorted(syn):
        pending = [seed]
        while pending:
            w = pending.pop()
            if w not in labels:
                labels[w] = seed
                pending.extend(syn[w])
    return labels


def summarize(hits):
    return {"n": len(hits), "top1": dict(zip(SYSTEMS, hits.sum(0).tolist()))}


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def clustered(hits, labels):
    names, indices, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    sums = np.zeros((len(names), len(SYSTEMS)), dtype=int)
    np.add.at(sums, indices, hits)
    means = sums / sizes[:, None]
    out = {"clusters": len(names), "macro": dict(zip(SYSTEMS, means.mean(0).tolist()))}
    delta = sums[:, -1] - sums[:, -2]
    out["improved_equal_worse"] = [int((delta > 0).sum()), int((delta == 0).sum()),
                                   int((delta < 0).sum())]
    leave_one_out = (delta.sum() - delta) / (sizes.sum() - sizes)
    out["leave_one_out_micro_delta_range"] = [leave_one_out.min(), leave_one_out.max()]
    # Sample clusters with replacement. Keep every paired outcome within a draw.
    sampled = np.random.default_rng(SEED).integers(len(names), size=(DRAWS, len(names)))
    den = sizes[sampled].sum(1)
    for ref in ("stage1", "context_then_unigram"):
        gap = sums[:, -1] - sums[:, SYSTEMS.index(ref)]
        out["stage2_minus_" + ref] = {
            "micro": float(gap.sum() / sizes.sum()),
            "micro_ci95": interval(gap[sampled].sum(1) / den),
            "macro": float((gap / sizes).mean()),
            "macro_ci95": interval((gap / sizes)[sampled].mean(1)),
        }
    return out


def evaluate(rows, counts, saved, key):
    a, b = [saved["models/" + model][key] for model in ("mlm8", "span8")]
    hits, tied = [], []
    for row, r1, r2 in zip(rows, a, b, strict=True):
        if not (1 <= r1 <= len(row[2]) and 1 <= r2 <= len(row[2])):
            raise ValueError("Inconsistent candidate count or rank")
        controls_hit, tie = controls(row, counts)
        hits.append([*controls_hit, r1 == 1, r2 == 1])
        tied.append(tie)
    hits = np.array(hits, dtype=int)
    report = summarize(hits)
    report["tied_on_context"] = summarize(hits[np.array(tied)])
    return hits, report


def probe_report(rows, counts, saved):
    hits, report = evaluate(rows, counts, saved, "alternative")
    # A probe is discriminating if it has at least one unaccepted option.
    mask = np.array([bool(set(opts) - gold) for _, _, opts, gold in rows])
    report["discriminating"] = summarize(hits[mask])
    ranks = read("evaluation8.json")["synonym_ranks"]
    other = {
        "dictionary_order": [norm(candidates(t.lemma)[0]) in g for _, t, _, g in rows],
        "sequential_stage1": np.array(ranks[0]) == 1,
        "sentence_encoder": np.array(ranks[3]) == 1,
        "rank_fusion": np.array(ranks[4]) == 1,
    }
    for name, correct in other.items():
        report["top1"][name] = int(np.sum(correct))
        report["discriminating"]["top1"][name] = int(np.array(correct)[mask].sum())
    return report


def main():
    syn, _ = dictionaries()
    lex = Dictionary(syn)
    rows, probe = recovery_rows(syn, lex), probe_rows(syn, lex)
    counts, n = training_counts(rows + probe)
    saved = read("validated8.json")
    hits, results = evaluate(rows, counts, saved, "ranks")
    substitution = probe_report(probe, counts, saved)
    for stage, model in (("stage1", "mlm8"), ("stage2", "span8")):
        for report, task in ((results, "recovery"), (substitution, "synonyms")):
            if report["top1"][stage] != saved["models/" + model][task]["top1"]:
                raise ValueError("Top-1 does not match the saved ranks")
    lemmas = [t.lemma for _, t, _, _ in rows]
    lemma_freq = Counter(lemmas)
    if dict(lemma_freq) != read("mdpi_diagnostics.json")["targets"]:
        raise ValueError("Selected lemma totals changed")
    components = connected_components(syn)
    results["lemma"] = clustered(hits, lemmas)
    results["synonym_component"] = clustered(hits, [components[w] for w in lemmas])
    # Descriptive bands, based on exact surface occurrences of the target lemma
    # in training. Inflected forms are not pooled into these counts.
    freq = np.array([counts[w,] for w in lemmas])
    results["train_lemma_surface_frequency"] = {
        "0-10": summarize(hits[freq <= 10]),
        "11-100": summarize(hits[(freq > 10) & (freq <= 100)]),
        "101+": summarize(hits[freq > 100]),
    }
    ordered = sorted(lemma_freq, key=lambda w: (-lemma_freq[w], w))
    results["exclude_most_frequent_test_lemmas"] = {
        str(k): summarize(hits[~np.isin(lemmas, ordered[:k])]) for k in (2, 10)
    }
    output = {
        "train_passages": n,
        "recovery_rows_sha256": ROW_HASH,
        "probe_rows_sha256": PROBE_HASH,
        "bootstrap": {"draws": DRAWS, "seed": SEED, "method": "paired cluster percentile"},
        "recovery": results,
        "substitution": substitution,
    }
    Path("cluster8.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(results["top1"], substitution["top1"])


if __name__ == "__main__":
    main()
