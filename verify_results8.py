"""Audit published JSON with the Python standard library, without private files.

Run python verify_results8.py. Checks consistency of recorded measurements.
Input labels, checkpoint files and per-item cluster IDs are not public, so
inference, macro averages and bootstrap draws cannot be replayed here.
"""
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = (39, 40, 41)


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8-sig"))


def check(condition, where):
    if not condition:
        raise ValueError(f"Inconsistent data in {where}")


def close(actual, expected, where):
    check(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10),
          f"{where} ({actual} vs {expected})")


def training():
    for name in ("training8", "span_training8"):
        d = read(name)
        check(d["steps"] == len(d["loss"]) == math.ceil(d["n"] / 32)
              and all(math.isfinite(x) and x >= 0 for x in d["loss"]), name)
    digests = set()
    reference = None
    for seed in SEEDS:
        paired = [read(f"{tag}_{seed}") for tag in ("lex_training", "mlm_control")]
        for run in paired:
            meta = [run[k] for k in ("init", "counts", "n", "steps", "batch", "lr")]
            if reference is None:
                reference = meta
            losses = run["losses_mlm_rank"]
            check(run["seed"] == seed and meta == reference and run["init"] == "models/span8"
                  and sum(run["counts"].values()) == run["n"]
                  and len(losses) == run["steps"] == math.ceil(run["n"] / run["batch"])
                  and all(len(p) == 2 and all(math.isfinite(x) and x >= 0 for x in p)
                          for p in losses), f"training seed {seed}")
            check(re.fullmatch("[0-9a-f]{64}", run["sha256"]), "checkpoint hash format")
            digests.add(run["sha256"])
        check(paired[0]["losses_mlm_rank"][0] == paired[1]["losses_mlm_rank"][0],
              f"first batch for seed {seed}")
    check(len(digests) == 2 * len(SEEDS), "distinct trained checkpoints")


def data_checks(fresh, evidence, cluster):
    revision, shards = read("digitaluz_manifest")
    check(revision == fresh["revision"] == evidence["revision"] and len(shards) == 66
          and sum(x[1] for x in shards) == 8006337745, "manifest")
    n = cluster["recovery"]["n"]
    check(cluster["train_passages"] == read("training8")["n"]
          and fresh["previous_ids"] == fresh["previous_hashes"] == n + cluster["train_passages"]
          and fresh["shared_ids"] == fresh["shared_normalized_texts"] == 0
          and fresh["probe_sentences"] == cluster["substitution"]["n"]
          and sum(x["selected"] for x in fresh["by_manifest_index"].values())
          == sum(fresh["routes"].values()) == fresh["n"], "fresh partition")
    check(evidence["fresh_index_sha256"] == fresh["index_sha256"]
          and evidence["queries"]["documents"] == n
          and evidence["excluded_ids"] == n + fresh["n"]
          and evidence["queries"]["eligible"] == len(evidence["counts"]), "evidence partition")
    for shard, d in evidence["evidence_by_shard"].items():
        check(d["scanned"] == d["used"] + d["excluded"] + d.get("empty_or_duplicate", 0)
              <= evidence["documents_per_shard"], f"evidence shard {shard}")
    raw = json.dumps(evidence["counts"], separators=(",", ":")).encode()
    check(hashlib.sha256(raw).hexdigest() == evidence["counts_sha256"], "co-occurrence hash")
    dist, selected = Counter(), defaultdict(list)
    for row in evidence["counts"]:
        check(len(row) >= 2 and all(0 <= t <= min(l, r) for t, l, r in row), "counts")
        hits = [i for i, (t, _, _) in enumerate(row) if t]
        kind = "trigram" if hits else "bigram"
        hits = hits or [i for i, (_, l, r) in enumerate(row) if l or r]
        if not hits:
            kind = "unsupported"
        elif len(hits) == len(row):
            kind = "all_" + kind
        else:
            selected[kind].append((len(row), len(hits), hits[0] + 1))
        dist[kind] += 1
    check(dist == evidence["distribution"], "evidence distribution")
    for name, rows in selected.items():
        summary = evidence["summaries"][name]
        check(len(rows) == summary["n"] and sum(r[0] for r in rows) == summary["options"]
              and sum(r[1] for r in rows) == summary["supported"], name)
        close(summary["chance"], statistics.mean(h / k for k, h, _ in rows), name)
    return selected


def metrics(ranks, report, n, label):
    check(len(ranks) == report["n"] == n and all(type(x) is int and x > 0 for x in ranks)
          and ranks.count(1) == report["top1"]
          and sum(r <= 3 for r in ranks) == report["top3"], label)
    close(report["mrr"], statistics.mean(1 / r for r in ranks), label + " MRR")
    return ranks.count(1) / n


def panel(name, data, control, n, choices, evidence):
    ranks = data["ranks"]
    check(data["n"] == n and ranks.keys() == data["models"].keys()
          and re.fullmatch("[0-9a-f]{64}", data["target_hash"])
          and 1 <= data["families"] <= data["lemmas"] <= n, name)
    excluded = set(data["tokenizer"]["affected_rows"])
    check(excluded <= set(range(n)) and len(excluded) <= data["tokenizer"]["unknown_candidates"],
          name + " tokenizer")
    if evidence:
        check(ranks["alphabetical"] == [r[2] for r in evidence], name + " alphabetical")
    for key, r in ranks.items():
        metrics(r, data["models"][key], n, name + " " + key)
        check(r.count(1) - sum(r[i] == 1 for i in excluded) == control["valid_top1"][key],
              name + " exclusions")
        if "choice_rows" in data:
            check(data["choice_rows"][key] == r.count(1) - (n - choices), name + " choice rows")
        if "by_route" in data:
            check(sum(d[key] for d in data["by_route"].values()) == r.count(1), name + " routes")
    for key, contrast in data.get("contrasts", {}).items():
        a, b = key.split("-")
        flips = Counter((x == 1) - (y == 1) for x, y in zip(ranks[a], ranks[b]))
        check((flips[1], flips[-1]) == (contrast["gains"], contrast["losses"]), key)
        close(contrast["delta"], (flips[1] - flips[-1]) / n, key)
    for key, suffix in (("mlm", ""), ("fused", "_G")):
        scores = [ranks[f"s{s}{suffix}"].count(1) / n for s in SEEDS]
        close(data["seeds"][key]["mean"], statistics.mean(scores), name + " " + key)
        close(data["seeds"][key]["sd"], statistics.stdev(scores), name + " " + key)
    baseline = [metrics(control[str(s)]["ranks"], control[str(s)], n, f"{name} control {s}")
                for s in SEEDS]
    joint = [ranks[f"s{s}"].count(1) / n for s in SEEDS]
    for tag, scores in (("control", baseline), ("joint", joint)):
        close(control[tag + "_mean"], statistics.mean(scores), name + " " + tag)
        close(control[tag + "_sd"], statistics.stdev(scores), name + " " + tag)
    delta = statistics.mean(joint) - statistics.mean(baseline)
    close(control["delta"], delta, name + " paired difference")
    print(f"{name:9} n={n:4}  MLM {statistics.mean(baseline):.2%}  "
          f"joint {statistics.mean(joint):.2%}  change {100*delta:+.2f} pp")


def gloss():
    audit = read("gloss_audit8")
    policy = (ROOT / "gloss_policy.json").read_text(encoding="utf-8-sig")
    check(hashlib.sha256(policy.encode()).hexdigest() == audit["policy_sha256"], "gloss policy")
    check(audit["full"] == audit["light"]
          and audit["full"]["output"] == "DUNYO SPORT RIVOJLANISH DAVOM ETISH YO‘NALISHI",
          "acceptance example")
    for name in ("original", "fresh"):
        old = audit["legacy"][name]
        for tag in ("legacy", "trained", "project"):
            d = audit[tag][name]
            check(d["words"] == old["words"] == sum(d["routes"].values())
                  and d["matched"] == d["words"] - d["routes"]["fingerspell"]
                  == old["matched"] + d["gains"] - d["losses"], name + " gloss " + tag)
        print(f"{name:9} matched words {old['matched']} -> {d['matched']} / {d['words']}")


def main():
    training()
    fresh, audit, cluster = map(read, ("fresh8", "attested8", "cluster8"))
    evidence = data_checks(fresh, audit, cluster)
    lex, alt, control = map(read, ("lex_eval8", "alternative8", "control_eval8"))
    check(lex["probe"]["target_hash"] == alt["probe"]["target_hash"]
          and all(alt["probe"]["ranks"][k] == v for k, v in lex["probe"]["ranks"].items()),
          "probe replay")
    rec, probe = cluster["recovery"], cluster["substitution"]
    band = rec["train_lemma_surface_frequency"].values()
    check(sum(b["n"] for b in band) == rec["n"]
          and rec["lemma"]["clusters"] == lex["original"]["lemmas"]
          and rec["synonym_component"]["clusters"] == lex["original"]["families"]
          and fresh["distinct_target_lemmas"] == lex["fresh"]["lemmas"], "cluster totals")
    for key, total in rec["top1"].items():
        label = "backoff" if key == "context_then_unigram" else key
        check(sum(b["top1"][key] for b in band) == total == lex["original"]["models"][label]["top1"]
              and probe["top1"][key] == alt["probe"]["models"][label]["top1"], key)
        close(rec["lemma"]["macro"][key], lex["original"]["models"][label]["macro"], key)
    sizes = dict(original=rec["n"], fresh=fresh["n"], probe=probe["n"],
                 trigram=len(evidence["trigram"]), bigram=len(evidence["bigram"]))
    check(control.keys() == sizes.keys() == (lex | alt).keys(), "panel list")
    for name, data in (lex | alt).items():
        choices = probe["discriminating"]["n"] if name == "probe" else sizes[name]
        panel(name, data, control[name], sizes[name], choices, evidence.get(name))
    gloss()
    print("Public result consistency checks passed.")


if __name__ == "__main__":
    main()
