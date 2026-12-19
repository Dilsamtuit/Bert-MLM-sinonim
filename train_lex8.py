"""Targeted whole-span MLM and intra-family ranking on the Digitaluz training partition."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from app import load_model
from morphology import Dictionary, dictionaries, norm, restore
from stream8 import samples

# A policy example, never a training label.
HOLDOUT = "dunyo sportining rivojlanib borish tendensiyasida"
PROCESS = re.compile(r"\b(?:rivojlanib\s+bor(?:ish|moqda|gan|adi|di)\w*|"
                     r"davom\s+et(?:ish|moqda|gan|adi|di)\w*|"
                     r"rivojlan(?:ish|ib)\w*|yo'nalish\w*|tendensiya\w*|sport\w*)\b")


def cases():
    syn, _ = dictionaries()
    lex = Dictionary(syn)
    for shard, _, text, _ in samples():
        if shard >= 60:
            return
        if HOLDOUT in norm(text):
            continue
        for t in lex.scan(text):
            if t.lemma not in syn:
                continue
            candidates = {restore(w, t.affixes[0]) for w in syn[t.lemma]}
            candidates.discard(norm(t.surface))
            # The positive remains the actual corpus spelling. Only the hidden positions vary.
            if candidates:
                yield text, t.start, t.end, [t.surface, *sorted(candidates)], "family"
        for match in PROCESS.finditer(norm(text)):
            a, b = match.span()
            yield text, a, b, [text[a:b]], "process" if " " in match[0] else "topic"


def prepare(tokenizer):
    inputs = []
    kinds = Counter()
    for text, a, b, options, kind in cases():
        if text[a].isupper():
            options = [options[0], *(w.capitalize() for w in options[1:])]
        ids = tokenizer(options, add_special_tokens=False)["input_ids"]
        if any(not seq or tokenizer.unk_token_id in seq for seq in ids):
            continue
        left = tokenizer(text[:a], add_special_tokens=False)["input_ids"]
        right = tokenizer(text[b:], add_special_tokens=False)["input_ids"]
        if len(left) + len(right) + max(map(len, ids)) + 2 > 128:
            continue
        # All training spans start/end at word boundaries.
        if left + ids[0] + right != tokenizer(text, add_special_tokens=False)["input_ids"]:
            continue
        kinds[kind] += 1
        inputs.append(([tokenizer.cls_token_id] + left, ids, right + [tokenizer.sep_token_id]))
    return inputs, dict(kinds)


def batch_loss(tok, model, rows):
    # Reuse the same masked sentence for all alternatives with equal WordPiece length.
    jobs, lengths, positions, refs, labels, offsets, widths = [], [], [], [], [], [], []
    for left, options, right in rows:
        indices = {}
        widths.append(len(options))
        for seq in options:
            size = len(seq)
            if size not in indices:
                indices[size] = len(positions)
                positions.extend((len(jobs), len(left) + j) for j in range(size))
                jobs.append(left + [tok.mask_token_id] * size + right)
            refs.extend(range(indices[size], indices[size] + size))
            labels.extend(seq)
            lengths.append(size)
        offsets.append(len(lengths) - len(options))
    x = torch.nn.utils.rnn.pad_sequence([torch.tensor(r) for r in jobs],
                                        batch_first=True, padding_value=tok.pad_token_id).to(model.device)
    row, col = torch.tensor(positions, device=model.device).T
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
        h = model.bert(input_ids=x, attention_mask=x.ne(tok.pad_token_id)).last_hidden_state[row, col]
        probs = model.cls(h).float().log_softmax(-1)
    pieces = probs[refs, labels]
    lengths = torch.tensor(lengths, device=model.device)
    scores = torch.segment_reduce(pieces, "mean", lengths=lengths)
    # The first candidate in every family is observed. Singletons supply only the MLM loss.
    starts = torch.tensor(offsets, device=model.device)
    mlm = -scores[starts].mean()
    groups = torch.nn.utils.rnn.pad_sequence(scores.split(widths), batch_first=True,
                                             padding_value=-float("inf"))
    rank = -groups.log_softmax(1)[:, 0].mean()
    return mlm, rank


def train(seed, rows, kinds, control=False):
    torch.manual_seed(seed)
    batch_size = 24
    order = random.Random(seed).sample(rows, len(rows))
    load_model.cache_clear()
    tok, model = load_model("models/span8")
    model.requires_grad_(False)
    model.bert.encoder.layer[-4:].requires_grad_(True)
    model.cls.predictions.transform.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-6)
    model.train()
    losses = []
    for i in range(0, len(rows), batch_size):
        optimizer.zero_grad(set_to_none=True)
        mlm, rank = batch_loss(tok, model, order[i:i + batch_size])
        loss = mlm + (0.0 if control else 1.0) * rank
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step()
        losses.append([round(mlm.item(), 6), round(rank.item(), 6)])
        if len(losses) % 50 == 1:
            print(seed, i, losses[-1], flush=True)
    tag = f"mlm_control_{seed}" if control else f"lex_training_{seed}"
    path = Path("models") / (f"control8-{seed}" if control else f"lex8-{seed}")
    model.save_pretrained(path)
    tok.save_pretrained(path)
    with (path / "model.safetensors").open("rb") as fh:
        sha = hashlib.file_digest(fh, "sha256").hexdigest()
    report = dict(seed=seed, init="models/span8", n=len(rows), counts=kinds, steps=len(losses),
                  batch=batch_size, lr=5e-6, sha256=sha, losses_mlm_rank=losses)
    Path(f"{tag}.json").write_text(json.dumps(report), encoding="utf8")
    print(path, sha, flush=True)


if __name__ == "__main__":
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[39, 40, 41])
    parser.add_argument("--control", action="store_true", help="Same batches without the ranking loss")
    args = parser.parse_args()
    rows, kinds = prepare(AutoTokenizer.from_pretrained("models/span8", fix_mistral_regex=False))
    print(kinds, flush=True)
    for seed in args.seeds:
        train(seed, rows, kinds, args.control)
