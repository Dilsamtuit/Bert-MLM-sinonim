"""Run from the repository root after preparing Digitaluz parquet files."""
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from app import load_model, MODEL as BASE
MODEL = "models/digitaluz-mlm"
from evaluate import evaluate
from prepare import clean

random.seed(42)
torch.manual_seed(42)
tests = {name: Path("data", name+".tsv").read_text(encoding="utf-8-sig").strip().splitlines()
         for name in ("digitaluz", "test")}
blocked = [clean(row.split("\t")[0]) for rows in tests.values() for row in rows]
seen = set(map(clean, json.loads(Path("data/10000.json").read_text(encoding="utf8"))))
samples = []
for file in sorted(Path("data/clean").glob("*.parquet")):
    for doc in next(pq.ParquetFile(file).iter_batches(1024, columns=["text"]))[0].to_pylist()[512:]:
        doc = clean(doc)
        if len(doc) < 100 or doc in seen or any(s in doc for s in blocked):
            continue
        seen.add(doc)
        samples.append(doc[:500])
random.shuffle(samples)
assert len(samples) >= 3200
tok, model = load_model(MODEL)
report = {"base": MODEL, "documents": 3200, "steps": 200}
def measure(stage):
    model.eval()
    report[stage] = {k:evaluate(v, MODEL) for k,v in tests.items()}
    print(stage, report[stage], flush=True)
    Path("round2_results.json").write_text(json.dumps(report, indent=2))

measure("before")
model.requires_grad_(False)
model.bert.encoder.layer[-4:].requires_grad_(True)
model.cls.predictions.transform.requires_grad_(True)
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=1e-5)
model.train()
for step in range(200):
    batch = tok(samples[16*step:16*step+16], padding=True, truncation=True,
                max_length=96, return_tensors="pt").to(model.device)
    ids = batch.input_ids
    mask = (torch.rand(ids.shape, device=ids.device)<.15) & (ids>103)
    target = ids[mask]
    ids[mask] = tok.mask_token_id
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.bert(**batch).last_hidden_state
        loss = torch.nn.functional.cross_entropy(model.cls(hidden[mask]), target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.)
    optimizer.step()
    if step%25 == 0:
        print(step, loss.item(), flush=True)
measure("after")
model.save_pretrained("models/round2")
tok.save_pretrained("models/round2")

