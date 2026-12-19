"""Stream fixed Digitaluz shards; keep only short training contexts in RAM."""
import json,re,random,hashlib
from pathlib import Path
import pyarrow.parquet as pq
from collections import Counter
from corpus import words

root=Path('data/shards')
revision,items=json.loads(Path('digitaluz_manifest.json').read_text())
lex=set(words(Path("sinonimlar.txt").read_text(encoding='utf8')))
groups={}
for line in Path('sinonimlar.txt').read_text(encoding='utf8').splitlines():
    for w in words(line):groups.setdefault(w,set()).update(words(line))
suffixes='lardan larni larga larda ning dan lar ga ni da'.split()
def lemma(w):
    if w in lex:return w,''
    for aff in suffixes:
        if w.endswith(aff) and w[:-len(aff)] in lex:return w[:-len(aff)],aff
    return w,''
def grams(t):
    for k in (1,2,3):
        yield from zip(*(t[i:] for i in range(k)))
def samples():
    seen=set()
    for j,(name,size,digest) in enumerate(items):
        f=root/Path(name).name
        assert f.stat().st_size==size
        file=pq.ParquetFile(f)
        n=0
        for b in file.iter_batches(512,columns=['id','text']):
            for doc,raw in zip(*[c.to_pylist() for c in b.columns]):
                for s in re.split(r'(?<=[.!?])\s+', (raw or '')[:1800]):
                    if not 50<=len(s)<=240 or re.search('[а-яА-Я]',s):continue
                    t=words(s)
                    if not 9<=len(t)<=32 or sum(w.isalpha() for w in t)<8:continue
                    h=hashlib.sha256(' '.join(t).encode()).digest()
                    if h in seen:continue
                    if j>=60 and not any(lemma(w)[0] in lex for w in t):continue
                    seen.add(h)
                    yield j,doc,s,t
                    n+=1
                    break
                if n>= (800 if j<60 else 300):break
            if n>=(800 if j<60 else 300):break
        print(j,n,flush=True)
if __name__=='__main__':
    import torch
    from app import MODEL,load_model
    random.seed(37);torch.manual_seed(37)
    train=[]; test=[]; raw=Counter();norm=Counter()
    for j,doc,s,t in samples():
        if j<60:
            train.append(s)
            raw.update(grams(t));norm.update(grams([lemma(w)[0] for w in t]))
        else:test.append((doc,s))
    print('train',len(train),'test',len(test),flush=True)
    import pickle
    with open('data/gram8.pkl','wb') as f:pickle.dump((raw,norm),f)
    # No second text corpus. Re-read evaluation sentences from the source by ID.
    Path('data/ids8.json').write_text(json.dumps({doc:hashlib.sha256(s.encode()).hexdigest() for doc,s in test}))
    random.shuffle(train)
    tok,m=load_model(MODEL)
    m.requires_grad_(False)
    m.bert.encoder.layer[-4:].requires_grad_(True)
    m.cls.predictions.transform.requires_grad_(True)
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-5)
    m.train()
    losses=[]
    for i in range(0,len(train),32):
        batch=tok(train[i:i+32],padding=True,truncation=True,max_length=96,return_tensors='pt').to(m.device)
        ids=batch.input_ids
        mask=(torch.rand(ids.shape,device=m.device)<.15)&(ids>103)
        gold=ids[mask]
        ids[mask]=tok.mask_token_id
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=torch.nn.functional.cross_entropy(m.cls(m.bert(**batch).last_hidden_state[mask]),gold)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        losses.append(loss.item())
        if i%3200==0:print(i,loss.item(),flush=True)
    m.save_pretrained('models/mlm8');tok.save_pretrained('models/mlm8')
    Path('training8.json').write_text(json.dumps(dict(steps=len(losses),n=len(train),loss=losses)))
