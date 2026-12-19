from evaluate8 import *
from gloss8 import masked_input
import hashlib
from collections import defaultdict
def ident(path):
    with open(path+'/model.safetensors','rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

@torch.inference_mode()
def measure(path,rows):
    tok,m=load_model(path)
    scores=defaultdict(list)
    jobs=[]
    for i,(s,t,opts,gold) in enumerate(rows):
        for x,w in zip(variants(s,t,opts),opts):
            jobs.append((i,x,t.start,t.start+len(w)))
    for off in range(0,len(jobs),32):
        sub=jobs[off:off+32]
        inp=tok([v[1] for v in sub],padding=True,return_tensors='pt',return_offsets_mapping=True)
        spans=inp.pop('offset_mapping')
        p=torch.stack([(z[:,0]<b)&(z[:,1]>a) for z,(_,_,a,b) in zip(spans,sub)])
        gold=inp.input_ids[p].cuda()
        inp.input_ids[p]=tok.mask_token_id
        hidden=m.bert(**inp.to(m.device)).last_hidden_state[p.cuda()]
        values=m.cls(hidden).log_softmax(1).gather(1,gold[:,None]).flatten()
        for (i,*_),v in zip(sub,values.split(p.sum(1).tolist())):scores[i].append(v.mean().item())
    ranks=[]
    for i,(s,t,opts,answers) in enumerate(rows):
        order=ranked(scores[i])
        ranks.append(next((r for r,k in enumerate(order,1) if opts[k] in answers),0))
    return ranks
if __name__=='__main__':
    pool=list(held())
    rows=[];phrases=[]
    for doc,s in pool:
        for t in gloss.scan(s):
            if len(t.affixes)>1:phrases.append((s,t))
        t=next((x for x in lex.scan(s) if x.route!='unknown'),None)
        if t:
            opts=sorted({restore(w,t.affixes[0]) for w in syn[t.lemma]|{t.lemma}})
            if norm(t.surface) in opts and len(opts)>1:rows.append((s,t,opts,[norm(t.surface)]))
    checks=[]
    for line in Path('data/digitaluz.tsv').read_text(encoding='utf-8-sig').splitlines():
        s,w,g=line.split('\t')
        t=next(t for t in lex.scan(s) if t.lemma==norm(w))
        checks.append((s,t,sorted(syn[t.lemma]),norm(g).split('|')))
    answer={}
    for path in ['models/mlm8','models/span8']:
        r=measure(path,rows)
        a=measure(path,checks)
        tok,m=load_model(path)
        n=Counter()
        for s,t in phrases:
            x,p,ids=masked_input(tok,s,t.start,t.end)
            with torch.inference_mode():
                k=m.cls(m.bert(**x.to(m.device)).last_hidden_state[0,p.cuda()]).argmax(1).cpu()
            n['spans']+=1;n['tokens']+=len(ids)
            n['exact']+=int(k.eq(ids).all());n['token_hits']+=int(k.eq(ids).sum())
        answer[path]=dict(recovery=metrics(r),synonyms=metrics(a),phrases=n,sha256=ident(path))
        print(answer[path],flush=True)
        answer[path].update(ranks=r,alternative=a)
    u,v=[a['ranks'] for a in answer.values()]
    answer['paired']=dict(gained=sum(x!=1 and y==1 for x,y in zip(u,v)),lost=sum(x==1 and y!=1 for x,y in zip(u,v)))
    Path('validated8.json').write_text(json.dumps(answer))
