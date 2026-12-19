from morphology import *
from held8 import held
from app import score,load_model,MODEL
from collections import Counter
import json,time,math,pickle,torch
from transformers import AutoTokenizer,AutoModel
syn,signs=dictionaries()
lex=Dictionary(syn)
gloss=Dictionary(signs)
raw,lem=pickle.load(open('data/gram8.pkl','rb'))
def ranked(scores):return sorted(range(len(scores)),key=scores.__getitem__,reverse=True)
def context(tokens,i,c,counts):
    l=tokens[i-1] if i else '<s>'
    r=tokens[i+1] if i+1<len(tokens) else '</s>'
    return sum(math.log1p(counts[g])*w for g,w in [((l,c),.25),((c,r),.25),((l,c,r),.5)])
def metrics(r):
    return dict(n=len(r),top1=r.count(1),top3=sum(0<x<=3 for x in r),mrr=sum(1/x for x in r if x)/len(r))
@torch.inference_mode()
def embed(texts):
    x=st(texts,padding=True,truncation=True,max_length=128,return_tensors='pt').to('cuda')
    mask=x.attention_mask.unsqueeze(-1)
    return torch.nn.functional.normalize((se(**x).last_hidden_state*mask).sum(1)/mask.sum(1))
def variants(s,t,opts):
    return [s[:t.start]+(w.capitalize() if t.surface[0].isupper() else w)+s[t.end:] for w in opts]
def evaluate(s,t,opts,m):
    a=[norm(x.group()) for x in TOKEN.finditer(s)]
    idx=len(list(TOKEN.finditer(s[:t.start])))
    al=[(lex.lookup([w]) or (w,))[0] for w in a]
    texts=variants(s,t,opts)
    v=[score(x,t.start,t.start+len(w),*m) for x,w in zip(texts,opts)]
    g=[u+.3*context(a,idx,w,raw) for u,w in zip(v,opts)]
    h=[u+.3*context(al,idx,(lex.lookup([w]) or (w,))[0],lem) for u,w in zip(v,opts)]
    return [ranked(x) for x in (v,g,h)]
if __name__=='__main__':
    pool=list(held())
    assert len(pool)==1404
    report={}
    for width,fsm in [(1,False),(None,False),(None,True)]:
        c=Counter()
        for doc,s in pool:
            for t in gloss.scan(s,fsm,width):
                c[t.route]+=len(t.affixes)
                c['multi']+=int(len(t.affixes)>1)
        report[str((width,fsm))]=dict(c)
    print(report,flush=True)
    cases=[]
    for doc,s in pool:
        t=next((x for x in lex.scan(s) if x.route!='unknown'),None)
        if t:
            opts=sorted({restore(w,t.affixes[0]) for w in syn[t.lemma]|{t.lemma}})
            if norm(t.surface) in opts and len(opts)>1:cases.append((s,t,opts))
    print(len(cases),flush=True)
    for name in (MODEL,'models/mlm8'):
        m=load_model(name)
        ranks=[[],[],[]]
        for i,(s,t,opts) in enumerate(cases):
            for rr,order in zip(ranks,evaluate(s,t,opts,m)):
                rr.append(order.index(opts.index(norm(t.surface)))+1)
            if i%250==0:print(name,i,flush=True)
        report[name]=[metrics(x) for x in ranks]
        Path('evaluation8.json').write_text(json.dumps(report,indent=2))
    sn='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
    st=AutoTokenizer.from_pretrained(sn);se=AutoModel.from_pretrained(sn).cuda().eval()
    ranks=[[] for _ in range(5)]
    for line in Path('data/digitaluz.tsv').read_text(encoding='utf-8-sig').splitlines():
        s,w,g=line.split('\t')
        t=next(t for t in lex.scan(s) if t.lemma==norm(w))
        opts=sorted(syn[t.lemma])
        orders=evaluate(s,t,opts,m)
        z=embed([s]+variants(s,t,opts))
        sem=ranked((z[1:]@z[0]).tolist())
        orders.extend([sem,sorted(orders[2],key=lambda i:orders[2].index(i)+sem.index(i))])
        for rr,order in zip(ranks,orders):
            rr.append(next((i for i,j in enumerate(order,1) if opts[j] in norm(g).split('|')),0))
    report['synonyms']=[metrics(x) for x in ranks]
    report['synonym_ranks']=ranks
    Path('evaluation8.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
