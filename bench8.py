import os,sys,time,statistics,psutil,json
from pathlib import Path
import torch
from gloss8 import whole_scores,GlossEngine,POLICY
from morphology import *
from app import load_model
torch.set_num_threads(2)
kind=sys.argv[1]
if kind not in ("distil","full","project","project_distil"):
    raise SystemExit("Use distil, full, project or project_distil")
project=kind.startswith("project")
light=kind.endswith("distil")
name='distilbert/distilbert-base-multilingual-cased' if light else ('models/lex8-39' if project else 'models/mlm8')
start=time.perf_counter()
m=load_model(name)
assert m[1].device.type=='cpu'
load=time.perf_counter()-start
sy,signs=dictionaries()
dic=Dictionary(sy)
rows=[]
for line in Path('data/digitaluz.tsv').read_text(encoding='utf-8-sig').splitlines():
 s,w,g=line.split('\t')
 t=next(x for x in dic.scan(s) if x.lemma==w)
 rows.append((s,t,sorted(sy[w]),norm(g).split('|')))
ts=[]
for epoch in range(4):
 correct=0
 for s,t,options,g in rows:
    start=time.perf_counter()
    scores=whole_scores(s,t.start,t.end,options,m)
    if epoch:ts.append(1000*(time.perf_counter()-start))
    correct+=int(options[max(range(len(scores)),key=scores.__getitem__)] in g)
result=dict(name=name,params=sum(p.numel() for p in m[1].parameters()),load=load,median=statistics.median(ts),p95=sorted(ts)[51],correct=correct,rss=psutil.Process().memory_info().rss/2**20)
engine=GlossEngine(light=light,checkpoint=name,policy=POLICY if project else None)
times=[]
from collections import Counter
counts=Counter()
for s,*_ in rows:
 start=time.perf_counter()
 out=engine.translate(s)
 times.append(1000*(time.perf_counter()-start))
 counts.update(t['route'] for t in out['tokens'])
 assert all(t['gloss'] in engine.idx or t['route']=='fingerspell' for t in out['tokens'])
result.update(glossmedian=statistics.median(times),glossrss=psutil.Process().memory_info().rss/2**20,routes=counts)
print(result)
Path('bench_'+kind+'.json').write_text(json.dumps(result,indent=2))
