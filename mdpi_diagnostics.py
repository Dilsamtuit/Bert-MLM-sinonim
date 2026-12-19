import json
from collections import defaultdict, Counter
from pathlib import Path
from held8 import held
from morphology import Dictionary, dictionaries, norm, restore, TOKEN
import statistics
syn, signs = dictionaries()
lex=Dictionary(syn)
gloss=Dictionary(signs)
r=json.loads(Path('validated8.json').read_text())
before=r['models/mlm8']['ranks']
after=r['models/span8']['ranks']
groups=defaultdict(list)
lexical=Counter()
i=0
for doc,s in held():
    t=next((x for x in lex.scan(s) if x.route != 'unknown'), None)
    if t is None: continue
    opts=sorted({restore(w,t.affixes[0]) for w in syn[t.lemma]|{t.lemma}})
    if norm(t.surface) not in opts or len(opts)<2:continue
    counts=len(list(TOKEN.finditer(s)))
    key = '9–16' if counts<=16 else '17–24' if counts<=24 else '25 or more'
    for group in [t.route, 'options '+str(len(opts)), key]:
         groups[group].append((before[i],after[i]))
    lexical[t.lemma]+=1
    i+=1
assert i==1404
out={'groups':{g:[len(p),sum(x==1 for x,y in p),sum(y==1 for x,y in p),sum(x!=1 and y==1 for x,y in p),sum(x==1 and y!=1 for x,y in p)] for g,p in groups.items()},
     'targets':dict(lexical.most_common()),
     'totals':[sum(x==k for x in before) for k in range(0,8)]}
Path('mdpi_diagnostics.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf8')
print(out['groups'],lexical.most_common(8),len(lexical))
