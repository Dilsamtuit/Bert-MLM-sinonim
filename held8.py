from stream8 import items,root,pq,Path,json,re,words,lemma,lex
from morphology import Dictionary,dictionaries,norm
def held():
    import hashlib
    expected=json.loads(Path('data/ids8.json').read_text())
    ids=set(expected)
    for name,*_ in items[60:]:
        for b in pq.ParquetFile(root/Path(name).name).iter_batches(512,columns=['id','text']):
            for doc,raw in zip(*[c.to_pylist() for c in b.columns]):
                if doc not in ids:continue
                for s in re.split(r'(?<=[.!?])\s+',raw[:1800]):
                    t=words(s)
                    if 50<=len(s)<=240 and not re.search('[а-яА-Я]',s) and 9<=len(t)<=32 and sum(w.isalpha() for w in t)>=8 and any(lemma(w)[0] in lex for w in t):
                        if hashlib.sha256(s.encode()).hexdigest()!=expected[doc]:continue
                        yield doc,s
                        break
                ids.discard(doc)
            if not ids:return
if __name__=='__main__':
    syn,signs=dictionaries()
    from collections import Counter
    counts=Counter()
    for i,(doc,s) in enumerate(held()):
        for t in Dictionary(syn).scan(s,False):
            if t.lemma in syn and len(syn[t.lemma])>=2 and counts[t.lemma]<2 and len(s)<135:
                counts[t.lemma]+=1
                print(i,t.lemma,s)
                break
        if sum(counts.values())>=45:break
