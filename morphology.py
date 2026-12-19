"""Dictionary-first Uzbek n-grams with reverse finite-state affix analysis."""
import re
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
from itertools import product

TOKEN=re.compile(r"\w+(?:['‘’ʻʼ`]\w+)*")
def norm(w):
    return w.lower().translate(str.maketrans("‘’ʻʼ`","'''''"))

# Accepting state after each arc, but only when the remaining form is lexical.
ARCS={
    0:[(1,"ning dan ni ga ka qa da"),(2,"imiz ingiz im ing si i m ng miz ngiz"),(3,"lar"),(4,"man san miz siz"),(5,"di gan moqda")],
    1:[(2,"imiz ingiz im ing si i m ng miz ngiz"),(3,"lar")],
    2:[(3,"lar")],
    4:[(5,"gan moqda")],
    5:[(6,"ma")],
}
def candidates(w):
    stack=[(0,w,())]
    while stack:
        state,stem,tail=stack.pop()
        if state:
            yield (stem+"moq" if state in (5,6) else stem),tail
        for nxt,labels in ARCS.get(state,[]):
            for a in labels.split():
                if not stem.endswith(a) or len(stem)<=len(a)+1:continue
                left=stem[:-len(a)]
                if a in ('ka','qa','ga') and a!=('ka' if left.endswith('k') else 'qa' if left.endswith('q') else 'ga'):continue
                if nxt==2 and ((left[-1] in 'aeiou') != (a in ('m','ng','si','miz','ngiz'))):continue
                stack.append((nxt,left,(a,)+tail))

@dataclass(frozen=True)
class Token:
    surface:str
    lemma:str
    affixes:tuple
    start:int
    end:int
    route:str

class Dictionary:
    def __init__(self,entries):
        self.entries={tuple(norm(w).split()) for w in entries if w.strip()}
        self.width=max(map(len,self.entries),default=1)
        self.parts={x for t in self.entries for x in t}

    @lru_cache(maxsize=50000)
    def forms(self,w):
        if w in self.parts:return [(w,())]
        return sorted([(s,a) for s,a in candidates(w) if s in self.parts],key=lambda x:(len(x[1]),-len(x[0])))

    def lookup(self,keys,fsm=True):
        if tuple(keys) in self.entries:return ' '.join(keys),((),)*len(keys),'exact'
        if fsm:
            for parts in product(*(self.forms(k) for k in keys)):
                stems,tails=zip(*parts)
                if stems in self.entries:return ' '.join(stems),tails,'fsm'
        return None

    def scan(self,text,fsm=True,width=None):
        tokens=list(TOKEN.finditer(text))
        i=0
        while i<len(tokens):
            for j in range(min(len(tokens),i+(width or self.width)),i,-1):
                if any(not text[tokens[k].end():tokens[k+1].start()].isspace() for k in range(i,j-1)):continue
                keys=[norm(t.group()) for t in tokens[i:j]]
                hit=self.lookup(keys,fsm)
                if hit:break
            a,b=tokens[i].start(),tokens[j-1].end()
            lem,aff,route=hit or (keys[0],((),),'unknown')
            yield Token(text[a:b],lem,aff,a,b,route)
            i=j

def dictionaries():
    root=Path(__file__).parent
    synonyms={}
    for line in (root/'sinonimlar.txt').read_text(encoding='utf-8-sig').splitlines():
        terms=norm(line.partition('#')[0]).split()
        for term in terms:
            synonyms.setdefault(term,set()).update(set(terms)-{term})
    signs={x.strip() for line in (root/'imo_ishora_lugati.txt').read_text(encoding='utf-8-sig').splitlines()
           for x in line.partition('(')[0].split(',') if x.strip() and not x.strip().startswith('-')}
    return synonyms,signs

def restore(word,affixes):
    for a in affixes:
        if a in ('ka','qa','ga'):a='ka' if word.endswith('k') else 'qa' if word.endswith('q') else 'ga'
        for pair in [('im','m'),('ing','ng'),('i','si'),('imiz','miz'),('ingiz','ngiz')]:
            if a in pair:a=pair[int(word.endswith(tuple('aeiou')))]
        word+=a
    return word

if __name__=='__main__':
    import sys
    syn,signs=dictionaries()
    for t in Dictionary(set(syn)|signs).scan(' '.join(sys.argv[1:])):print(t)
