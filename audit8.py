from stream8 import *
from held8 import held
from morphology import Dictionary,dictionaries
if __name__=="__main__":
    probe={tuple(words(x.split('\t')[0])) for x in Path('data/digitaluz.tsv').read_text(encoding='utf-8-sig').splitlines()}
    test={}; hashes={}
    overlap=Counter()
    seen=set()
    for j,doc,s,t in samples():
        if j<60:
            seen.add(tuple(t))
            overlap['train_probe']+=int(tuple(t) in probe)
        else:
            overlap['train_recovery']+=int(tuple(t) in seen)
            test[doc]=tuple(t)
            hashes[doc]=hashlib.sha256(s.encode()).hexdigest()
    Path('data/ids8.json').write_text(json.dumps(hashes))
    actual={i:tuple(words(s)) for i,s in held()}
    overlap['id_difference']=sum(test[i]!=actual.get(i) for i in test)
    assert len(actual)==len(test)==1404 and not any(overlap.values())
    print(overlap)
    Path('overlap8.json').write_text(json.dumps(overlap))
