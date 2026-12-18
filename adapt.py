"""Conservative written Uzbek adaptation to local sign dictionary headwords."""
from pathlib import Path
import re
from corpus import words

SIGNS = Path(__file__).with_name("imo_ishora_lugati.txt")
TOKEN = re.compile(r"\w+(?:['‘’ʻʼ`]\w+)*")
# Explicit overrides for common equivalents. Never infer synonymy from parentheses alone.
EQUIVALENTS = {
    "rahmat": "tashakkur", "darhol": "tezda", "kichik": "kichkina",
    "ko'mak bermoq": "yordam bermoq", "ko'mak ber": "yordam ber",
    "juda soz": "juda yaxshi", "birga": "birgalikda",
    "go'zal": "chiroyli", "ko'rkam": "chiroyli",
    "ko'mak": "yordam",
}


def similarity(text, a, b, options):
    """Cosine similarity of contextual mBERT span embeddings."""
    import torch
    from app import MODEL, load_model
    tokenizer, model = load_model(MODEL)
    left, right = text[max(0,a-120):a], text[b:b+120]
    spans = [text[a:b], *options]
    examples = [left + w + right for w in spans]
    encoded = tokenizer(examples, padding=True, return_tensors="pt", return_offsets_mapping=True)
    offsets = encoded.pop("offset_mapping")
    with torch.inference_mode():
        hidden = model.base_model(**encoded.to(model.device)).last_hidden_state
        vectors = []
        for row, off, word in zip(hidden, offsets, spans):
            mask = (off[:,0] < len(left)+len(word)) & (off[:,1] > len(left))
            vectors.append(row[mask.to(model.device)].mean(0))
        return torch.cosine_similarity(vectors[0][None,:],torch.stack(vectors[1:])).tolist()


def adapt(text, signs=SIGNS, synonyms=None, scorer=similarity, threshold=.65, trace=None):
    if not signs.exists():
        raise ValueError("imo_ishora_lugati.txt fayli kerak.")
    heads = {}
    for line in signs.read_text(encoding="utf-8-sig").splitlines():
        head = line.partition("(")[0].split(",")[0].strip()
        if head and not head.startswith("-"):
            heads[" ".join(words(head))] = head.lower()
    rules = {k:[heads[v]] for k,v in EQUIVALENTS.items() if v in heads}
    if "yordam bermoq" in heads:
        for suffix in ("", "ing", "inglar", "di", "adi", "asizmi", "aman", "amiz", "moq", "gan", "ish", "ingchi"):
            rules["ko'mak ber"+suffix] = ["yordam ber"+suffix]
    if synonyms and synonyms.exists():
        groups = {}
        for line in synonyms.read_text(encoding="utf-8-sig").splitlines():
            group = set(words(line.partition("#")[0]))
            for source in group:
                groups.setdefault(source, []).append(group & heads.keys())
        for source, options in groups.items():
            if len(options) == 1 and options[0] and source not in heads:
                if source not in {"yuz","bet","aft","qimmat","yengil","sodda","qaynoq","izg'irin","endi","birodar","zamon"}:
                    rules.setdefault(source, [heads[v] for v in sorted(options[0])])
    matches = list(TOKEN.finditer(text))
    keys = [words(m.group().replace("`","'"))[0] for m in matches]
    width = max([1]+[len(k.split()) for k in (*heads,*rules)])
    out = []
    i = cursor = 0
    while i < len(keys):
        for stop in range(min(i+width,len(keys)),i,-1):
            a,b = matches[i].start(),matches[stop-1].end()
            phrase = " ".join(keys[i:stop])
            if any(not text[matches[j].end():matches[j+1].start()].isspace()
                   for j in range(i,stop-1)):
                continue
            if phrase in heads:
                break
            if phrase in rules:
                old = text[a:b]
                options = rules[phrase]
                scores = scorer(text,a,b,options)
                best = max(range(len(scores)),key=scores.__getitem__)
                if trace is not None:
                    trace.append((old, dict(zip(options,scores))))
                if not scores[best] >= threshold:
                    break
                new = options[best]
                if old.isupper():
                    new = new.upper()
                elif old[0].isupper():
                    new = new.capitalize()
                out.extend([text[cursor:a],new])
                cursor = b
                break
        i = stop
    return "".join(out)+text[cursor:]
