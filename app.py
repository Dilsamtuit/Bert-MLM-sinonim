"""O‘zbekcha sinonimlarni BERT MLM orqali saralash."""
import argparse
import math
import re
from functools import lru_cache
from pathlib import Path
from adapt import adapt

NGRAMS = ("unigram", "bigram", "trigram")

LEXICON = Path(__file__).with_name("sinonimlar.txt")
MODEL = "google-bert/bert-base-multilingual-cased"


def preferred_checkpoint():
    for checkpoint in ("lex8-39", "span8", "mlm8"):
        path = LEXICON.parent / "models" / checkpoint
        if (path / "model.safetensors").is_file() and (path / "tokenizer.json").is_file():
            return str(path)
    return MODEL


def hub_options(name):
    """Reuse a project-local HF download even when the application is offline."""
    hub = LEXICON.parent / "models" / "hf" / "hub"
    if "/" in name and (hub / ("models--" + name.replace("/", "--")) / "refs" / "main").is_file():
        return {"cache_dir": str(hub), "local_files_only": True}
    return {}


class MissingWord(ValueError):
    pass


def normalize(text):
    return text.translate(str.maketrans({c: "'" for c in "‘’ʻʼ`"})).lower()


def candidates(word, path=LEXICON):
    if not path.exists():
        raise ValueError("sinonimlar.txt faylini yarating. README.md ga qarang.")
    result = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        group = {normalize(w): w for w in line.split("#")[0].split()}
        if word in group:
            result.update(group)
    result.pop(word, None)
    if not result:
        raise MissingWord("Bu so‘z uchun lug‘atda sinonim yo‘q.")
    return list(result.values())


@lru_cache(maxsize=1)
def load_counts():
    import json
    from corpus import DATA
    source = DATA / "ngrams.json"
    if not source.exists():
        source = DATA / "counts.json"
    return json.loads(source.read_text(encoding="utf8"))


@lru_cache(maxsize=1)
def load_model(name):
    if name in NGRAMS:
        return load_counts()
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    options = hub_options(str(name))
    # Keep the pretrained BERT WordPiece tokenizer, including on offline HF loads.
    return (AutoTokenizer.from_pretrained(name, fix_mistral_regex=False, **options),
            AutoModelForMaskedLM.from_pretrained(name, **options).to(device).eval())


def score(sentence, start, end, tokenizer, model):
    import torch
    sentence = sentence.translate(str.maketrans({c: "'" for c in "‘’ʻʼ`"}))
    encoded = tokenizer(sentence, return_offsets_mapping=True, return_tensors="pt")
    offsets = encoded.pop("offset_mapping")[0].tolist()
    encoded = encoded.to(model.device)
    positions = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
    ids = encoded["input_ids"]
    if ids.size(1) > model.config.max_position_embeddings:
        raise ValueError("Gapni qisqartiring.")
    if not positions or tokenizer.unk_token_id in ids[0, positions].tolist():
        return -math.inf
    values = []
    with torch.inference_mode():
        for i in positions:
            masked = ids.clone()
            masked[0, i] = tokenizer.mask_token_id
            inputs = dict(encoded, input_ids=masked)
            logits = model(**inputs).logits[0, i]
            values.append(logits.log_softmax(0)[ids[0, i]].item())
    return sum(values) / len(values)


def suggest(text, word, occurrence=1, model_name="auto", path=LEXICON, wide=False):
    if model_name == "auto":
        model_name = preferred_checkpoint()
    key = normalize(word.strip())
    matches = [m for m in re.finditer(r"[\w]+(?:['‘’ʻʼ`][\w]+)*", text)
               if normalize(m.group()) == key]
    if not 1 <= occurrence <= len(matches):
        raise ValueError("So‘z yoki tanlangan takror gapda topilmadi.")
    match = matches[occurrence - 1]
    if wide:
        options = list(dict.fromkeys(w for line in path.read_text(encoding="utf8").splitlines()
                                     for w in line.split("#")[0].split() if normalize(w) != key))
    elif model_name and Path(model_name).name.startswith("lex8-"):
        from morphology import Dictionary, restore
        entries = {normalize(w) for line in path.read_text(encoding="utf-8-sig").splitlines()
                   for w in line.partition("#")[0].split()}
        hit = Dictionary(entries).lookup([key])
        if not hit:
            raise MissingWord("Bu so‘z uchun lug‘atda sinonim yo‘q.")
        lemma, tails, _ = hit
        options = sorted({restore(normalize(w), tails[0]) for w in candidates(lemma, path)} - {key})
    else:
        options = candidates(key, path)
    if model_name and Path(model_name).name.startswith("lex8-"):
        from gloss8 import whole_scores
        if match.group().isupper():
            options = [w.upper() for w in options]
        elif match.group()[0].isupper():
            options = [w.capitalize() for w in options]
        scores = whole_scores(text, match.start(), match.end(), options, load_model(model_name))
        rows = [(v, w, text[:match.start()] + w + text[match.end():])
                for v, w in zip(scores, options) if math.isfinite(v)]
        if not rows:
            raise ValueError("Model variantlarni taniy olmadi.")
        return sorted(rows, key=lambda row: -row[0])
    result = []
    for option in options:
        if match.group().isupper():
            option = option.upper()
        elif match.group()[0].isupper():
            option = option.capitalize()
        start = match.start()
        sentence = text[:start] + option + text[match.end():]
        value = 0
        if model_name in NGRAMS:
            from corpus import rank
            value = rank(load_model(model_name), text[:start], option, text[match.end():], model_name)
        elif model_name:
            value = score(sentence, start, start + len(option), *load_model(model_name))
        if math.isfinite(value):
            result.append((value, option, sentence))
    if not result:
        raise ValueError("Model variantlarni taniy olmadi.")
    return sorted(result, key=lambda row: -row[0])


def display(rows, ranked):
    return "\n\n".join(f"{word}" + (f"  ({value:.3f})" if ranked else "") + f"\n{sentence}"
                       for value, word, sentence in rows)


@lru_cache(maxsize=1)
def gloss_engine(light):
    from gloss8 import GlossEngine
    return GlossEngine(light=light)


def gloss_output(text,light=False):
    return gloss_engine(light).translate(text)["gloss_text"]


def gui():
    import tkinter as tk
    from tkinter import ttk
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(1)
    root = tk.Tk()
    root.title("O‘zbekcha sinonimlar")
    frame = ttk.Frame(root, padding=24)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="Gapga mos sinonim", font=("Segoe UI", 19, "bold")).pack(anchor="w")
    fields = []
    for label, initial in [("Gap", "Dunyo sportining rivojlanib borish tendensiyasida"), ("So‘z", "Dunyo"), ("Nechanchi takror", "1")]:
        ttk.Label(frame, text=label).pack(anchor="w", pady=(10, 2))
        entry = ttk.Entry(frame, width=62, font=("Segoe UI", 12))
        entry.insert(0, initial)
        entry.pack(fill="x")
        fields.append(entry)
    mode = ttk.Combobox(frame, values=("Gloss · BERT MLM", "Gloss · DistilBERT", "Matnni qayta yozish", "Lug‘at", *NGRAMS, "BERT"),
                        state="readonly")
    mode.current(0)
    mode.pack(fill="x", pady=12)
    output = tk.StringVar()

    def run():
        text, word, number = [field.get() for field in fields]
        if not number.isdecimal() or len(number) > 6:
            output.set("Takror raqamini kiriting.")
            return
        choice = mode.get()
        if choice == "Matnni qayta yozish":
            try:
                output.set(adapt(text, synonyms=LEXICON))
            except ValueError as exc:
                output.set(str(exc))
            return
        model = preferred_checkpoint() if choice == "BERT" else choice if choice in NGRAMS else None
        button.config(state="disabled")
        output.set("Hisoblanmoqda…")
        job = (pool.submit(gloss_output, text, choice.endswith("DistilBERT"))
               if choice.startswith("Gloss") else pool.submit(suggest, text, word, int(number), model))

        def finish():
            if not job.done():
                root.after(100, finish)
                return
            button.config(state="normal")
            try:
                value = job.result()
                output.set(value if isinstance(value,str) else display(value, bool(model)))
            except Exception as exc:
                output.set(str(exc)[:400])
        finish()

    button = ttk.Button(frame, text="Natijani ko‘rish", command=run)
    button.pack(fill="x")
    ttk.Label(frame, textvariable=output, wraplength=530, font=("Segoe UI", 11)).pack(anchor="w", pady=16)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text")
    parser.add_argument("--word")
    parser.add_argument("--occurrence", type=int, default=1)
    parser.add_argument("--model", default=None)
    parser.add_argument("--offline", action="store_true", help="Faqat lug‘at")
    parser.add_argument("--light",action="store_true")
    parser.add_argument("--adapt",action="store_true",help="Gloss rejimi")
    parser.add_argument("--rewrite",action="store_true",help="O‘zbekcha matnni qayta yozish")
    args = parser.parse_args()
    if args.text is None and args.word is None:
        gui()
    elif args.text and not args.word:
        try:
            if args.rewrite:
                print(adapt(args.text, synonyms=LEXICON))
            elif args.model:
                from gloss8 import GlossEngine
                print(GlossEngine(light=args.light, checkpoint=args.model).translate(args.text)["gloss_text"])
            else:
                print(gloss_output(args.text,args.light))
        except ValueError as error:
            parser.error(str(error))
    elif not args.text or not args.word:
        parser.error("--text va --word kerak")
    else:
        try:
            print(display(suggest(args.text, args.word, args.occurrence,
                                  None if args.offline else (args.model or preferred_checkpoint())), not args.offline))
        except (ValueError, OSError) as error:
            parser.error(str(error))
