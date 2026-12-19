"""Project-specific gloss inventory and context tests, separate from the original lexicon."""
import json
import re
from pathlib import Path

from morphology import Dictionary, TOKEN, norm, restore

POLICY = Path(__file__).with_name("gloss_policy.json")


def render(head):
    # Use the Uzbek letter mark in o‘/g‘ and the separation mark in e.g. ma’no.
    return re.sub("([OG])'", r"\1‘", head.upper()).replace("'", "’")


class GlossPolicy:
    def __init__(self, path=POLICY):
        data = json.loads(path.read_text(encoding="utf-8-sig")) if path else {}
        self.heads = {norm(x) for x in data.get("heads", [])}
        self.converbs = {norm(k): norm(v) for k, v in data.get("converbs", {}).items()}
        self.contexts = {norm(x) for x in data.get("process_contexts", [])}
        self.verbs = {norm(x) for x in data.get("auxiliary_forms", [])}
        self.continuation = norm(data.get("continuation", ""))
        self.equivalents = {norm(k): norm(v) for k, v in data.get("equivalents", {}).items()}

    def inventory(self, signs, synonyms):
        heads = sorted({norm(x) for x in signs if TOKEN.search(x)} | self.heads)
        entries = set(heads) | set(synonyms) | set(self.equivalents) | set(self.converbs)
        if "borish" in self.verbs:
            entries.add("borish")
        return heads, Dictionary(entries)

    def override(self, text, token, previous, index):
        """Return a licensed label and its route. Punctuation blocks the auxiliary reading."""
        surface = norm(token.surface)
        if surface in self.converbs and self.converbs[surface] in index:
            return self.converbs[surface], "converb"
        if (previous is not None and norm(previous.surface) in self.contexts
                and text[previous.end:token.start].isspace()
                and (surface in self.verbs or token.lemma == "borish" and "borish" in self.verbs)
                and self.continuation in index):
            return self.continuation, "continuation"
        return None

    def alternatives(self, token, synonyms, index):
        base = token.lemma
        licensed = set(synonyms.get(base, set())) & index.keys()
        if base in self.equivalents:
            target = self.equivalents[base]
            # Preserve the third-person possessive only where explicitly licensed.
            possessed = restore(target, ("si",))
            if token.affixes[0] and token.affixes[0][0] in ("i", "si") and possessed in index:
                licensed.add(possessed)
            elif target in index:
                licensed.add(target)
        return sorted(licensed)
