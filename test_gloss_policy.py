"""Policy tests run without private dictionary files or neural weights."""
import unittest
from unittest.mock import patch
from gloss8 import GlossEngine
from gloss_policy import GlossPolicy, render


def mock_engine(policy):
    engine = GlossEngine.__new__(GlossEngine)
    engine.policy = policy
    engine.syn = {"olam":{"dunyo"}, "kiritma":{"qayd"}}
    engine.heads, engine.dictionary = policy.inventory({"sport","yo'nalish","bormoq"}, engine.syn)
    engine.idx = {head:i for i,head in enumerate(engine.heads)}
    engine.light = True
    engine.model = None
    return engine


class GlossTests(unittest.TestCase):
    def setUp(self):
        self.e = mock_engine(GlossPolicy())

    @patch("gloss8.whole_scores", return_value=[-1.0])
    def test_contract(self, score):
        text = "Dunyo sportining rivojlanib borish tendensiyasida"
        r = self.e.translate(text)
        self.assertEqual(r["gloss_text"], "DUNYO SPORT RIVOJLANISH DAVOM ETISH YO‘NALISHI")
        self.assertEqual(r["glosses"][3], "DAVOM ETISH")
        self.assertEqual(r["tokens"][1]["affixes"], (("i","ning"),))
        self.assertEqual(r["tokens"][-1]["affixes"], (("si","da"),))
        self.assertEqual(score.call_args.args[3],["yo'nalishi"])
        for token in r["tokens"]:
            self.assertEqual(text[slice(*token["span"])],token["surface"])
            self.assertIn(token["gloss"], self.e.idx)

    def test_boundary_and_motion(self):
        for text in ("maktabga borish","olib borish","kirib borish",
                     "rivojlanib, borish","rivojlanib. Bormoqda"):
            self.assertNotIn("DAVOM ETISH", self.e.translate(text)["gloss_text"])
        for text in ("rivojlanib bormoqda","oʻsib borish","kengayib borishi"):
            self.assertIn("DAVOM ETISH", self.e.translate(text)["gloss_text"])

    def test_unsupported_and_ablated(self):
        text = "QWERTYLARIMDAN, KIRITMA!"
        out = self.e.translate(text)
        self.assertEqual(out["gloss_text"],"qwertylarimdan kiritma")
        self.assertEqual(out["aligned_text"],text.lower())
        self.assertEqual("".join(out["tokens"][0]["letters"]),"qwertylarimdan")
        old = mock_engine(GlossPolicy(None))
        self.assertEqual(old.translate("DUNYO RIVOJLANIB BORISH")["gloss_text"],"dunyo rivojlanib borish")
        self.assertEqual(self.e.translate("...")["aligned_text"],"...")

    @patch("gloss8.whole_scores", return_value=[-float("inf")])
    def test_failed_synonym(self, score):
        self.assertEqual(self.e.translate("TENDENSIYASIDA")["gloss_text"],"tendensiyasida")

    def test_missing_rule_head(self):
        self.e.idx.pop("davom etish")
        self.assertEqual(self.e.translate("Rivojlanib borish")["gloss_text"],"RIVOJLANISH borish")

    def test_orthography_and_longest_match(self):
        for mark in "'‘’ʻʼ`":
            self.assertEqual(self.e.translate("YO"+mark+"NALISHI")["gloss_text"], "YO‘NALISHI")
        self.assertEqual(render("ma'no"), "MA’NO")
        self.assertEqual(self.e.translate("Davom etish")["glosses"],["DAVOM ETISH"])
