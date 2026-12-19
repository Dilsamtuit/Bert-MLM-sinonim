import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from app import suggest, MissingWord
from corpus import fit, rank
from unittest.mock import patch


class Tests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"words.txt"
        self.path.write_text("go‘zal chiroyli\n", encoding="utf8")

    def test_occurrence(self):
        result = suggest("Go'zal, go‘zal!", "goʻzal", 2, None, self.path)
        self.assertEqual(result, [(0, "chiroyli", "Go'zal, chiroyli!")])

    def test_boundary(self):
        with self.assertRaises(ValueError):
            suggest("uyda", "uy", path=self.path)

    def test_missing(self):
        with self.assertRaises(MissingWord):
            suggest("uy", "uy", path=self.path)

    @patch("gloss8.whole_scores", return_value=[-2.0])
    @patch("app.load_model", return_value=None)
    def test_whole_word_inflection(self, model, score):
        self.path.write_text("dunyo jahon\n", encoding="utf8")
        rows = suggest("Dunyoning", "dunyoning", model_name="models/lex8-39", path=self.path)
        self.assertEqual(rows, [(-2.0, "Jahonning", "Jahonning")])
        self.assertEqual(score.call_args.args[1:4], (0, 9, ["Jahonning"]))

    def test_context(self):
        counts = fit(["Bu katta uy."])
        self.assertGreater(rank(counts, "Bu", "katta", "uy"),
                           rank(counts, "Bu", "yangi", "uy"))
