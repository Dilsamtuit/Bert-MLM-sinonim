import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from app import suggest, MissingWord
from corpus import fit, rank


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

    def test_context(self):
        counts = fit(["Bu katta uy."])
        self.assertGreater(rank(counts, "Bu", "katta", "uy"),
                           rank(counts, "Bu", "yangi", "uy"))
