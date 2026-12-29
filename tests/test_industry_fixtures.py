"""Integrity and schema checks for the English industry text fixtures."""
from collections import Counter
import hashlib
from pathlib import Path
import re
import unittest


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "industries"
SCENES = ("rail", "traffic", "ict", "civil", "business", "ai")
# File stem -> SHA-256 of UTF-8/LF, pairs per scene in SCENES order, context pairs.
SETS = {
    "hard": (
        "8099a6692c2c4c76d4289f76320beac36317066794a7a4178e2e94c56b63d259",
        (0, 0, 8, 8, 0, 0), 0,
    ),
    "holdout": (
        "db802110e535cae3fde153a4ad094ef5f9c73b9c395f0ca7e3a05c2f18c97228",
        (4, 4, 4, 4, 4, 4), 8,
    ),
    "unseen": (
        "9c82277aaca1f04e2bcfce8c5eafaa06747a08a0afc4a3249f5d44644c9d81e0",
        (8, 8, 8, 8, 8, 8), 18,
    ),
    "freshcheck": (
        "bb6ba718d949285f748efbd129e2431fb878c5808ea5eed80e16e1add0128df1",
        (6, 6, 6, 6, 6, 6), 12,
    ),
}
TAGS = {"sense", "context", "pronunciation", "compound", "phrase", "control"}


def source(name):
    # A Windows checkout may have converted LF line endings to CRLF.
    return (FIXTURES / f"{name}.tsv").read_bytes().replace(b"\r\n", b"\n")


class IndustryFixtures(unittest.TestCase):
    def test_frozen_sources(self):
        self.assertEqual({p.stem for p in FIXTURES.glob("*.tsv")}, set(SETS))
        for name, (expected, _, _) in SETS.items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256(source(name)).hexdigest(), expected)

    def test_groups_and_pairs(self):
        for name, (_, counts, context_pairs) in SETS.items():
            with self.subTest(name=name):
                rows = [line.split("|") for line in source(name).decode().splitlines()]
                self.assertEqual(len(rows), 2 * sum(counts))
                pairs = Counter()
                for positive, negative in zip(rows[::2], rows[1::2]):
                    self.assertEqual(positive[:2], negative[:2])
                    self.assertEqual((positive[2], negative[2]), ("+", "-"))
                    pairs[positive[0]] += 1
                self.assertEqual(pairs, Counter(dict(zip(SCENES, counts))))
                self.assertEqual(sum(row[1] == "context" for row in rows), 2 * context_pairs)

    def test_labels_and_english_text(self):
        targets = set()
        for name in SETS:
            for number, line in enumerate(source(name).decode().splitlines(), 1):
                with self.subTest(name=name, line=number):
                    fields = line.split("|")
                    self.assertIn(len(fields), {7, 8})
                    scene, tag, _, terms, accept, forbid, text, *prior = fields
                    self.assertIn(scene, SCENES)
                    self.assertIn(tag, TAGS)
                    self.assertEqual(bool(prior), tag == "context")
                    for field in (terms, accept, forbid):
                        for value in field.split("/"):
                            self.assertTrue(value and value.strip() == value)
                    self.assertTrue(set(accept.split("/")).isdisjoint(forbid.split("/")))
                    for phrase in (text, *prior):
                        self.assertRegex(phrase, r"^[A-Z][A-Za-z' ]+[.?]$")
                    self.assertTrue(any(
                        re.search(r"\b" + re.escape(term) + r"\b", text, re.IGNORECASE)
                        for term in terms.split("/")
                    ))
                    self.assertNotIn(text, targets)
                    targets.add(text)
        self.assertEqual(len(targets), 248)


if __name__ == "__main__":
    unittest.main()
