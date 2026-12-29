"""Ambiguous nouns and split words need affirmative evidence, including after topic switches."""
from pathlib import Path
import unittest

from core import glossary
from core.term_context import ClauseContexts, SCENES, scope

ROOT = Path(__file__).resolve().parents[1]
RAIL, ROAD, ICT, CIVIL, BIZ, AI = SCENES


class NounEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = {key: glossary.load_glossary_file(ROOT / "glossaries" / (key + ".txt"))["entries"]
                      for key in (RAIL, ROAD, CIVIL, BIZ)}

    def terms(self, scene, *texts):
        rows = [dict(text=t, start=i*4, end=i*4+3, confirmed=True, track="system")
                for i, t in enumerate(texts)]
        c = ClauseContexts()
        entries = self.tables[scene]
        c.prepare(rows, 0, 1, entries)
        scoped = scope(entries, recent=c.lookup(len(rows)-1))
        return {e["src"] for e in glossary.match_terms_for_text(texts[-1], scoped, "中文", correct=False)}

    def test_event_requires_compatible_use(self):
        cases = [
            (RAIL, "The commuter train has no seats left.", "Attach four coaches.", "客车",
             "Both football coaches were attached to our club."),
            (RAIL, "The goods train has reached the terminal.", "Unload the wagons first.", "货车",
             "They unloaded the wooden wagons on the farm."),
            (ROAD, "Each carriageway of the motorway has two lanes.", "The median needs a wider barrier.",
             "中央分隔带", "The median width of the sample changed."),
            (CIVIL, "We designed a deep foundation in weak soil.", "Drive each pile down to bedrock.", "基桩",
             "The pile of stones is three metres high."),
            (BIZ, "The buyer confirmed a purchase with the supplier.", "We will dispatch this order.", "订单",
             "Please dispatch them in reverse order."),
        ]
        for scene, context, text, target, rival in cases:
            with self.subTest(target=target):
                self.assertIn(target, self.terms(scene, context, text))
                self.assertNotIn(target, self.terms(scene, context, rival))
                self.assertNotIn(target, self.terms(scene, context, "Change the topic.", text))

    def test_local_compounds_and_verb_boundaries(self):
        for scene, text, target, rival in [
            (RAIL, "Two freight trains entered the yard.", "车场", "The freight trains stopped ten yards away."),
            (RAIL, "Inspect the wheel sets for axle wear.", "轮对", "The steering wheel set the car in motion."),
            (CIVIL, "The steel beam spans two columns.", "结构梁", "A laser beam crosses two steel columns."),
            (CIVIL, "This concrete column supports both girders.", "结构柱", "The newspaper column is about concrete."),
        ]:
            with self.subTest(target=target):
                self.assertIn(target, self.terms(scene, text))
                self.assertNotIn(target, self.terms(scene, text, rival))

    def test_does_not_force_bare_forms(self):
        for scene, text, target in [
            (RAIL, "We visited the yard.", "车场"),
            (RAIL, "Try the new wheel set.", "轮对"),
            (ROAD, "Explain the median.", "中央分隔带"),
            (CIVIL, "It is a large pile.", "基桩"),
            (CIVIL, "We can beam it across.", "结构梁"),
            (CIVIL, "The third column is empty.", "结构柱"),
            (BIZ, "We order new supplies.", "订单"),
        ]:
            with self.subTest(target=target):
                self.assertNotIn(target, self.terms(scene, text))
