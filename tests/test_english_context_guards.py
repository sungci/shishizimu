"""Context must constrain exact phrases and acronyms as well as short forms."""
from pathlib import Path
import unittest
from functools import lru_cache
from core import glossary
from core.term_context import ClauseContexts, scope

@lru_cache(None)
def table(name):
    return glossary.load_glossary_file(Path(__file__).resolve().parents[1]/"glossaries"/(name+".txt"))["entries"]

def terms(name, before, current, track="system"):
    entries = table(name)
    history = ClauseContexts()
    rows = [dict(track="system", text=before, confirmed=True, start=1, end=3),
            dict(track=track, text=current, confirmed=True, start=5, end=9)]
    history.prepare(rows, 0, 1, entries)
    scoped = scope(entries, recent=history.lookup(1))
    return {e["src"] for e in glossary.match_terms_for_text(current, scoped, "中文")}

class ExactConflictTest(unittest.TestCase):
    def test_mentions_arent_uses(self):
        for scene, term, phrase, real in [
            ("AI", "卷积神经网络", "The initials CNN are written in red ink.", "Train a CNN for image recognition."),
            ("ICT技术", "虚拟专用网", "She printed the letters V P N on a poster.", "Enable VPN access for employees."),
            ("交通工程-通用", "快速公交系统", "Spell the letters BRT out loud.", "A new BRT lane is open."),
            ("工民建筑工程", "暖通空调", "The letters HVAC on his shirt faded.", "Test the HVAC system for leaks."),
        ]:
            with self.subTest(term=term):
                self.assertNotIn(term, terms(scene,real,phrase))
                self.assertIn(term, terms(scene,"",real))

    def test_explicit_other_usage_overrides_a_long_exact_match(self):
        for scene, term, phrase, real in [
            ("AI","卷积神经网络","CNN broadcast live coverage from London.","A CNN classifies these images."),
            ("AI","模型微调","The violin needs some fine tuning.","Fine tuning can improve our language model."),
            ("工民建筑工程","箍筋","The horse rider adjusted both stirrups.","The concrete beam contains stirrups."),
            ("交通工程-通用","交织区","The fabric is in the weaving area.","The freeway weaving area is blocked."),
            ("铁道工程","道砟","The ship carries ballast in its hull.","The track ballast is clean."),
            ("铁道工程","轨道电路","An athlete ran the track circuit.","The railway track circuit detects trains."),
        ]:
            with self.subTest(term=term):
                self.assertNotIn(term, terms(scene,real,phrase))
                self.assertIn(term, terms(scene,"",real))

    def test_short_forms_follow_only_relevant_sense(self):
        for scene, term, prior, current, unrelated in [
            ("工民建筑工程","钢筋保护层","Inspect the concrete cover.","The cover is six centimetres thick.","The book cover is thick."),
            ("交通工程-通用","路肩","The road shoulder is damaged.","The shoulder is wide enough to park.","The shoulder hurts when I lift my arm."),
            ("交通工程-通用","信号相位","The signal timing is under review.","The phase allows vehicles to turn.","The next phase of the project starts today."),
            ("商务洽谈","利润率","We need a sustainable profit margin.","The margin rose by two percentage points.","Print a note in the page margin."),
            ("铁道工程","道岔","The crew inspected the railway switch rails.","The points were inspected at midnight.","The game ended with ten points."),
        ]:
            with self.subTest(term=term):
                self.assertIn(term, terms(scene, prior, current))
                self.assertNotIn(term, terms(scene, prior, current, "mic"))
                self.assertNotIn(term, terms(scene, prior, unrelated))

    def test_handover_requires_a_radio_context(self):
        self.assertIn("小区切换",terms("ICT技术","","During the handover the phone switched between two radio cells."))
        self.assertNotIn("小区切换",terms("ICT技术","","An office handover is scheduled."))
