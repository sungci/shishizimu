"""Full-utterance English repair and strict, session-local preview reuse."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import os
import unittest
from unittest.mock import AsyncMock, patch

from core import glossary as gl
from core.term_context import scope
from tests.test_server_app import _load_server_module


@lru_cache(None)
def terms(name):
    path = Path(__file__).resolve().parents[1] / "glossaries" / (name + ".txt")
    return gl.load_glossary_file(path)["entries"]


class EvidenceTests(unittest.TestCase):
    def test_repairs_need_local_evidence_across_scenes(self):
        for name, text, before, after in (
            ("工民建筑工程", "The Mason replaced a crack lentil above the doorway", "lentil", "lintel"),
            ("工民建筑工程", "Inspect the form word before pouring concrete into this column.", "form word", "formwork"),
            ("工民建筑工程", "Check the force lab for cracks near the column.", "force lab", "floor slab"),
            ("工民建筑工程", "Check the load rating of the force lab under the heavy racks.", "force lab", "floor slab"),
            ("工民建筑工程", "The new beam form work needs bracing before the pour.", "form work", "formwork"),
            ("铁道工程", "Replace the broken concrete slipper beneath the rails.", "slipper", "sleeper"),
            ("交通工程-通用", "The city built a new side walk for pedestrians along the road.", "side walk", "sidewalk"),
            ("ICT技术", "Connect the wireless rooter to the Ethernet cable.", "rooter", "router"),
            ("商务洽谈", "The winning bitter must submit the tender documents.", "bitter", "bidder"),
            ("AI", "Train the neural net work on this dataset.", "neural net work", "neural network"),
            ("AI", "During model training reduce the learning late after 20 epochs.", "learning late", "learning rate"),
        ):
            with self.subTest(before=before):
                self.assertEqual(gl.corrected_final(text, terms(name)), text.replace(before, after))

    def test_rival_sense_or_weak_evidence_stays_literal(self):
        for name, text in (
            ("工民建筑工程", "The mason had lentil soup below the window."),
            ("工民建筑工程", "Inspect the crack in the lentil sorter near the wall."),
            ("工民建筑工程", "A lentil is in the doorway."),
            ("工民建筑工程", "The force lab tested the reinforced concrete column."),
            ("工民建筑工程", "The new force lab is near a cracked column in the building."),
            ("工民建筑工程", "The force lab on the ground floor has a new concrete beam."),
            ("工民建筑工程", "Can this permit form work at the concrete site?"),
            ("工民建筑工程", "The engineer explained the form word in this language manual."),
            ("工民建筑工程", 'The bricklayer installed a steel "lentil" over the door.'),
            ("工民建筑工程", "The product is named Force Lab for concrete load checks."),
            ("工民建筑工程", "The contractor poured concrete. Does this form work for you?"),
            ("铁道工程", "A passenger lost a bedroom slipper beside the railway track."),
            ("交通工程-通用", "Walk on this side of the road and let the cars pass."),
            ("ICT技术", "The drain rooter is beside the wireless network router."),
            ("商务洽谈", "The losing bidder was bitter about losing the tender."),
            ("AI", "Train the decision three on the new dataset."),
            ("AI", "The team made the decision three days before model training."),
        ):
            with self.subTest(text=text):
                self.assertEqual(gl.corrected_final(text, terms(name)), text)

    def test_stale_or_conflicting_anchors_cannot_force_a_repair(self):
        normal = terms("工民建筑工程")
        text = "The lentil has arrived."
        recent = scope(normal, recent=(("@过梁", 3),))
        self.assertEqual(gl.corrected_final(text, recent), text)
        for line in ["Inspect the door lentil and the concrete beam form work before pouring.",
                     "The lentil soup is hot. The beam above our door is cracked."]:
            self.assertEqual(gl.corrected_final(line, recent), line)
        self.assertEqual(gl.corrected_final("Check a cracked lentil above the doorway.", ()),
                         "Check a cracked lentil above the doorway.")

    def test_dictionary_and_transcript_protection(self):
        original = "The bricklayer replaced the cracked lentil over the window."
        t = terms("工民建筑工程")
        self.assertEqual(gl.corrected_input(original, t), original)
        self.assertEqual(gl.corrected_final(original, terms("AI")), original)
        item = next(dict(e) for e in t if e["src"] == "过梁")
        duplicate = dict(item, src="另一释义")
        for other in (duplicate, dict(item, src="特定项目", dst="cracked lentil")):
            table = gl.IndexedTerms([item, other], scene="工民建筑工程")
            self.assertEqual(gl.corrected_final(original, table), original)
        longer = "Do not remove the cracked lentil over door 42."
        self.assertIn(gl.corrected_final(longer, t), (longer, longer.replace("lentil", "lintel")))


class StreamSafety(unittest.IsolatedAsyncioTestCase):
    async def test_reuse_stays_in_track_and_session_and_never_supplies_a_final(self):
        with patch.dict(os.environ, MT_STREAMREVISE="1"):
            s = _load_server_module()
        state = s.SessionState(epoch=31)
        snap = replace(s._get_glossary_snapshot(), entries=terms("工民建筑工程"), glossary_id="工民建筑工程")
        raw = "Replace the cracked lentil above the doorway."
        async def run(st, snapshot, track="system"):
            lane = s.RevisionLane((1, "双语互译", "a", 0, "i", (), "中文"), current=raw,
                                  pending=raw, requested=raw, track=track)
            await s._revise_track(st, lane, snapshot)
            return lane.translation
        with patch.object(s, "translate_one", AsyncMock(return_value="草稿")) as mt:
            await run(state, snap)
            self.assertEqual(mt.await_args.args[0], raw)
            self.assertEqual(await run(state, snap), "草稿")
            self.assertEqual(mt.await_count, 1)
            await run(state, snap, "mic")
            await run(state, replace(snap, cache_version="another"))
            await run(state, replace(snap, entries=scope(snap.entries, recent=(("@过梁", 3),))))
            await run(s.SessionState(epoch=32), snap)
            self.assertEqual(mt.await_count, 5)
            self.assertFalse(state.text_translations)
            await s._render_clause(raw, "双语互译", snap)
            self.assertEqual(mt.await_args.args[0], raw.replace("lentil", "lintel"))
            self.assertIsNone(mt.await_args.kwargs.get("previous"))
            state.reset_prefix()
            await run(state, snap)
            self.assertEqual(mt.await_count, 7)
