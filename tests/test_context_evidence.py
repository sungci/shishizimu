"""Cross-sentence evidence must be direct, track-local, and short-lived."""
from pathlib import Path
import unittest

from core import glossary, term_senses
from core.term_context import ClauseContexts, SCENES, scope

ROOT = Path(__file__).resolve().parents[1]
RAIL, ROAD, ICT, CIVIL, BIZ, AI = SCENES
EVENTS = (
    (ROAD, "A roadside camera counts vehicles entering the city from the north.",
     "The volume almost doubles in the evening peak.", "交通流量"),
    (ICT, "Our wireless network is experiencing radio interference.",
     "The channel is shared by several nearby devices.", "无线信道"),
    (CIVIL, "The crew placed reinforcing bars before pouring concrete.",
     "The cover must be forty millimetres thick.", "钢筋保护层"),
    (BIZ, "The tender requires each bidder to submit a bank guarantee.",
     "The bond will expire on Friday.", "投标保证金"),
    (AI, "We trained a neural network on eight GPUs.",
     "Quantize the weights before deployment.", "神经网络权重"),
    (RAIL, "The depot overhauls passenger carriages and locomotives.",
     "Most of the stock remains in service.", "机车车辆"),
)


def row(src, start=0, track="system", confirmed=True):
    return dict(text=src, start=start, end=start + 2, track=track, confirmed=confirmed)


class EventEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = {key: glossary.load_glossary_file(ROOT / "glossaries" / (key + ".txt"))["entries"]
                      for key in SCENES}

    def before(self, scene, rows):
        c = ClauseContexts()
        c.prepare(rows, 0, 1, self.tables[scene])
        return c.lookup(len(rows) - 1)

    def terms(self, scene, *texts):
        rows = [row(src, i * 3) for i, src in enumerate(texts)]
        entries = scope(self.tables[scene], recent=self.before(scene, rows))
        return {e["src"] for e in glossary.match_terms_for_text(texts[-1], entries, "中文", correct=False)}

    def test_confirmed_event_needs_local_usage(self):
        for scene, context, current, target in EVENTS:
            with self.subTest(scene=scene):
                self.assertIn(target, self.terms(scene, context, current))
                self.assertNotIn(target, self.terms(scene, current))
        self.assertNotIn("交通流量", self.terms(ROAD, EVENTS[0][1], "Look at the volume."))
        self.assertNotIn("无线信道", self.terms(ICT, EVENTS[1][1], "The channel is new."))

    def test_event_is_one_confirmed_turn_on_the_same_track(self):
        for scene, context, current, target in EVENTS:
            with self.subTest(scene=scene):
                for rows in (
                    [row(context, confirmed=False), row(current, 4)],
                    [row(context, track="mic"), row(current, 4)],
                    [row(context), row(current, 24)],
                    [row(context), row(current, 4), row(current, 8)],
                    [row(context), row("Switching topics.", 4), row(current, 8)],
                ):
                    self.assertNotIn("@" + target, dict(self.before(scene, rows)))
                interleaved = [row(context), row("Other speaker.", 2, "mic"), row(current, 4)]
                self.assertEqual(3, dict(self.before(scene, interleaved)).get("@" + target))

    def test_no_renewal_after_revision(self):
        ctx = ClauseContexts()
        table = self.tables[ROAD]
        rows = [row(EVENTS[0][1]), row(EVENTS[0][2], 4)]
        ctx.prepare(rows, 0, 1, table)
        self.assertIn("@交通流量", dict(ctx.lookup(1)))
        rows[0] = row("Our new camera records sound.")
        ctx.prepare(rows, 0, 1, table)
        self.assertNotIn("@交通流量", dict(ctx.lookup(1)))

    def test_nearby_words_do_not_grant_a_sense_if_they_are_unrelated(self):
        for scene, unrelated, current, target in (
            (ROAD, "The camera counts stars. Cars park here.", EVENTS[0][2], "交通流量"),
            (ROAD, "We count the volume of water carried by trucks.", EVENTS[0][2], "交通流量"),
            (ICT, "The wireless keyboard is blue.", EVENTS[1][2], "无线信道"),
            (ICT, "We connected two wireless speakers to share music.", EVENTS[1][2], "无线信道"),
            (AI, "Three employees completed their training.", EVENTS[4][2], "神经网络权重"),
            (BIZ, "Two bids were rejected.", EVENTS[3][2], "投标保证金"),
        ):
            with self.subTest(unrelated=unrelated):
                self.assertNotIn(target, self.terms(scene, unrelated, current))

    def test_unambiguous_compound_and_contrary_usage_beat_the_old_event(self):
        road, ict = EVENTS[0][1], EVENTS[1][1]
        for text in (
            "The volume of concrete fell at the evening peak.",
            "Turn up the volume during rush hour.",
            "The hourly volume of freight is measured in tonnes.",
            "The second volume describes vehicles.",
            "The sales volume peaked after the diversion.",
        ):
            with self.subTest(text=text):
                self.assertNotIn("交通流量", self.terms(ROAD, road, text))
        for text in (
            "The TV channel is shared by several devices.",
            "Our team uses the same Slack channel.",
            "The left channel carries audio data.",
            "We sent an invoice via a private channel.",
            "The memory controller assigns one channel to each module.",
            "Each optical channel has a different wavelength.",
            "The ferry entered a different shipping channel.",
        ):
            with self.subTest(text=text):
                self.assertNotIn("无线信道", self.terms(ICT, ict, text))
        self.assertEqual({"信道带宽"}, self.terms(ICT, ict, "Measure the channel bandwidth."))
        self.assertIn("无线信道", self.terms(ICT, "Scan all wireless channels."))
        self.assertFalse(glossary.standalone_term("channel", self.tables[ICT]))
        self.assertTrue(term_senses.conflicts_with_extension(
            ICT, "Move to another channel", "Move to another channel on the television."))

    def test_independent_subject_and_action_support_for_more_than_one_wording(self):
        for scene, previous, current, target in (
            (ROAD, "We recorded every car crossing this bridge.", "Which interval had the highest volume?", "交通流量"),
            (ROAD, "The induction loops count trucks on both lanes.", "Volume peaked on weekdays.", "交通流量"),
            (ICT, "The two access points interfere with one another.", "Are they on the same channel?", "无线信道"),
            (ICT, "The router operates on the 5 GHz band.", "Try a different channel.", "无线信道"),
        ):
            with self.subTest(previous=previous):
                self.assertIn(target, self.terms(scene, previous, current))

    def test_construction_context_can_confirm_a_candidate_but_does_not_inject_a_word(self):
        for text, target in (
            ("The masonry over the entrance opening is cracked.", "过梁"),
            ("The post-tensioning tendons need locating.", "楼板"),
            ("The pump delivers concrete for the next pour.", "模板"),
            ("The formwork for the retaining wall needs bracing.", "模板"),
        ):
            with self.subTest(text=text):
                rows = [row(text), row("Can we proceed?", 4)]
                self.assertEqual(3, dict(self.before(CIVIL, rows)).get("@" + target))
                self.assertNotIn(target, self.terms(CIVIL, text, "Can we proceed?"))
                self.assertNotIn("@" + target, dict(self.before(CIVIL, rows + [row("Next.", 8)])))
        for text in ("The window is open.", "Wait for the pump.", "We saw a wall.", "The concrete is wet."):
            signals = dict(self.before(CIVIL, [row(text), row("Next.", 4)]))
            self.assertTrue({"@模板", "@楼板", "@过梁"}.isdisjoint(signals))
        self.assertIn("模板", self.terms(CIVIL, "Remove the formwork only after curing."))
        self.assertIn("模板支撑", self.terms(CIVIL, "Check the formwork support."))
        self.assertNotIn("模板", self.terms(CIVIL, "Does this form work offline?"))

    def test_word_boundaries_and_metalinguistic_examples(self):
        for scene, prev, follow, target in (
            (ROAD, "The county sends cars to our branch.", EVENTS[0][2], "交通流量"),
            (ROAD, "The festival countdown starts when the cars arrive.", EVENTS[0][2], "交通流量"),
            (ROAD, "The road is clear, but the survey covers restaurants.", EVENTS[0][2], "交通流量"),
            (ROAD, "The cars were sold, but we count visitors.", EVENTS[0][2], "交通流量"),
            (ROAD, 'Translate the phrase "counting vehicles" into German.', EVENTS[0][2], "交通流量"),
            (ICT, "They heard a radio report about local bandits.", EVENTS[1][2], "无线信道"),
            (ICT, "We discussed wireless mice, but the interference was political.", EVENTS[1][2], "无线信道"),
            (ICT, "We played a radio broadcast on another frequency.", EVENTS[1][2], "无线信道"),
        ):
            with self.subTest(previous=prev):
                self.assertNotIn(target, self.terms(scene, prev, follow))

    def test_wireless_alias_requires_a_noun_and_loses_to_a_new_sense(self):
        old = EVENTS[1][1]
        for current in (
            "Please channel the signal to a different device.",
            "They channel their energy into different activities.",
            "Channel the data to the nearby devices.",
            "The gateway channels all the data to another device.",
        ):
            with self.subTest(current=current):
                self.assertNotIn("无线信道", self.terms(ICT, old, current))
        self.assertIn("无线信道", self.terms(ICT, old, "Choose a different channel to transmit."))
        self.assertNotIn("无线信道", self.terms(
            ICT, "Select a wireless channel.", "The TV channel shows comedy.", "Try a different channel."))

    def test_immediate_event_can_be_replaced_by_a_new_concrete_reference(self):
        self.assertIn("交通流量", self.terms(
            ROAD, "The volume of water fell.", "The counter tracked cars at the junction.",
            "The hourly volume is down again."))
        self.assertIn("无线信道", self.terms(
            ICT, "Our satellite uplink uses the Ku band.", "What is the assigned channel width?"))
