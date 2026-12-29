"""Regression cases for scoped senses. No model, audio or live settings involved."""
from pathlib import Path
import unittest

from core import glossary as g
from core.term_context import ClauseContexts, scope

ROOT = Path(__file__).resolve().parents[1]


class SenseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = g.load_glossary_file(ROOT / "glossaries/铁道工程.txt")["entries"]

    def prompt(self, text, *history, table=None):
        table = self.table if table is None else table
        c = ClauseContexts()
        rows = [dict(text=line, start=i*5, end=i*5+4, confirmed=True)
                for i, line in enumerate((*history, text))]
        c.prepare(rows, 0, 1, table)
        entries = scope(table, recent=c.lookup(len(history)))
        terms = g.match_terms_for_text(text, entries, "中文", correct=False)
        return g.format_terms_prompt(terms, "中文", max_chars=220)

    def test_local_and_precise_longer_forms(self):
        for src, good, bad in [
            ("Explain the gauge of a railway track.", "轨距", "量规"),
            ("Check the gauge on this track.", "轨距", "量规"),
            ("Check the points on the siding.", "道岔", "观点"),
            ("Gauge widening on curves", "轨距加宽", "量规"),
            ("The gauge face of the outer rail is worn.", "钢轨工作边", "轨距"),
            ("The loading gauge and the construction gauge differ.", "装载限界", "轨距"),
            ("The construction gauge is specified.", "建筑限界", "轨距"),
            ("Check the cant on this railway curve.", "超高", "轨距"),
            ("The formation under the ballast needs drainage.", "路基面", "地层"),
            ("Verify the alignment of the new railway line.", "线形", "地层"),
            ("Inspect the formation level below the ballast.", "路基面高程", "水准仪"),
            ("Record the rail level after tamping.", "轨面高程", "水准仪"),
            ("The surveyor mounted the level on a tripod.", "水准仪", "轨面高程"),
            ("The head of the rail is worn.", "轨头", "轨底"),
            ("Measure the foot of the rail.", "轨底", "轨头"),
            ("The rail network is growing.", "铁路网", "钢轨"),
            ("This railway uses double track.", "双线", "双轨"),
            ("Inspect the damaged rail joint.", "钢轨接头", "节理"),
            ("We reviewed the train formation yesterday.", "列车编组", "路基面"),
        ]:
            with self.subTest(src=src):
                hints = self.prompt(src)
                self.assertIn("翻译成 " + good, hints)
                self.assertNotIn("翻译成 " + bad, hints)

    def test_abbreviated_mentions_and_topic_decay(self):
        cases = [
            ("本区间按标准轨距设计。", "Is the gauge unchanged?", "轨距"),
            ("Several railway gauges are in use.", "How do we select a gauge?", "轨距"),
            ("Set the points at the turnout.", "Are the points still locked?", "道岔"),
            ("Our signalling uses a block section.", "Is the next block clear?", "闭塞分区"),
            ("Survey the horizontal alignment.", "The alignment needs adjustment.", "线形"),
            ("Check the track cant on that curve.", "Measure the cant again.", "超高"),
            ("Inspect the formation surface.", "The formation must be compacted.", "路基面"),
            ("The train coupler is damaged.", "Replace the coupler.", "车钩"),
            ("Inspect the rail joint.", "The joint needs tightening.", "钢轨接头"),
            ("Passengers are on the station platform.", "Is the platform long enough?", "站台"),
            ("We will shorten the train headway.", "Reduce the headway further.", "行车间隔"),
        ]
        for first, next_line, word in cases:
            with self.subTest(next_line=next_line):
                self.assertIn("翻译成 " + word, self.prompt(next_line, first, "Let me explain."))
        self.assertIn("轨距", self.prompt("The gauge is unchanged.", cases[0][0], *["Next."]*4))
        self.assertNotIn("轨距", self.prompt("The gauge is unchanged.", cases[0][0], *["Next."]*9))
        self.assertNotIn("轨距", self.prompt("The gauge is unchanged.", cases[0][0], "We checked the oil pressure gauge."))
        self.assertNotIn("轨距", self.prompt("The gauge is unchanged.", cases[0][0], "Now let us discuss software."))
        # Repeating an inherited sense must not refresh the original evidence.
        self.assertNotIn("轨距", self.prompt("The gauge is unchanged.", cases[0][0], *["The gauge is unchanged."]*9))

    def test_unrelated_senses_override_even_strong_history(self):
        for first, other, bad in [
            ("Inspect both rails of the track.", "Please gauge the public reaction.", "轨距"),
            ("Standard gauge railway.", "The tyre pressure gauge reads low.", "轨距"),
            ("Measure the track gauge.", "A 12 gauge wire is missing.", "轨距"),
            ("The turnout is locked.", "She earned five points in a quiz.", "道岔"),
            ("Railway interlocking.", "The sign points towards the station.", "道岔"),
            ("Block section is occupied.", "The train will block the street.", "闭塞分区"),
            ("Block section is occupied.", "This block of apartments is for sale.", "闭塞分区"),
            ("The cant on the track is low.", "I cant make it to the railway station.", "超高"),
            ("Check the horizontal alignment.", "Text alignment is set to left.", "线形"),
            ("Check the formation surface.", "Birds flew in formation.", "路基面"),
            ("Check the optical level on the tripod.", "The noise level on this railway is low.", "水准仪"),
            ("Check the optical level on the tripod.", "The railway bridge is above water level.", "水准仪"),
            ("Trains are waiting.", "Play a single track from the album.", "单线"),
            ("The station platform is busy.", "Our social media platform is ready.", "站台"),
            ("The rail joint is damaged.", "His knee joint is swollen.", "钢轨接头"),
            ("Check the coupler between wagons.", "Optical couplers carry light.", "车钩"),
            ("The interlocking sets the route.", "The bus route has changed.", "进路"),
            ("Check train headway.", "We have finally made headway.", "行车间隔"),
        ]:
            with self.subTest(other=other):
                self.assertNotIn("翻译成 " + bad, self.prompt(other, first))
        for word in ["gauge", "formation", "alignment", "points", "cant", "joint"]:
            self.assertFalse(g.standalone_term(word, self.table))
        self.assertFalse(self.prompt("I checked the gauge."))

    def test_two_occurrences_and_an_explicit_topic_change(self):
        prior = "Check the railway track gauge."
        for text in ("The pressure gauge face is cracked.", "Switching topics, the gauge is broken.",
                     "Inspect the rail and gauge how much damage there is."):
            prompt = self.prompt(text, prior)
            self.assertNotIn("轨距", prompt)
            self.assertNotIn("钢轨工作边", prompt)
        hints = self.prompt("Check the gauge between the rails, then read the pressure gauge.")
        self.assertIn("压力表", hints)
        self.assertIn("轨距", hints)

    def test_noun_alone_cannot_reactivate_a_technical_reading(self):
        for first, other, term in [
            ("A turnout connects two lines.", "The points are in your account.", "道岔"),
            ("Check the rail formation surface.", "Actors rehearsed a new formation.", "路基面"),
            ("Inspect the horizontal alignment.", "Adjust the vertical alignment of the text.", "线形"),
            ("The ballast supports the sleepers.", "I reserved a sleeper on the night train.", "轨枕"),
            ("The site has a railway crossing.", "A ferry crossing needs two crews.", "道口"),
        ]:
            self.assertNotIn(term, self.prompt(other, first))
        for first, following, term in [
            ("Inspect both point machines.", "Check both sets of points.", "道岔"),
            ("The signal shows an occupied block.", "The second block is now clear.", "闭塞分区"),
            ("A passenger train is arriving.", "The platform will be extended.", "站台"),
            ("A freight wagon is in the yard.", "Replace the damaged coupler.", "车钩"),
            ("A level crossing is nearby.", "Will the crossing have barriers?", "道口"),
        ]:
            self.assertIn(term, self.prompt(following, first))

    def test_recent_independent_evidence_restores_topic_after_a_conflict(self):
        self.assertIn("车钩", self.prompt("Replace the damaged coupler.",
                                      "The optical coupler is offline.",
                                      "A locomotive is shunting wagons."))
        self.assertNotIn("车钩", self.prompt("Replace the damaged coupler.",
                                         "A locomotive is shunting wagons.",
                                         "The optical coupler is offline."))

    def test_per_track_retractions_ttl_and_reset(self):
        c = ClauseContexts()
        prev = dict(text="Track gauge is critical.", start=1, end=3, track="mic", confirmed=True)
        follow = dict(text="Check the gauge.", start=6, end=7, track="mic", confirmed=False)
        def hit():
            t = scope(self.table, recent=c.lookup(1))
            return any(e["src"]=="轨距" for e in g.match_terms_for_text(follow["text"], t, "中文"))
        for edits, expected in [({}, True), (dict(track="system"), False), (dict(confirmed=False), False),
                                (dict(text="An oil gauge."), False), ({}, True)]:
            c.prepare([dict(prev, **edits), follow], 0, 1, self.table)
            self.assertEqual(hit(), expected)
        c.prepare([prev, dict(follow, start=95)], 0, 1, self.table)
        self.assertFalse(hit())
        c.prepare([follow], 1, 2, self.table)
        self.assertFalse(hit())

    def test_other_builtin_scenes_and_user_dictionary_isolation(self):
        for name, first, following, switch, term in [
            ("AI", "The language model uses a token budget.", "Count the tokens.", "A subway token.", "词元"),
            ("ICT技术", "The 5G network uses a handover.", "The handover failed.", "A shift handover.", "小区切换"),
            ("商务洽谈", "The supplier sent a price quotation.", "Revise the quotation.", "A quotation from a novel.", "报价单"),
            ("交通工程-通用", "A roundabout junction reduces traffic speed.", "Exit the roundabout.", "A roundabout excuse.", "环形交叉口"),
        ]:
            with self.subTest(scene=name):
                table = g.load_glossary_file(ROOT / f"glossaries/{name}.txt")["entries"]
                self.assertIn(term, self.prompt(following, first, table=table))
                self.assertNotIn(term, self.prompt(switch, first, table=table))
        custom = g.IndexedTerms(g.parse_glossary_text("表盘\tgauge\t设备")[1])
        self.assertIn("表盘", self.prompt("Measure the track gauge.", table=custom))
        self.assertNotIn("轨距", self.prompt("Measure the track gauge.", table=custom))
