"""Real scene tables, including short forms after a change of meaning."""
from pathlib import Path
import unittest

from core import glossary as g
from core.term_context import ClauseContexts, SCENES, scope

ROOT = Path(__file__).resolve().parents[1]

# scene, complete reference, follow-up, plausible competing meaning, expected term
REFERENCES = (
    ("铁道工程", "Inspect the rolling stock.", "The stock is continuously in use.",
     "The stock price fell while the trains were idle.", "机车车辆"),
    ("AI", "Review the neural network weights.", "Quantize the weights.",
     "They lift weights before training.", "神经网络权重"),
    ("AI", "Set up the AI agent.", "The agent can invoke tools.",
     "The travel agent uses a new model.", "智能体"),
    ("ICT技术", "Check the network switch.", "Reboot the switch.",
     "He reset the light switch next to the router.", "网络交换机"),
    ("ICT技术", "Inspect the data packets.", "The packet was dropped.",
     "We dropped a packet of sugar at the server room.", "数据包"),
    ("工民建筑工程", "Measure the concrete cover.", "The cover is thirty millimetres.",
     "The book cover shows a concrete building.", "钢筋保护层"),
    ("工民建筑工程", "Monitor ground settlement.", "The settlement reached 15 mm.",
     "The parties reached a legal settlement.", "地面沉降"),
    ("商务洽谈", "Prepare the bid bond.", "The bond expires next week.",
     "A government bond expires next year.", "投标保证金"),
    ("交通工程-通用", "Measure traffic volume.", "The volume is 500 vehicles per hour.",
     "Please increase the volume on the car radio.", "交通流量"),
    ("交通工程-通用", "Time the traffic signals.", "The signal turned red.",
     "The mobile signal is weak on this highway.", "交通信号灯"),
)


def row(text, start, track="system", confirmed=True):
    return dict(text=text, track=track, start=start, end=start+2, confirmed=confirmed)


class EnglishSenses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = {s: g.load_glossary_file(ROOT / "glossaries" / f"{s}.txt")["entries"]
                      for s in SCENES}

    def names(self, scene, current, *history):
        rows = [row(src, i*4) for i, src in enumerate((*history, current))]
        ctx = ClauseContexts()
        table = self.tables[scene]
        ctx.prepare(rows, 0, 1, table)
        terms = scope(table, recent=ctx.lookup(len(history)))
        return {m["src"] for m in g.match_terms_for_text(current, terms, "中文", correct=False)}

    def test_qualified_reference_in_each_scene(self):
        for scene, first, following, _, term in REFERENCES:
            with self.subTest(scene=scene, term=term):
                self.assertIn(term, self.names(scene, following, first, "One more detail."))
                self.assertNotIn(term, self.names(scene, following))

    def test_competing_use_and_later_recovery(self):
        for scene, first, following, competing, term in REFERENCES:
            with self.subTest(scene=scene, term=term):
                self.assertNotIn(term, self.names(scene, competing, first))
                self.assertNotIn(term, self.names(scene, following, first, competing))
                self.assertIn(term, self.names(scene, following, first, competing, first))

    def test_rail_nouns_and_compounds(self):
        for src, term in (
            ("Shunt the wagons at the rail yard.", "货车"),
            ("Attach two coaches to the train.", "客车"),
            ("Consider the empty movements of these wagons.", "空车走行"),
            ("The railway introduced a uni gauge policy.", "统一轨距政策"),
            ("The rolling stock requires maintenance activities.", "维修作业"),
            ("The railway has a wider gauge than the old line.", "轨距"),
        ):
            with self.subTest(src=src):
                self.assertIn(term, self.names("铁道工程", src))
        for term in ("货车", "客车"):
            self.assertIn(term, self.names("铁道工程", "The wagons will differ, and so will the coaches.",
                                           "Different rolling stock will be required."))
        self.assertIn("轨距", self.names("铁道工程", "A wider gauge or a smaller gauge?",
                                           "Several railway gauges are in use."))

    def test_ambiguous_nouns_and_verbs_inside_professional_sentences(self):
        for scene, source, bad in (
            ("铁道工程", "Inspect activities at the railway station.", "活度"),
            ("铁道工程", "They scheduled maintenance activities for the rolling stock.", "活度"),
            ("铁道工程", "This stock rail is under inspection.", "机车车辆"),
            ("铁道工程", "The railway yard has a horse drawn wagon.", "货车"),
            ("铁道工程", "The basketball coach is on the train.", "客车"),
            ("铁道工程", "They coach the new railway crew.", "客车"),
            ("铁道工程", "The locomotive was idle for a long period of time.", "周期"),
            ("ICT技术", "Please switch the network to another router.", "网络交换机"),
            ("AI", "Prompt delivery of training materials is critical.", "提示词"),
            ("商务洽谈", "Water damages the supplier's documents.", "损害赔偿"),
            ("工民建筑工程", "Please cover the concrete with wet cloth.", "钢筋保护层"),
        ):
            with self.subTest(source=source):
                self.assertNotIn(bad, self.names(scene, source, "Inspect the rolling stock."))
        self.assertIn("活度", self.names("铁道工程", "Measure radionuclide activity in the sample."))
        self.assertIn("提示词", self.names("AI", "Edit the prompt for the language model."))
        self.assertIn("损害赔偿", self.names("商务洽谈", "The court awarded damages for breach of contract."))

    def test_stock_requires_evidence_and_does_not_renew_itself(self):
        scene, first, following, _, term = REFERENCES[0]
        self.assertIn(term, self.names(scene, following, "机车车辆进入车辆段。"))
        self.assertNotIn(term, self.names(scene, following, "Railway infrastructure is in use."))
        self.assertNotIn(term, self.names(scene, following, first, *([following]*5)))
        self.assertNotIn(term, self.names(scene, following, first, "Switching topics."))
        self.assertNotIn(term, self.names(scene, "The stock is ready.", first))

    def test_revision_and_channel_isolation(self):
        scene, first, following, _, term = REFERENCES[0]
        ctx = ClauseContexts()
        table = self.tables[scene]
        for previous, elapsed, expected in (
            (row(first, 0), 4, True),
            (row(first, 0, track="mic"), 4, False),
            (row(first, 0, confirmed=False), 4, False),
            (row(first, 0), 44, False),
            (row(first, 0), 4, True),
            (row("The stock market fell.", 0), 4, False),
        ):
            with self.subTest(previous=previous, elapsed=elapsed):
                ctx.prepare([previous, row(following, elapsed)], 0, 1, table)
                terms = scope(table, recent=ctx.lookup(1))
                names = {m["src"] for m in g.match_terms_for_text(following, terms, "中文", correct=False)}
                self.assertEqual(term in names, expected)

    def test_short_aliases_are_unique_and_never_force_isolated_words(self):
        for scene, term, aliases in (
            ("铁道工程", "机车车辆", "stock"),
            ("铁道工程", "货车", "wagon wagons"),
            ("铁道工程", "客车", "coach coaches"),
            ("AI", "神经网络权重", "weight weights"),
            ("AI", "智能体", "agent agents"),
            ("ICT技术", "网络交换机", "switch switches"),
            ("ICT技术", "数据包", "packet packets"),
            ("工民建筑工程", "地面沉降", "settlement settlements"),
            ("工民建筑工程", "钢筋保护层", "cover covers"),
            ("商务洽谈", "投标保证金", "bond bonds"),
            ("交通工程-通用", "交通流量", "volume volumes"),
            ("交通工程-通用", "交通信号灯", "signal signals"),
        ):
            table = self.tables[scene]
            for alias in aliases.split():
                with self.subTest(scene=scene, alias=alias):
                    matches = {table[i]["src"] for lang, i, _ in table.lookup.forms[alias] if lang >= 2}
                    self.assertEqual(matches, {term})
                    self.assertFalse(g.standalone_term(alias, table))

    def test_related_vehicle_nouns_across_subtitle_breaks(self):
        history = "This rolling stock is now in service."
        for text, term in (("The wagons will be different.", "货车"),
                           ("The coaches will be different.", "客车"),
                           ("This empty movement has a cost.", "空车走行"),
                           ("We plan to reduce empty running.", "空车走行")):
            with self.subTest(text=text):
                self.assertIn(term, self.names("铁道工程", text, history))
                self.assertNotIn(term, self.names("铁道工程", text))
                self.assertNotIn(term, self.names("铁道工程", text, history, "The stock market closed."))

    def test_general_domain_cues_do_not_override_specific_non_technical_meanings(self):
        for scene, sentence, term in (
            ("铁道工程", "The railway club studies empty movements in modern dance.", "空车走行"),
            ("铁道工程", "Our railway football team hired different coaches.", "客车"),
            ("AI", "The FBI agent checked the AI laboratory.", "智能体"),
            ("ICT技术", "I flipped the switch beside the router.", "网络交换机"),
            ("交通工程-通用", "The digital signal at the intersection is noisy.", "交通信号灯"),
            ("商务洽谈", "The bidder values the family bond.", "投标保证金"),
            ("工民建筑工程", "Please cover the rebar with a tarp.", "钢筋保护层"),
        ):
            with self.subTest(source=sentence):
                self.assertNotIn(term, self.names(scene, sentence))
