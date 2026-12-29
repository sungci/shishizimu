"""Guarded compounds, exact related referents, and ordinary uses across all scenes."""
from pathlib import Path
import unittest

from core import glossary as g
from core.term_context import ClauseContexts, SCENES, scope


ROOT = Path(__file__).resolve().parents[1]
RAIL, ROAD, ICT, CIVIL, BIZ, AI = SCENES


def row(src, sec, *, track="system", confirmed=True):
    return dict(text=src, start=sec, end=sec + 2, track=track, confirmed=confirmed)


# History, local action, intended reading, explicit counterexample
FOLLOWUPS = (
    (RAIL, "Examine the LHB coaches in the depot.", "The coaches need new suspension.", "客车",
     "The cricket coaches were suspended after the match."),
    (RAIL, "We added two classification tracks.", "The yard needs more capacity.", "车场",
     "A delivery van is parked in the front yard."),
    (RAIL, "First inspect this turnout.", "The frog is powered.", "辙叉",
     "The frog in the pond is green."),
    (ROAD, "Traffic lights control the intersection.", "Each cycle lasts sixty seconds.", "信号周期",
     "The washing machine cycle lasts an hour."),
    (ICT, "Configure the Ethernet switch.", "Two ports are disabled.", "网络端口",
     "The river ports are closed to shipping."),
    (CIVIL, "They reinforced a suspended floor slab.", "The slab is supported by four columns.", "楼板",
     "They cut a slab of chocolate."),
    (BIZ, "Submit the irrevocable letter of credit.", "The bank amended this credit.", "信用证",
     "The bank increased my credit limit."),
    (AI, "The transformer uses multi-head attention.", "Prune the heads with the smallest scores.", "注意力头",
     "The department heads discuss quarterly scores."),
)


class CompoundContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = {scene: g.load_glossary_file(ROOT / "glossaries" / (scene + ".txt"))["entries"]
                      for scene in SCENES}

    def terms(self, scene, *rows):
        entries = self.tables[scene]
        ctx = ClauseContexts()
        ctx.prepare(rows, 0, 1, entries)
        scoped = scope(entries, recent=ctx.lookup(len(rows) - 1))
        return {item["src"] for item in g.match_terms_for_text(rows[-1]["text"], scoped, "中文", correct=False)}

    def names(self, scene, *texts):
        return self.terms(scene, *(row(s, i * 4) for i, s in enumerate(texts)))

    def test_whole_phrases_override_competing_heads(self):
        cases = (
            (RAIL, "The I C F coaches will be refurbished.", "ICF型客车", "客车"),
            (RAIL, "LHB coaches were designed for high speeds.", "LHB型客车", "客车"),
            (RAIL, "They plan to add a hump yard here.", "驼峰调车场", "驼峰编组场"),
            (RAIL, "Do not forget a yard lead.", "牵出线", "车场"),
            (RAIL, "Add another classification track.", "调车线", "轨道"),
            (RAIL, "The runaround track is long enough for a locomotive.", "机车绕行线", "轨道"),
            (ROAD, "We model lane capacity in the afternoon.", "车道通行能力", "道路通行能力"),
            (ICT, "The switch ports are tagged.", "交换机端口", "网络端口"),
            (CIVIL, "Reinforced concrete beams are heavy.", "钢筋混凝土梁", "结构梁"),
            (BIZ, "We received a tender bond.", "投标保证金", "履约保函"),
            (AI, "The model uses self-attention heads.", "自注意力头", "注意力头"),
        )
        for scene, src, target, other in cases:
            with self.subTest(scene=scene, target=target):
                found = self.names(scene, src)
                self.assertIn(target, found)
                self.assertNotIn(other, found)

    def test_followups_use_nearby_named_concepts_and_local_actions(self):
        for scene, source, text, target, rival in FOLLOWUPS:
            with self.subTest(scene=scene, target=target):
                self.assertIn(target, self.names(scene, source, "Let's look at the details.", text))
                self.assertNotIn(target, self.names(scene, source, rival))
                self.assertNotIn(target, self.names(scene, source, rival, text))

    def test_inferred_matches_do_not_renew_or_jump_channels(self):
        for scene, source, text, target, _ in FOLLOWUPS:
            with self.subTest(scene=scene, target=target):
                self.assertNotIn(target, self.names(scene, text))
                self.assertNotIn(target, self.names(scene, source, "Change the topic.", text))
                self.assertNotIn(target, self.names(scene, source, *([text] * 6)))
                self.assertNotIn(target, self.terms(scene, row(source, 0, confirmed=False), row(text, 4)))
                self.assertNotIn(target, self.terms(scene, row(source, 0, track="mic"), row(text, 4)))
                self.assertNotIn(target, self.terms(scene, row(source, 0), row(text, 44)))

    def test_safety_on_similar_nouns_and_verbs(self):
        for text, rejected in (
            ("An ICF coach helps me achieve my career goals.", {"ICF型客车", "客车"}),
            ("Two LHB coaches joined a local football club.", {"LHB型客车", "客车"}),
            ("Does your back yard lead directly to the garden?", {"牵出线", "车场"}),
            ("The two tracks in the album tell a story.", {"轨道"}),
            ("Track the train on your phone.", {"轨道"}),
            ("Please stop giving me the runaround.", {"机车绕行线"}),
            ("We run around the track twice before practice.", {"机车绕行线", "轨道"}),
            ("That frog is sitting beside the tracks.", {"辙叉"}),
            ("The turnout at the charity event was exceptional.", {"道岔"}),
            ("Switch the polarity of the wires.", {"转辙器"}),
        ):
            with self.subTest(text=text):
                found = self.names(RAIL, "The hump yard has many turnouts.", text)
                self.assertFalse(found & rejected, found & rejected)

    def test_technical_collocations_with_competing_senses(self):
        for scene, text, target in (
            (RAIL, "Connect this point rail to the frog.", "辙叉"),
            (RAIL, "The rails supply power to this frog.", "辙叉"),
            (RAIL, "Both the point rail and the stock rail were replaced.", "尖轨"),
            (RAIL, "We will build a yard with six tracks.", "车场"),
            (RAIL, "The yard has four sidings.", "车场"),
            (ROAD, "The capacity is 1200 vehicles per hour.", "道路通行能力"),
            (ICT, "Disable unused ports on the router.", "网络端口"),
            (AI, "The tokenizer emits one token for each word.", "词元"),
        ):
            with self.subTest(text=text):
                self.assertIn(target, self.names(scene, text))

    def test_named_railway_parts_seed_the_whole_activity(self):
        self.assertIn("机车绕行线", self.names(
            RAIL, "We need a longer yard lead.", "Move the two cars.", "Allow an extra runaround here."))
        self.assertIn("车场", self.names(RAIL, "Use the arrival and departure tracks.",
                                      "We need a larger yard."))
        self.assertIn("轨道", self.names(RAIL, "These switches lead to the turnouts.",
                                      "They need to lay more track."))
        self.assertNotIn("车场", self.names(RAIL, "Walk past the arrival and departure tracks.",
                                         "The yard is a mess."))

    def test_mixed_scenes_do_not_leak(self):
        for scene, text, rejected in (
            (ROAD, "The capacity of a battery is measured in ampere hours.", "道路通行能力"),
            (ICT, "He bought the switch ports for his favorite video games.", "交换机端口"),
            (CIVIL, "We bought a slab of marble for our countertop.", "楼板"),
            (BIZ, "Renew this credit card at the issuing bank.", "信用证"),
            (AI, "The doctor gave her two masks for the trip.", "注意力掩码"),
        ):
            with self.subTest(text=text):
                self.assertNotIn(rejected, self.names(scene, text))

    def test_two_raw_mentions_bridge_additional_short_rows_but_expire_by_time(self):
        for scene, first, current, target in (
            (RAIL, "Add a classification track.", "The yard needs more capacity.", "车场"),
            (AI, "Check the attention heads.", "Prune the heads.", "注意力头"),
            (ICT, "Check the network ports.", "The ports are disabled.", "网络端口"),
        ):
            with self.subTest(target=target):
                gap = ("All right.", "Let us continue.", "Yes.", "As I was saying.")
                self.assertNotIn(target, self.names(scene, first, *gap, current))
                self.assertIn(target, self.names(scene, first, first, *gap, current))
                self.assertNotIn(target, self.terms(scene, row(first, 0), row(first, 4), row(current, 45)))
                self.assertNotIn(target, self.names(scene, first, first, "Change the topic.", current))

    def test_alias_and_compound_losers_never_seed_the_next_row(self):
        self.assertNotIn("客车", self.names(
            RAIL, "The ICF coach explained career training.", "The coaches need new suspension."))
        self.assertNotIn("网络端口", self.names(
            ICT, "Nintendo Switch ports are for newer games.", "These ports are disabled."))
        self.assertNotIn("机车绕行线", self.names(
            RAIL, "Does your back yard lead to a path?", "We need an extra runaround."))

    def test_named_siblings_block_the_previous_reading(self):
        for reference, replacement, follow, expected, rival in (
            ("Check the bid bond.", "We requested a performance bond.",
             "The bond is valid for two years.", "履约保函", "投标保证金"),
            ("Discuss the net margin.", "Calculate our gross margin.",
             "The margin rose three percentage points.", "毛利率", "净利率"),
        ):
            with self.subTest(target=expected):
                first = self.names(BIZ, reference, replacement, follow)
                second = self.names(BIZ, replacement, reference, follow)
                self.assertIn(expected, first)
                self.assertNotIn(rival, first)
                self.assertIn(rival, second)
                self.assertNotIn(expected, second)
                self.assertNotIn(expected, self.names(BIZ, replacement, *([follow] * 5)))
        self.assertNotIn("履约保函", self.names(BIZ, "The performance bond expired.",
                                           "The savings bond was redeemed.", "Return the bond."))
        self.assertNotIn("毛利率", self.names(BIZ, "Check gross margin.",
                                          "Reset the page margin.", "The margin rose five percent."))
        self.assertFalse({"毛利率", "净利率", "利润率"} & self.names(
            BIZ, "Check gross margin and net margin.", "The margin rose four percent."))

    def test_boundary_cases_for_electrical_and_station_components(self):
        for text, target in (
            ("This is an electro frog.", "辙叉"),
            ("We should connect the yard lead to the arrival track.", "牵出线"),
            ("An industrial branch line needs an industry support yard.", "车场"),
            ("The track of a railway vehicle should be inspected.", "轨道"),
            ("We need a yard for the new turnouts.", "车场"),
        ):
            with self.subTest(text=text):
                self.assertIn(target, self.names(RAIL, text))
        for text, target in (
            ("Does the yard lead to the market?", "牵出线"),
            ("Run around track two for three laps.", "机车绕行线"),
            ("We are switching tracks on the album.", "调车线"),
            ("Keep track of all the railway tickets.", "轨道"),
            ("A toy electro frog sat in the pond.", "辙叉"),
        ):
            with self.subTest(text=text):
                self.assertNotIn(target, self.names(RAIL, text))

    def test_strong_device_first_and_rival_meaning_breaks_link(self):
        self.assertIn("交换机端口", self.names(ICT, "Inspect the network switch ports."))
        self.assertNotIn("网络端口", self.names(ICT, "Inspect the network switch ports."))
        self.assertNotIn("轨道", self.names(
            RAIL, "Inspect the turnout.", "Our race track looks perfect.", "Add another track."))

    def test_siblings_require_a_unique_existing_destination(self):
        table = self.tables[BIZ]
        expected = next(e for e in table if e["src"] == "履约保函")
        original = next(e for e in table if e["src"] == "投标保证金")
        for rows, term in (
            ([original], set()),
            ([original, expected, dict(expected, dst="another bond")], set()),
            ([original, expected], {"履约保函"}),
        ):
            with self.subTest(size=len(rows)):
                short = g.IndexedTerms(rows, scene=BIZ)
                self.assertEqual({short[i]["src"] for lang, i, _ in short.lookup.forms["bond"] if lang >= 2},
                                 {"投标保证金"})
                entitled = scope(short, recent=(("@履约保函", 4),))
                found = g.match_terms_for_text("The bond expires tomorrow.", entitled, "中文", correct=False)
                self.assertEqual(term, {r["src"] for r in found})
                self.assertFalse(g.match_terms_for_text("The bond expires tomorrow.", short, "中文", correct=False))
                if found:
                    self.assertEqual(found[0].get("matched"), "bond")

    def test_policy_discussion_does_not_hide_a_physical_asset(self):
        self.assertIn("轨道", self.names(
            RAIL, "This policy reduces the cost of maintaining track and rolling stock."))
        self.assertNotIn("轨道", self.names(
            RAIL, "Discuss the railway policy.", "We track policy changes online."))
        self.assertNotIn("单线", self.names(RAIL, "We follow a single track policy."))
