"""Rail terminology — only explicit local evidence can override a generic sense."""
import unittest
from pathlib import Path
from core import glossary as g
from core.term_context import cues, scope

ROOT = Path(__file__).resolve().parents[1]


class RailPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = g.load_glossary_file(ROOT / "glossaries/铁道工程.txt")["entries"]

    def prompt(self, src, target="中文", table=None):
        terms = g.match_terms_for_text(src, self.table if table is None else table, target)
        return g.format_terms_prompt(terms, target, max_chars=220).lower()

    def test_rail_senses_have_independent_local_clues(self):
        cases = [
            ("Please verify the gauge between the rails.", "轨距"),
            ("The gauge at the turnout is standard.", "轨距"),
            ("The points at the branch line are locked.", "道岔"),
            ("Set the points for the branch line.", "道岔"),
            ("The nose of the frog shows severe wear.", "辙叉"),
            ("The next block is occupied by a freight train.", "闭塞分区"),
            ("The driver reported a failed distant signal.", "预告信号机"),
            ("They put the neutral section outside the station.", "中性段"),
            ("A flat on the wheel of this wagon needs attention.", "车轮擦伤"),
            ("Replace the coupler between two wagons.", "车钩"),
            ("Check the headway in the new timetable.", "行车间隔"),
            ("Can the train wait on the pocket track?", "袋形线"),
            ("Does the interlocking prevent conflicting routes?", "敌对进路"),
            ("Can the interlocking set both routes simultaneously?", "进路"),
            ("Inspect that wheel flat before shunting.", "车轮擦伤"),
            ("Inspect the rail fasteners around that curve.", "扣件"),
            ("What is the effective length of the arrival and departure track?", "到发线有效长度"),
        ]
        for src, term in cases:
            with self.subTest(src=src):
                self.assertIn("翻译成 " + term, self.prompt(src))
        self.assertNotIn("耦合器", self.prompt("Test the coupler on both wagons."))
        self.assertIn("耦合器", self.prompt("Test the optical coupler on the train."))

    def test_relevant_words_outweigh_incidental_words(self):
        for text, term in [
            ("The train made a stop to reduce headway.", "行车间隔"),
            ("The drawing shows an overheated pantograph on the locomotive.", "受电弓"),
            ("The station track is occupied by a freight train.", "股道"),
            ("The switch point is not tight against the stock rail.", "尖轨"),
            ("Inspect the tip of this switch point on the turnout.", "岔尖"),
            ("The train interval was adjusted.", "列车间隔"),
        ]:
            with self.subTest(text=text):
                self.assertIn("翻译成 " + term, self.prompt(text))
        topics = cues("Please meet at the station platform.", self.table)
        self.assertIn("旅客运输", topics)
        t = scope(self.table, recent=tuple((k, 4) for k in topics))
        self.assertIn("站台", self.prompt("Passengers are boarding from the platform.", table=t))
        self.assertNotIn("站台", self.prompt("They use a new browser platform.", table=t))
        self.assertNotIn("行车间隔", self.prompt("We made good headway on the metro contract."))

    def test_preserve_non_rail_senses_and_boundaries(self):
        context = scope(self.table, recent=(("轨道", 6), ("信号", 4), ("机务车辆", 7)))
        cases = [
            ("A sign points to the main line.", "道岔"),
            ("The train blocks the signal.", "闭塞分区"),
            ("We need to gauge demand for railway tickets.", "轨距"),
            ("Take a pressure gauge on the train.", "轨距"),
            ("The train antenna needs a directional coupler.", "车钩"),
            ("Measure the optical coupler on the lab bench.", "边坡平台"),
            ("The artist used a pantograph to copy the drawing.", "受电弓"),
            ("The frog jumped over a turnout near the pond.", "辙叉"),
            ("The coach laid the wheel flat on the table.", "车轮擦伤"),
            ("There's a loose rail on the balcony.", "钢轨"),
            ("We made headway on the timetable software.", "行车间隔"),
            ("The timetable helps. We made headway.", "行车间隔"),
            ("The player scored three points. Inspect the branch line.", "道岔"),
            ("The network team checks the distance signal on a radio.", "预告信号机"),
        ]
        for src, wrong in cases:
            with self.subTest(src=src):
                self.assertNotIn(wrong, self.prompt(src, table=context))
        for word in ("points", "block", "flat", "coupler", "gauge", "headway", "frog"):
            with self.subTest(word=word):
                self.assertFalse(g.standalone_term(word, self.table))

    def test_common_homophones_need_operational_collocations(self):
        for text in ("车站旁边的古道已经修复。", "为了赶上列车，我们走了一条近路。",
                     "还有一条近路。车站发车时间快到了。", "茶马古道附近要建一个车站。"):
            with self.subTest(text=text):
                self.assertEqual(g.corrected_input(text, self.table), text)
        for text, term in [("值班员办理接车近路", "进路"), ("列车调整接车古道", "股道")]:
            with self.subTest(text=text):
                self.assertIn(term, g.corrected_input(text, self.table))

    def test_chinese_evidence_and_preferred_terms(self):
        for src, expected in [
            ("转辙机动作后尖轨仍不密贴。", "switch rail"),
            ("钢轨两边的扣件已经更换。", "rail fastening"),
            ("复核线路锁定轨温。", "rail locking temperature"),
            ("半自动闭塞区间。", "semi-automatic block"),
            ("车轮擦伤跟紧急制动有关。", "wheel flat"),
            ("车站的到发线有效长是多少？", "arrival and departure track"),
            ("检查轨面波磨。", "rail corrugation"),
            ("编组后停在袋形线。", "pocket track"),
            ("列车过分相前必须断电。", "neutral section"),
        ]:
            with self.subTest(src=src):
                self.assertIn(expected, self.prompt(src, "英语"))
        self.assertNotIn("blocking", self.prompt("半自动闭塞区间。", "英语"))
        self.assertNotIn("rail fastening", self.prompt("脚手架扣件", "英语"))
        self.assertNotIn("wheelset", self.prompt("这一轮对外采购", "英语"))
        self.assertNotIn("railway block", self.prompt("山村过去交通闭塞", "英语"))
        self.assertNotIn("neutral section", self.prompt("列车的断电方式过分相似", "英语"))

    def test_high_confidence_heard_variants_are_only_hints(self):
        pairs = [
            ("桥头补铺了一段互轨", "互轨", "guard rail"),
            ("上次发现了钢轨波膜", "钢轨波膜", "rail corrugation"),
            ("在车辆段完成受电工升降试验", "受电工", "pantograph"),
            ("他过分像时没有自动断电", "过分像", "neutral section"),
            ("换下来的轮队都要探伤", "轮队", "wheelset"),
            ("车站改造后到发现有效常增加了多少米", "到发现有效常", "arrival and departure track"),
            ("The driver reported a failed distance signal.", "distance signal", "预告信号机"),
            ("The onboard ADP applied the brakes.", "ADP", "列车超速防护"),
        ]
        for src, form, expected in pairs:
            with self.subTest(src=src):
                lang = "中文" if src.isascii() else "英语"
                self.assertEqual(src, g.corrected_input(src, self.table))
                prompt = self.prompt(src, lang)
                self.assertIn(form.lower() + " 翻译成 ", prompt)
                self.assertIn(expected, prompt)
                self.assertNotIn(expected, self.prompt(src, lang, g.IndexedTerms(self.table[:1])))
        self.assertNotIn("轨道", cues("有人提了互轨", self.table))
        self.assertNotIn("轨道", cues("桥头铺设互轨", self.table))
        self.assertIn("护轨", g.corrected_input("桥头补铺互轨后检查轨距", self.table))
        self.assertNotIn("arrival and departure track", self.prompt("复核到发现有效常", "英语"))

    def test_heard_variants_never_activate_by_topic_alone(self):
        terms = scope(self.table, recent=(("轨道", 7), ("机务车辆", 7), ("供电与接触网", 7)))
        for src, wrong in [
            ("这次轮队比赛要换下三个人", "wheelset"),
            ("升降机检修需要接受电工培训。", "pantograph"),
            ("车辆段升降机的检修受电工影响。", "pantograph"),
            ("列车自动断电的图标过分像警告标志。", "neutral section"),
            ("在车辆段做了升降试验。附近有一名受电工培训的工人。", "pantograph"),
            ("上周车辆段来了一位受电工培训的老师", "pantograph"),
            ("列车上这两幅画过分像了", "neutral section"),
            ("修改后我们才发现有效常数变了", "arrival and departure track"),
            ("桥头的'互轨'是个错别字", "guard rail"),
            ("检修“受电工”升降试验", "pantograph"),
            ("ADP updated the employee payment schedule.", "列车超速防护"),
            ("Brakes were tested. ADP will handle the payroll.", "列车超速防护"),
            ("The driver adjusted the radio distance signal.", "预告信号机"),
        ]:
            with self.subTest(src=src):
                self.assertNotIn(wrong, self.prompt(src, "中文" if src.isascii() else "英语", terms))

    def test_abstaining_on_one_phrase_does_not_prime_the_next_sentence(self):
        for text, topic in [
                ("The loose rail needs fixing.", "轨道"),
                ("The illustrator used a pantograph to copy a poster.", "供电与接触网"),
                ("过去这里交通闭塞。", "信号"),
                ("这一轮对外招标。", "机务车辆")]:
            with self.subTest(text=text):
                self.assertNotIn(topic, cues(text, self.table))
        self.assertNotIn("辙叉", self.prompt("Inspect the railway. The frog has a red nose."))
        last = scope(self.table, recent=(("轨道", 4),))
        self.assertNotIn("辙叉", self.prompt("The frog has a red nose.", table=last))
        self.assertIn("辙叉", self.prompt("Inspect the wear on this frog.", table=last))

    def test_hypothesis_cannot_override_a_registered_name(self):
        custom = g.IndexedTerms([
            dict(src="轮对", dst="wheelset", note="机务车辆"),
            dict(src="轮队", dst="wheel team", note="其他"),
        ], scene="铁道工程")
        self.assertNotIn("wheelset", self.prompt("换下来的轮队送去探伤", "英语", custom))

    def test_non_rail_compound_boundaries(self):
        last = scope(self.table, recent=(("轨道", 5), ("供电与接触网", 5), ("旅客运输", 6)))
        for src, wrong in [
            ("刚接触网络营销时很少买广告。", "接触网"),
            ("提高铁元素的摄入量。", "高铁"),
            ("本公司提供电子收据。", "供电"),
            ("总编组织大家写稿。", "编组"),
            ("明星来给品牌站台。", "站台"),
            ("相机车载模式用什么镜头？", "机车"),
            ("整理网站台账。", "站台"),
            ("清单上只列车费。", "列车"),
            ("这颗卫星已经进入轨道。", "轨道"),
            ("The dentist replaced a damaged bridge.", "bridge"),
        ]:
            with self.subTest(src=src):
                target = "中文" if src.isascii() else "英语"
                self.assertNotIn(wrong, self.prompt(src, target, last))
                self.assertFalse(cues(src, self.table))
                self.assertEqual(g.corrected_input(src, last), src)

    def test_partial_word_does_not_commit_to_a_railway_sense(self):
        for src, key in [("孩子刚接触网", "接触网"), ("报销单上只列车", "列车")]:
            self.assertNotIn(key, self.prompt(src, "英语"))
        self.assertNotIn("钢轨", self.prompt("The rail on the"))
        self.assertIn("钢轨", self.prompt("The rail on the turnout needs replacing."))
        self.assertIn("接触网", self.prompt("第一次接触网检修", "英语"))

    def test_valid_neighbors_still_match(self):
        for s, term in [
            ("提高铁路桥梁的承载力。", "铁路桥梁"),
            ("架空接触网设备要更新。", "架空接触网"),
            ("接触网球形补偿装置", "接触网"),
            ("车站站台和通道疏散。", "站台"),
            ("电力机车车载设备有故障。", "机车"),
            ("这列车费用很高。", "列车"),
            ("牵引供电电子设备", "供电"),
            ("网站台账更新了，旅客请到站台候车。", "站台"),
        ]:
            with self.subTest(s=s):
                self.assertIn(term, self.prompt(s, "英语"))
        self.assertIn("桥", self.prompt("Please inspect the railway bridge by the dentist's office."))
        self.assertIn("踏面", self.prompt("We should inspect the wheel treads."))
        self.assertIn("wheel tread", self.prompt("请测量车轮踏面。", "英语"))
        self.assertIn("wheel flat", self.prompt("检查车轮踏面擦伤。", "英语"))

    def test_longest_match_no_duplicates_and_budgets(self):
        src = "到发线有效长和到发线有效长度都要检查。"
        hits = g.match_terms_for_text(src, self.table)
        self.assertEqual([h["src"] for h in hits if "到发线" in h["src"]], ["到发线有效长度"])
        text = "Check the track gauge, the gauge of both rails, the train headway and the coupler between wagons."
        self.assertEqual(self.prompt(text).count("翻译成 轨距"), 1)
        self.assertEqual(len(g.match_terms_for_text(text, self.table, "中文", max_terms=1)), 1)
        self.assertEqual(g.match_terms_for_text(text, self.table, "中文", max_terms=0), [])
        self.assertNotIn("rail fastening", self.prompt("扣件", "英语"))
