"""3.1 domain glossary regression tests, no audio devices or model required."""
from dataclasses import replace
from unittest import TestCase

from core import glossary as g


def table(*lines):
    return g.IndexedTerms(g.parse_glossary_text("\n".join(lines))[1])


class TestIndexedTerms(TestCase):
    def test_columns_are_optional_and_empty_aliases_are_preserved(self):
        terms = table("甲\talpha", "高铁\tHigh-speed rail\t线路\t高速铁路\tHSR|fast railway",
                      "线路\tAlignment\t线路\t\t\tguard")
        self.assertEqual(terms[0], dict(src="甲", dst="alpha", note=""))
        self.assertEqual(terms[1]["zh_aliases"], "高速铁路")
        self.assertEqual(terms[2]["risk"], "guard")
        self.assertNotIn("en_aliases", terms[2])

    def test_chinese_alias_is_prompted_verbatim_and_both_translations_validate(self):
        terms = table("高速铁路\tHigh-speed railway (HSR)\t线路\t高铁\tHigh speed rail")
        match = g.match_terms_for_text("规划高铁", terms)
        self.assertEqual(match[0]["src"], "高速铁路")
        self.assertIn("高铁 翻译成", g.format_terms_prompt(match))
        self.assertFalse(g.missing_translation("高铁", "High-speed rail", "英语", terms))
        self.assertTrue(g.missing_translation("高铁", "A train", "英语", terms))
        self.assertFalse(g.missing_translation("HSR", "高铁", "中文", terms))
        self.assertEqual(g.standalone_term("High speed rail", terms), "高速铁路")

    def test_normalize_source_and_dictionary_in_the_same_way(self):
        terms = table("中-活载\tCS-live load", "CRTSⅢ型板式无砟轨道\tCRTS III slab track",
                      "无砟轨道\tBallastless track")
        for source in ("中-活载", "中－活载", "中—活载"):
            self.assertEqual(g.match_terms_for_text(source, terms)[0]["src"], "中-活载")
        for source in ("CRTSⅢ型板式无砟轨道", "CRTS III型板式无砟轨道"):
            self.assertEqual([e["src"] for e in g.match_terms_for_text(source, terms)],
                             ["CRTSⅢ型板式无砟轨道"])
        self.assertFalse(g.missing_translation("中-活载", "CS live load", "英语", terms))

    def test_ambiguous_or_unrelated_single_words_are_not_direct_answers(self):
        terms = table("避车洞\tRefuge", "避车台\tRefuge", "站台\tPlatform\t站场\t\t\tguard")
        for source in ("Refuge", "platform"):
            self.assertFalse(g.standalone_term(source, terms))
        for source in ("A place of refuge.", "This software platform is open source."):
            self.assertFalse(g.match_terms_for_text(source, terms, "中文"))
        for source, expected in (("Bridge refuge", "避车台"), ("Tunnel refuge", "避车洞"),
                                 ("The railway platform", "站台")):
            self.assertIn(expected, {e["src"] for e in g.match_terms_for_text(source, terms, "中文")})

    def test_canonical_name_beats_an_alias_and_does_not_leak_between_snapshots(self):
        terms = table("铁路\tRailway\t线路\t铁路线路", "铁路线路\tRailway line\t线路")
        snap = g.GlossarySnapshot("x", "x", "", 1., 1, "1", terms, (), "")
        self.assertEqual(g.match_terms_for_text("铁路线路", snap.entries)[0]["dst"], "Railway line")
        new = replace(snap, entries=tuple(table("铁路线路\tNew term")))
        self.assertEqual(g.match_terms_for_text("铁路线路", new.entries)[0]["dst"], "New term")
        self.assertEqual(g.match_terms_for_text("铁路线路", snap.entries)[0]["dst"], "Railway line")

    def test_multiple_occurrences_and_case_sensitive_acronyms(self):
        terms = table("无线闭塞中心\tRadio block center (RBC)\t信号\t\tRadio block centre",
                      "无线闭塞\tRadio block", "专网\tPrivate network\t通信\t\tVPN")
        self.assertEqual(g.standalone_term("R.B.C.", terms), "无线闭塞中心")
        self.assertFalse(g.match_terms_for_text("rbc VPNs xRBC", terms, "中文"))
        self.assertEqual([e["src"] for e in g.match_terms_for_text(
            "RBC and radio block centres", terms, "中文")], ["无线闭塞中心"])
        self.assertEqual(g.match_terms_for_text("无线闭塞中心", terms, max_terms=0), [])
        self.assertFalse(g.match_terms_for_text("TCP/IP", table("通信协议\tTCP/IP protocol"), "中文"))

    def test_numeric_and_mixed_terms_respect_outer_ascii_boundaries(self):
        terms = table("CTCS\tChinese train control system (CTCS)", "信号\tSignal")
        self.assertFalse(g.match_terms_for_text("nonCTCS2", terms))
        self.assertTrue(g.match_terms_for_text("CTCS信号", terms))

    def test_term_index_is_reused_and_sentence_lookup_never_iterates_entries(self):
        class NoScan(g.IndexedTerms):
            denied = False
            def __iter__(self):
                if self.denied:
                    raise AssertionError("linear scan on hot path")
                return super().__iter__()
        data = NoScan(table("线路\tAlignment", "无砟轨道\tBallastless track", "轨枕\tSleeper"))
        g.match_terms_for_text("轨枕", data)
        data.denied = True
        self.assertEqual(g.standalone_term("railroad ties", data), "轨枕")
        self.assertFalse(g.missing_translation("无渣轨道", "Slab track", "英语", data))
        self.assertEqual(g.corrected_input("无渣轨道", data), "无砟轨道")
        self.assertIn((0, 4), list(g.term_spans("无砟轨道", data)))

    def test_context_repairs_do_not_apply_to_ordinary_speech_or_custom_overrides(self):
        terms = table("轨枕\tSleeper", "无砟轨道\tBallastless track", "城际铁路\tIntercity railway")
        for src, dst in (("道岔附近的鬼枕", "道岔附近的轨枕"), ("钢轨和轨诊", "钢轨和轨枕"),
                         ("铺设无闸轨道", "铺设无砟轨道"), ("成绩铁路的设计速度", "城际铁路的设计速度")):
            self.assertEqual(g.corrected_input(src, terms), dst)
        self.assertEqual(g.corrected_input("鬼枕", terms), "鬼枕")
        self.assertEqual(g.corrected_input("道岔附近的鬼枕", table("轨枕\tSleeper", "鬼枕\tName")), "道岔附近的鬼枕")

    def test_categories_remain_metadata_and_legacy_ids_load_whole_scene(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            p = Path(d) / "交通工程.txt"
            p.write_text("# @categories: enabled\n道岔\tTurnout\t轨道\n站台\tPlatform\t客运\n", encoding="utf-8")
            all_views = g.list_glossaries(d)
            self.assertEqual([i["count"] for i in all_views], [2, 0])
            self.assertEqual(g.resolve_glossary_path("交通工程::轨道", d), p)
            table = g.load_glossary_file(p)
            self.assertEqual(table["categories"], {"轨道": 1, "客运": 1})
            self.assertEqual([r["src"] for r in table["entries"]], ["道岔", "站台"])
            self.assertFalse(g.remove_glossary_entry(p, "站台", category="轨道"))
            self.assertEqual(g.load_glossary_file(p)["count"], 2)

    def test_ordinary_homonyms_and_unrelated_fragments(self):
        terms = table("道岔\tTurnout", "轨枕\tSleeper", "天窗\tMaintenance window",
                      "呼叫\tcall\t通信\t\t\tguard", "隧道\tTunnel")
        for s in ("Low turnout", "The election turnout was a record", "a heavy sleeper",
                  "sleeper agents", "开车时别开天窗", "关掉汽车天窗"):
            self.assertFalse(g.match_terms_for_text(s, terms, "中文"))
        hits = g.match_terms_for_text("The design calls for a tunnel.", terms, "中文")
        self.assertEqual([e["src"] for e in hits], ["隧道"])
        self.assertTrue(g.match_terms_for_text("铁路天窗", terms))

    def test_prompt_budget_preserves_complete_translations(self):
        terms = table("长\t" + "oversize" * 30, "车站\tStation", "道岔\tTurnout")
        self.assertIn("oversize", g.format_terms_prompt(terms))
        prompt = g.format_terms_prompt(terms, max_chars=30)
        self.assertLessEqual(len(prompt), 30)
        self.assertIn("车站 翻译成 Station\n", prompt)
        self.assertNotIn("oversize", prompt)

    def test_shared_it_and_rail_maintenance_windows(self):
        terms = table("天窗\tMaintenance window\t运维\t维修天窗", "道岔\tTurnout")
        self.assertFalse(g.match_terms_for_text("Database maintenance window", terms, "中文"))
        self.assertFalse(g.standalone_term("maintenance window", terms))
        self.assertTrue(g.match_terms_for_text("维修天窗", terms))
        hits = g.match_terms_for_text("a maintenance window for the railway", terms, "中文")
        self.assertEqual([x["src"] for x in hits], ["天窗"])

    def test_clause_protection_uses_original_offsets(self):
        terms = table("高速铁路\tHigh-speed railway", "接触网\tOverhead contact system (OCS)",
                      "CRTSⅢ型板式无砟轨道\tCRTS III slab track")
        for raw in ("high-speed railway", "high  speed railway", "O C S", "O.C.S",
                    "CRTS III型板式无砟轨道", "CRTSⅢ型板式无砟轨道"):
            text = "  " + raw + "。"
            self.assertIn((2, len(text) - 1), g.term_spans(text, terms), raw)

    def test_non_engineering_language_is_not_rail_context(self):
        terms = table("桥梁\tbridge", "混凝土\tConcrete", "牵引\ttraction",
                      "轨枕\tSleeper", "道岔\tTurnout", "平台\tterrace",
                      "信道\tchannel\t通信\t\t\tguard", "信息\tinformation\t通信\t\t\tguard")
        for s in ("Bridge the gap", "We have gained traction on this channel.",
                  "Give concrete information", "sleeper trains", "excellent turnout", "铁路网络平台"):
            self.assertFalse(g.match_terms_for_text(s, terms, "中文"), s)
        self.assertEqual(len(g.match_terms_for_text("Concrete bridge", terms, "中文")), 2)

    def test_office_words_keep_their_meaning_inside_an_engineering_sentence(self):
        terms = table("系(地层单位)\tSystem\t工程地质\t\t\tguard", "平面图\tplan\t建筑\t\t\tguard",
                      "相位\tphase\t信号\t\t\tguard", "轨道电路\tTrack circuit\t信号\t铁路轨道电路\trailway track circuit",
                      "铁路轨道\tRailway track", "站台\tPlatform", "地台\tPlatform")
        for s in ("The railway system is safe.", "We plan to upgrade this railway.",
                  "The first phase of the railway project."):
            self.assertFalse(g.match_terms_for_text(s, terms, "中文"), s)
        for s, target in (("铁路轨道电路检测", "英语"), ("Railway track circuits", "中文")):
            self.assertEqual([x["src"] for x in g.match_terms_for_text(s, terms, target)], ["轨道电路"])
        self.assertEqual(g.match_terms_for_text("railway platform", terms, "中文")[0]["src"], "站台")

    def test_two_letter_initials_and_internal_parentheses(self):
        terms = table("受电弓接口\tPantograph interface (PI)", "动车组设备\tMultiple unit (MU) facilities")
        for text in ("PI", "P I's for the community", "Railway MU", "The PI presented results."):
            self.assertFalse(g.match_terms_for_text(text, terms, "中文"), text)
        self.assertEqual(g.match_terms_for_text("Railway PI", terms, "中文")[0]["src"], "受电弓接口")
        self.assertEqual(g.standalone_term("Pantograph interface", terms), "受电弓接口")

    def test_short_cross_domain_cn_and_specialty_context(self):
        terms = table("下降\tDrawdown\t地质\t\t\tambiguous", "伸缩缝\tExpansion joint\t结构\t\t\tambiguous",
                      "伸缩调节器\tExpansion joint\t轨道\t\t\tambiguous", "土工格栅\tGeogrid\t路基\t\t\tguard")
        self.assertFalse(g.match_terms_for_text("销售额下降", terms))
        self.assertEqual(g.match_terms_for_text("The bridge expansion joints", terms, "中文")[0]["src"], "伸缩缝")
        self.assertEqual(g.match_terms_for_text("Inspect the geogrid.", terms, "中文")[0]["src"], "土工格栅")

    def test_hyphenated_initials_do_not_match_spoken_words(self):
        terms = table("中间系统到中间系统协议\tIntermediate system-to-intermediate system (IS-IS)",
                      "铁路数字移动通信\tRailway communication (GSM-R)")
        for text in ("the expectation is is that", "is-is", "is is", "Is Is", "gsm r"):
            self.assertFalse(g.match_terms_for_text(text, terms, "中文"), text)
            self.assertFalse(g.standalone_term(text, terms), text)
        for text in ("IS-IS", "IS–IS", "IS IS"):
            self.assertEqual(g.standalone_term(text, terms), "中间系统到中间系统协议")
        self.assertEqual(g.standalone_term("GSM-R", terms), "铁路数字移动通信")
