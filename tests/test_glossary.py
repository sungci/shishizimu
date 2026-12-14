"""内嵌交通工程术语表、术语目录扫描与双向按句匹配单元测试。"""
import sys
import tempfile
import unittest
from pathlib import Path

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))
import core.glossary as glossary  # noqa: E402


class TestGlossaryModule(unittest.TestCase):
    def test_embedded_traffic_glossary_exists_and_contains_core_terms(self):
        gdir = ROOT / "glossaries"
        items = glossary.list_glossaries(gdir)
        self.assertGreaterEqual(len(items), 2)
        self.assertEqual(items[0]["id"], "交通工程")
        self.assertEqual(items[0]["name"], "交通工程")
        self.assertGreaterEqual(items[0]["count"], 200)
        self.assertEqual(items[-1]["id"], "none")

        loaded = glossary.load_glossary_file(gdir / "交通工程.txt")
        src_map = {e["src"]: e["dst"] for e in loaded["entries"]}
        self.assertIn("隧道", src_map)
        self.assertIn("路基", src_map)
        self.assertIn("简支梁", src_map)
        self.assertIn("最小曲线半径", src_map)
        self.assertIn("Tunnel invert", src_map.get("隧道仰拱", ""))

    def test_parses_tsv_and_csv_and_skips_headers_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp)
            (gdir / "交通工程.txt").write_text("# @name: 交通工程\n隧道\tTunnel\n", encoding="utf-8")
            (gdir / "bridge.csv").write_text(
                "\ufeff# @name: 桥梁专项\n中文术语,英文译名,备注\n简支梁,\"Simply supported beam\",结构\n简支梁,Simply supported beam\n",
                encoding="utf-8",
            )
            items = glossary.list_glossaries(gdir)
            self.assertEqual([i["id"] for i in items], ["交通工程", "bridge", "none"])
            self.assertEqual(items[1]["name"], "桥梁专项")
            self.assertEqual(items[1]["count"], 1)

    def test_acronyms_require_case_and_context_in_both_directions(self):
        entries = glossary.load_glossary_file(ROOT / "glossaries" / "交通工程.txt")["entries"]
        for text in ("looked at uh J unit tests and reporting", "looking at issues.",
                     "At the office", "MEET AT NOON", "WE LOOKED AT TRACTION POWER",
                     "at", "AT", "A.T.", "at the substation", "Visit the station at 5 kV"):
            with self.subTest(text=text):
                for target in ("简体中文", "英语"):
                    hits = glossary.match_terms_for_text(text, entries, target)
                    self.assertNotIn("自耦变压器", [e["src"] for e in hits])
                self.assertNotEqual(glossary.standalone_term(text, entries), "自耦变压器")
        for text in ("autotransformer", "Autotransformers", "Autotransformer (AT)",
                     "AT feeder", "AT traction power supply", "AT供电系统", "Check the AT substation."):
            with self.subTest(text=text):
                hits = glossary.match_terms_for_text(text, entries, "中文")
                self.assertIn("自耦变压器", [e["src"] for e in hits])
                self.assertNotIn("at 翻译成 自耦变压器", glossary.format_terms_prompt(hits, "中文"))
        for text in ("H S R", "HSR", "H.S.R.", "OCS"):
            self.assertTrue(glossary.standalone_term(text, entries))
        self.assertFalse(glossary.standalone_term("hsr", entries))
        self.assertEqual(glossary.standalone_term("TURNOUTS", entries), "道岔")
        self.assertEqual(glossary.standalone_term("TUNNEL", entries), "隧道")
        self.assertFalse(glossary.missing_translation("接触网", "Inspect the OCS.", "英语", entries))
        self.assertTrue(glossary.missing_translation("自耦变压器", "Look at issues.", "英语", entries))

    def test_rail_variants_and_context(self):
        entries = glossary.load_glossary_file(ROOT / "glossaries" / "交通工程.txt")["entries"]
        for text, term in (("Turnouts", "道岔"), ("catenary", "接触网"),
                           ("overhead-contact systems", "接触网"), ("H S R", "高速铁路"),
                           ("ballastless-tracks", "无砟轨道"), ("railroad ties", "轨枕"),
                           ("track irregularities", "轨道不平顺")):
            with self.subTest(text=text):
                hits = glossary.match_terms_for_text(text, entries, "简体中文")
                self.assertEqual([e["src"] for e in hits], [term])
        for text in ("electoral turnout", "voter turnout", "turnoutscore", "HSR2"):
            self.assertFalse(glossary.match_terms_for_text(text, entries, "简体中文"), text)
        hits = glossary.match_terms_for_text("Tunnels and tunnel inverts", entries, "中文")
        self.assertEqual({e["src"] for e in hits}, {"隧道", "隧道仰拱"})
        hits = glossary.match_terms_for_text("Switches, turnouts and track crossings", entries, "中文")
        self.assertEqual({e["src"] for e in hits}, {"转辙器", "道岔", "轨道交叉"})
        self.assertFalse(glossary.match_terms_for_text("Network switches", entries, "中文"))
        self.assertFalse(glossary.standalone_term("HSR", ()))
        self.assertEqual(glossary.corrected_input("无渣轨道", ()), "无渣轨道")
        self.assertFalse(glossary.missing_translation("请检查轨枕", "Inspect the railroad ties.", "英语", entries))


    def test_bidirectional_sentence_matching_and_length_cap(self):
        loaded = glossary.load_glossary_file(ROOT / "glossaries" / "交通工程.txt")
        entries = loaded["entries"]

        zh_sent = "该标段位于清玉顶隧道出口，设计采用双块式无砟轨道与三孔简支梁，最小曲线半径五千米。"
        matched_en = glossary.match_terms_for_text(zh_sent, entries, "英语", max_terms=6)
        srcs = [m["src"] for m in matched_en]
        self.assertIn("双块式无砟轨道", srcs)
        self.assertIn("最小曲线半径", srcs)
        self.assertIn("简支梁", srcs)
        self.assertLessEqual(len(matched_en), 6)

        en_sent = "The high-speed railway project adopts ballastless track and simply supported beam inside the tunnel invert."
        matched_zh = glossary.match_terms_for_text(en_sent, entries, "简体中文", max_terms=8)
        zh_targets = [m["src"] for m in matched_zh]
        self.assertIn("高速铁路", zh_targets)
        self.assertIn("无砟轨道", zh_targets)
        self.assertIn("隧道仰拱", zh_targets)

    def test_refine_hint_contains_matched_and_asr_hints(self):
        loaded = glossary.load_glossary_file(ROOT / "glossaries" / "交通工程.txt")
        hint = glossary.format_refine_glossary_hint(
            "清玉顶随到采用简支梁",
            loaded["entries"],
            loaded["asr_hints"],
            loaded["name"],
            max_terms=12,
        )
        self.assertIn("交通工程", hint)
        self.assertIn("隧道", hint)
        self.assertIn("简支梁", hint)

    def test_append_and_remove_entries_csv_and_tsv_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # CSV without trailing newline, with BOM, metadata comments, header, and quoted comma
            csv_file = tdir / "custom.csv"
            csv_file.write_bytes(
                '\ufeff# @name: 定制工程词表\n中文术语,英文译名,备注\n高架桥,"Viaduct, elevated",桥梁'.encode("utf-8")
            )
            glossary.append_glossary_entry(
                csv_file, "连续梁, 钢箱", 'Continuous, "box" girder', "结构"
            )
            loaded = glossary.load_glossary_file(csv_file)
            self.assertEqual(loaded["name"], "定制工程词表")
            self.assertEqual(loaded["count"], 2)
            self.assertEqual(loaded["entries"][1]["src"], "连续梁, 钢箱")
            self.assertEqual(loaded["entries"][1]["dst"], 'Continuous, "box" girder')

            # Remove original quoted-comma row; keep header, metadata comment, BOM, and newly appended row
            removed = glossary.remove_glossary_entry(csv_file, "高架桥")
            self.assertEqual(removed, 1)
            raw_after = csv_file.read_bytes()
            self.assertTrue(raw_after.startswith(b"\xef\xbb\xbf"))
            text_after = raw_after.decode("utf-8-sig")
            self.assertIn("# @name: 定制工程词表", text_after)
            self.assertIn("中文术语,英文译名,备注", text_after)
            # Trying to delete header should match data only (0 removed)
            self.assertEqual(glossary.remove_glossary_entry(csv_file, "中文术语"), 0)
            loaded_after = glossary.load_glossary_file(csv_file)
            self.assertEqual(loaded_after["count"], 1)
            self.assertEqual(loaded_after["entries"][0]["src"], "连续梁, 钢箱")

            # TSV without trailing newline and commas inside translation
            tsv_file = tdir / "rail.txt"
            tsv_file.write_text("# 注释\n纵断面\tLongitudinal profile, alignment\t线路", encoding="utf-8")
            glossary.append_glossary_entry(tsv_file, "仰拱", "Tunnel invert", "隧道")
            self.assertEqual(glossary.load_glossary_file(tsv_file)["count"], 2)
            self.assertEqual(glossary.remove_glossary_entry(tsv_file, "纵断面"), 1)
            tsv_after = tsv_file.read_text(encoding="utf-8")
            self.assertIn("# 注释", tsv_after)
            self.assertEqual(glossary.load_glossary_file(tsv_file)["count"], 1)
