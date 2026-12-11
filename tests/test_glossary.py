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
