"""core/exporter.py 会议记录导出模块单元测试。"""
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path
from unittest import mock

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))

from core.exporter import (  # noqa: E402
    build_docx_bytes,
    default_filename,
    export_records,
    normalize_format,
    open_directory,
    render_md,
    render_txt,
    resolve_export_path,
    sanitize_filename,
)


SAMPLE_RECORDS = [
    {
        "speaker": "发言人 1",
        "time": "0:00:01 – 0:00:05",
        "src": "Welcome everyone to today's meeting.",
        "dst": "欢迎大家参加今天的会议。",
    },
    {
        "speaker": "发言人 2",
        "time": "0:00:06 – 0:00:09",
        "src": "我们开始讨论发布计划。",
        "dst": "Let's start discussing the release plan.",
    },
]


class TestExporter(unittest.TestCase):
    def test_default_filename_uses_date_and_hour(self):
        dt = datetime(2026, 11, 29, 9, 45, 12)
        self.assertEqual(default_filename(dt), "会议记录_2026-11-29_09时")
        dt2 = datetime(2026, 11, 29, 20, 5, 0)
        self.assertEqual(default_filename(dt2), "会议记录_2026-11-29_20时")

    def test_sanitize_filename_strips_paths_and_illegal_chars(self):
        dt = datetime(2026, 11, 29, 14, 0, 0)
        self.assertEqual(sanitize_filename("../../evil:name*?.docx", dt), "evil_name_")
        self.assertEqual(sanitize_filename("   ", dt), "会议记录_2026-11-29_14时")
        self.assertEqual(sanitize_filename("会议纪要.txt", dt), "会议纪要")

    def test_normalize_format_valid_and_invalid(self):
        self.assertEqual(normalize_format(".DOCX "), "docx")
        self.assertEqual(normalize_format("txt"), "txt")
        self.assertEqual(normalize_format("MD"), "md")
        with self.assertRaises(ValueError):
            normalize_format("pdf")

    def test_resolve_export_path_handles_collisions(self):
        dt = datetime(2026, 11, 29, 15, 0, 0)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = resolve_export_path(tmp, None, "txt", now=dt)
            self.assertEqual(p1.name, "会议记录_2026-11-29_15时.txt")
            p1.write_text("first", encoding="utf-8")

            p2 = resolve_export_path(tmp, None, "txt", now=dt)
            self.assertEqual(p2.name, "会议记录_2026-11-29_15时_2.txt")
            p2.write_text("second", encoding="utf-8")

            p3 = resolve_export_path(tmp, None, "txt", now=dt)
            self.assertEqual(p3.name, "会议记录_2026-11-29_15时_3.txt")

    def test_render_txt_and_md_contain_records(self):
        dt = datetime(2026, 11, 29, 16, 30, 0)
        txt = render_txt(SAMPLE_RECORDS, now=dt)
        self.assertIn("会议记录", txt)
        self.assertIn("2026-11-29 16:30", txt)
        self.assertIn("[1] 发言人 1  (0:00:01 – 0:00:05)", txt)
        self.assertIn("原文：Welcome everyone to today's meeting.", txt)
        self.assertIn("译文：欢迎大家参加今天的会议。", txt)

        md = render_md(SAMPLE_RECORDS, now=dt)
        self.assertIn("# 会议记录", md)
        self.assertIn("**1. 发言人 1**", md)
        self.assertIn("**原文**：我们开始讨论发布计划。", md)
        self.assertIn("**译文**：Let's start discussing the release plan.", md)

    def test_build_docx_bytes_produces_valid_ooxml(self):
        dt = datetime(2026, 11, 29, 20, 0, 0)
        raw = build_docx_bytes(SAMPLE_RECORDS, title="测试会议", now=dt)
        with zipfile.ZipFile(BytesIO(raw), "r") as zf:
            names = set(zf.namelist())
            self.assertTrue({"[Content_Types].xml", "_rels/.rels", "word/document.xml"}.issubset(names))
            doc_xml = zf.read("word/document.xml").decode("utf-8")
            root = ET.fromstring(doc_xml)
            all_text = "".join(root.itertext())
            self.assertIn("测试会议", all_text)
            self.assertIn("Welcome everyone to today's meeting.", all_text)
            self.assertIn("欢迎大家参加今天的会议。", all_text)
            self.assertIn("发言人 2", all_text)

    def test_export_records_writes_files_and_rejects_empty(self):
        dt = datetime(2026, 11, 29, 20, 10, 0)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                export_records([], fmt="txt", directory=tmp, now=dt)

            out_txt = export_records(SAMPLE_RECORDS, fmt="txt", directory=tmp, now=dt)
            self.assertTrue(out_txt.exists())
            self.assertIn("会议记录_2026-11-29_20时.txt", out_txt.name)

            out_docx = export_records(SAMPLE_RECORDS, fmt="docx", directory=tmp, now=dt)
            self.assertTrue(out_docx.exists())
            self.assertTrue(zipfile.is_zipfile(out_docx))

    def test_open_directory_creates_dir_and_launches_explorer_on_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sub_dir"
            with mock.patch("core.exporter.is_windows", return_value=True), \
                 mock.patch("core.exporter.os.startfile", create=True) as m_start:
                opened = open_directory(target)
                self.assertEqual(opened, target.resolve())
                self.assertTrue(target.is_dir())
                m_start.assert_called_once_with(str(target.resolve()))


if __name__ == "__main__":
    unittest.main()
