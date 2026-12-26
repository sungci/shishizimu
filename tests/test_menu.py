"""menu.py 的纯函数与启动前拦截逻辑测试（无子进程、无真实服务）。"""
import unittest
from core import APP_DISPLAY_NAME

import doctor
import menu
from tests._bootstrap import ROOT  # noqa: F401 - 确保项目根在 sys.path 中


class TestMenuPureFunctions(unittest.TestCase):
    def test_resolve_action_mapping(self):
        expected = {
            "1": "install", "2": "start", "3": "docs",
            "4": "info", "5": "doctor", "0": "quit",
        }
        for key, action in expected.items():
            with self.subTest(key=key):
                self.assertEqual(menu.resolve_action(key), action)

    def test_resolve_action_strips_whitespace(self):
        self.assertEqual(menu.resolve_action("  2  "), "start")

    def test_resolve_action_rejects_invalid_input(self):
        for choice in ("", "6", "-1", "abc", "2.0"):
            with self.subTest(choice=choice):
                self.assertIsNone(menu.resolve_action(choice))

    def test_format_menu_contains_all_options(self):
        text = menu.format_menu()
        for key, label in menu.MENU_OPTIONS:
            with self.subTest(key=key):
                self.assertIn(f"[{key}]", text)
                self.assertIn(label, text)
        self.assertIn(APP_DISPLAY_NAME, text)

    def test_docs_text_contains_subtitle_urls(self):
        self.assertIn("http://localhost:8000/subtitle", menu.DOCS_TEXT)
        self.assertIn("音频来源", menu.DOCS_TEXT)

    def test_menu_options_and_action_keys_match(self):
        self.assertEqual(
            {key for key, _ in menu.MENU_OPTIONS}, set(menu.ACTION_KEYS))


class TestEnvironmentReady(unittest.TestCase):
    def test_ready_when_no_blockers(self):
        checks = [
            doctor.make_check("python", "Python", doctor.OK, "3.14.2"),
            doctor.make_check("port.8000", "端口", doctor.WARN, "已占用"),
        ]
        self.assertEqual(menu.environment_ready(checks), (True, ""))

    def test_blocked_and_reports_quiet_detail(self):
        checks = [
            doctor.make_check("python", "Python", doctor.OK, "3.14.2"),
            doctor.make_check("dep.httpx", "httpx", doctor.MISSING, "未安装", "PIP_CMD"),
        ]
        ready, detail = menu.environment_ready(checks)
        self.assertFalse(ready)
        self.assertIn("[缺失] httpx", detail)
        self.assertIn("PIP_CMD", detail)
        self.assertNotIn("[OK] Python", detail)


if __name__ == "__main__":
    unittest.main()
