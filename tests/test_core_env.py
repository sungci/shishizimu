"""core.env.load_env 纯逻辑测试：临时文件、真实环境优先、空值与注释跳过。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

from tests._bootstrap import ROOT  # noqa: F401 - 触发 sys.path 引导

sys.path.insert(0, str(ROOT))
from core.env import ENV_FILE, load_env  # noqa: E402


class TestLoadEnv(unittest.TestCase):
    """只操作唯一前缀的测试键，避免污染真实环境变量。"""

    PREFIX = "SHIZHIMU_TEST_ENV_"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / ".env"
        self.used_keys = []

    def tearDown(self):
        for key in self.used_keys:
            os.environ.pop(key, None)

    def _key(self, suffix: str) -> str:
        key = f"{self.PREFIX}{suffix}"
        self.used_keys.append(key)
        os.environ.pop(key, None)
        return key

    def test_missing_file_returns_zero(self):
        self.assertEqual(load_env(Path(self._tmp.name) / "not_exists.env"), 0)

    def test_comments_blanks_and_lines_without_equals_are_skipped(self):
        key = self._key("COMMENTS")
        self.path.write_text(
            "# comment=ignored\n\n   \nNO_EQUALS_LINE\n  # indented=comment\n"
            f"{key}=accepted\n",
            encoding="utf-8",
        )
        self.assertEqual(load_env(self.path), 1)
        self.assertEqual(os.environ[key], "accepted")

    def test_real_environment_variable_wins(self):
        real_key = self._key("REAL")
        new_key = self._key("NEW")
        os.environ[real_key] = "from-process"
        self.path.write_text(
            f"{real_key}=from-file\n{new_key}=from-file\n", encoding="utf-8")
        self.assertEqual(load_env(self.path), 1)
        self.assertEqual(os.environ[real_key], "from-process")
        self.assertEqual(os.environ[new_key], "from-file")

    def test_empty_values_are_skipped(self):
        empty_key = self._key("EMPTY")
        space_key = self._key("SPACE")
        self.path.write_text(f"{empty_key}=\n{space_key}=   \n", encoding="utf-8")
        self.assertEqual(load_env(self.path), 0)
        self.assertNotIn(empty_key, os.environ)
        self.assertNotIn(space_key, os.environ)

    def test_quotes_are_stripped(self):
        double_key = self._key("DOUBLE")
        single_key = self._key("SINGLE")
        self.path.write_text(
            f'{double_key}="hello"\n{single_key}=\'world\'\n', encoding="utf-8")
        self.assertEqual(load_env(self.path), 2)
        self.assertEqual(os.environ[double_key], "hello")
        self.assertEqual(os.environ[single_key], "world")

    def test_default_env_file_points_to_app_dir(self):
        self.assertEqual(ENV_FILE.name, ".env")
        self.assertEqual(ENV_FILE.parent, ROOT)


if __name__ == "__main__":
    unittest.main()
