"""03_server.py 纯函数测试。

03_server.py 顶层会 import fastapi / httpx / whisperlivekit，本机零第三方依赖，
因此用 ast 从源码中抽取纯函数和所需正则到隔离命名空间执行。这样测试的是真实源码，
既不修改源文件，也不需要安装任何第三方包。
"""
import ast
import hashlib
import logging
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from core.glossary import (
    DEFAULT_GLOSSARY_ID,
    NONE_GLOSSARY_ID,
    NONE_GLOSSARY_LABEL,
    GlossarySnapshot,
    format_terms_prompt,
    list_glossaries,
    load_glossary_file,
    match_terms_for_text,
    resolve_glossary_path,
)
from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))

WANTED = (
    "_make_empty_snapshot",
    "_get_glossary_snapshot",
    "_current_glossary_path",
    "_available_glossaries",
    "_refresh_glossaries_cache_unlocked",
    "_compute_file_cache_version",
    "_reload_glossary_if_needed",
    "get_terms_prompt",
    "_day_period_hint",
    "build_prompt",
    "_stable_line_id",
    "_text_cache_key",
)


def load_pure_functions() -> dict:
    """从 03_server.py 源码抽取纯函数并在受控命名空间中执行。"""
    source = (ROOT / "03_server.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="03_server.py")
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in WANTED]
    found = {node.name for node in nodes}
    if found != set(WANTED):
        raise AssertionError(f"03_server.py 缺少待测试纯函数：{set(WANTED) - found}")
    nodes.extend(node for node in tree.body if isinstance(node, ast.Assign)
                 and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in {"_DAY_PERIOD", "_RELATIVE_DAY"})
    default_file = str(ROOT / "glossaries" / "交通工程.txt")
    namespace = {
        "os": os,
        "re": re,
        "time": time,
        "hashlib": hashlib,
        "threading": threading,
        "Path": Path,
        "Any": object,
        "GlossarySnapshot": GlossarySnapshot,
        "log": logging.getLogger("test-server-logic"),
        "TARGET_LANG_FULL": "英语",
        "DEFAULT_GLOSSARY_ID": DEFAULT_GLOSSARY_ID,
        "NONE_GLOSSARY_ID": NONE_GLOSSARY_ID,
        "NONE_GLOSSARY_LABEL": NONE_GLOSSARY_LABEL,
        "_DEFAULT_TERMS_FILE": default_file,
        "GLOSSARIES_DIR": str(ROOT / "glossaries"),
        "TERMS_FILE": default_file,
        "ACTIVE_GLOSSARY": DEFAULT_GLOSSARY_ID,
        "_glossary_override": False,
        "_glossary_rev_seq": 0,
        "_terms_lock": threading.Lock(),
        "_terms_mtime": 0.0,
        "_terms_prompt": "",
        "_terms_entries": [],
        "_terms_asr_hints": [],
        "_terms_name": DEFAULT_GLOSSARY_ID,
        "_terms_source_key": None,
        "_cached_glossaries_list": [],
        "list_glossaries": list_glossaries,
        "load_glossary_file": load_glossary_file,
        "resolve_glossary_path": resolve_glossary_path,
        "match_terms_for_text": match_terms_for_text,
        "format_terms_prompt": format_terms_prompt,
    }
    code = compile(ast.Module(body=nodes, type_ignores=[]), "03_server.py", "exec")
    exec(code, namespace)  # noqa: S102 - 只执行从本地源码抽取的纯函数
    namespace["_glossary_snapshot"] = namespace["_make_empty_snapshot"](
        DEFAULT_GLOSSARY_ID, DEFAULT_GLOSSARY_ID
    )
    namespace["_reload_glossary_if_needed"](force=True)
    return namespace


PURE = load_pure_functions()


class TestLineKey(unittest.TestCase):
    def test_translation_key_includes_exact_source_language_and_glossary(self):
        key = PURE["_text_cache_key"]
        base = key("你好", target_lang="英语", version="交通")
        self.assertNotEqual(base, key("你好！", target_lang="英语", version="交通"))
        self.assertNotEqual(base, key("你好", target_lang="日语", version="交通"))
        self.assertNotEqual(base, key("你好", target_lang="英语", version="建筑"))
        self.assertNotEqual(key("b|c", target_lang="英语", version="a"),
                            key("c", target_lang="英语", version="a|b"))

    def test_line_id_with_missing_start(self):
        identity = PURE["_stable_line_id"]
        self.assertNotEqual(identity({"text": "hello"}, 1), identity({"text": "hello"}, 2))
        self.assertNotEqual(identity({"start": 0}, 1), identity({}, 0))

    def test_line_id_distinguishes_same_text_different_start(self):
        identity = PURE["_stable_line_id"]
        self.assertNotEqual(identity({"start": 1, "text": "相同"}, 0),
                            identity({"start": 2, "text": "相同"}, 0))


class TestGetTermsPrompt(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.terms = Path(self._tmp.name) / "terms.txt"
        self._old_file = PURE["TERMS_FILE"]
        self._old_mtime = PURE["_terms_mtime"]
        self._old_prompt = PURE["_terms_prompt"]
        PURE["TERMS_FILE"] = str(self.terms)
        PURE["_terms_mtime"] = 0.0
        PURE["_terms_prompt"] = ""
        self.addCleanup(self._restore)

    def _restore(self):
        PURE["TERMS_FILE"] = self._old_file
        PURE["_terms_mtime"] = self._old_mtime
        PURE["_terms_prompt"] = self._old_prompt

    def test_parses_tab_separated_pairs_and_skips_comments(self):
        self.terms.write_text(
            "# 这是注释\n\n法力涌动\tMana Surge\t游戏术语\n"
            "  冷却缩减 \t Cooldown Reduction \n只有一列\n",
            encoding="utf-8",
        )
        result = PURE["get_terms_prompt"]()
        self.assertEqual(
            result,
            "参考下面的翻译：\n法力涌动 翻译成 Mana Surge\n"
            "冷却缩减 翻译成 Cooldown Reduction\n")

    def test_returns_empty_string_for_missing_or_empty_terms(self):
        self.assertEqual(PURE["get_terms_prompt"](), "")
        self.terms.write_text("# only comments\n\n", encoding="utf-8")
        PURE["_terms_mtime"] = 0.0
        self.assertEqual(PURE["get_terms_prompt"](), "")

    def test_caches_until_mtime_changes(self):
        self.terms.write_text("甲\tAlpha\n", encoding="utf-8")
        first = PURE["get_terms_prompt"]()
        self.assertIn("Alpha", first)

        original_mtime = os.path.getmtime(self.terms)
        self.terms.write_text("乙\tBeta\n", encoding="utf-8")
        os.utime(self.terms, (original_mtime, original_mtime))
        self.assertEqual(PURE["get_terms_prompt"](), first)

        os.utime(self.terms, (original_mtime + 10, original_mtime + 10))
        second = PURE["get_terms_prompt"]()
        self.assertIn("Beta", second)
        self.assertNotIn("Alpha", second)


class TestBuildPrompt(unittest.TestCase):
    def setUp(self):
        self._old = PURE["get_terms_prompt"]
        PURE["get_terms_prompt"] = lambda: "参考下面的翻译：\n法力涌动 翻译成 Mana Surge\n"
        self.addCleanup(self._restore)

    def _restore(self):
        PURE["get_terms_prompt"] = self._old

    def test_prompt_contains_terms_target_and_source(self):
        prompt = PURE["build_prompt"]("法力涌动准备好")
        self.assertTrue(prompt.startswith("参考下面的翻译："))
        self.assertIn("将以下文本翻译为英语", prompt)
        self.assertIn("不要额外解释", prompt)
        self.assertTrue(prompt.endswith("法力涌动准备好"))

    def test_prompt_without_glossary(self):
        PURE["get_terms_prompt"] = lambda: ""
        self.assertEqual(
            PURE["build_prompt"]("你好"),
            "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n你好")

    def test_prompt_dynamic_sentence_matching(self):
        PURE["get_terms_prompt"] = self._old
        prompt = PURE["build_prompt"]("该标段采用双块式无砟轨道与简支梁")
        self.assertIn("双块式无砟轨道 翻译成 Bi-block ballastless track", prompt)
        self.assertIn("简支梁 翻译成 Simply supported beam", prompt)
        # Unrelated terms must NOT bloat MT context
        self.assertNotIn("Marshalling station", prompt)


if __name__ == "__main__":
    unittest.main()
