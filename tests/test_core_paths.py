"""core.paths 纯逻辑测试：平台判定、默认术语路径与 GGUF 查找优先级。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))
import core.paths as core_paths  # noqa: E402
from core.paths import (APP_DIR, default_glossaries_dir, default_terms_path, find_gguf, find_llama_server,  # noqa: E402
                        find_refine_gguf, install_hint, is_windows, model_dir)


class TestPaths(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self._old = os.environ.get("MODELS_DIR")
        os.environ["MODELS_DIR"] = str(self.dir)

    def tearDown(self):
        if self._old is None:
            os.environ.pop("MODELS_DIR", None)
        else:
            os.environ["MODELS_DIR"] = self._old

    def test_is_windows_matches_platform(self):
        self.assertEqual(is_windows(), sys.platform.startswith("win"))

    def test_default_terms_path(self):
        self.assertEqual(default_glossaries_dir(), str(APP_DIR / "glossaries"))
        self.assertEqual(default_terms_path(), str(APP_DIR / "glossaries" / "交通工程.txt"))

    def test_model_dir_honours_env_override(self):
        self.assertEqual(model_dir(), self.dir.resolve())

    def test_find_gguf_prefers_streamrevise_with_old_and_new_models(self):
        sr = self.dir / "Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf"
        sr.write_bytes(b"fake")
        (self.dir / "Hy-MT3-7B-Q4_K_M.gguf").write_bytes(b"fake")
        (self.dir / "Hy-MT3-1.8B-Q4_K_M.gguf").write_bytes(b"fake")
        (self.dir / "Hy-MT3-1.8B-F16.gguf").write_bytes(b"fake")
        chosen = find_gguf()
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen, sr)
        self.assertEqual(find_gguf("1.8b"), sr)
        legacy = "Hy-MT3-1.8B-Q4_K_M.gguf"
        self.assertEqual(find_gguf(legacy), self.dir / legacy)

    def test_find_gguf_explicit_name_has_highest_priority(self):
        (self.dir / "Hy-MT3-1.8B-Q4_K_M.gguf").write_bytes(b"fake")
        (self.dir / "Hy-MT3-7B-Q4_K_M.gguf").write_bytes(b"fake")
        chosen = find_gguf("7b")
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.name, "Hy-MT3-7B-Q4_K_M.gguf")

    def test_find_gguf_missing_tier_never_falls_back_to_another_model(self):
        (self.dir / "Hy-MT3-1.8B-Q4_K_M.gguf").write_bytes(b"legacy")
        self.assertIsNone(find_gguf("7b"))
        (self.dir / "Hy-MT3-7B-Q4_K_M.gguf").write_bytes(b"fake")
        self.assertIsNone(find_gguf("1.8b"))
        self.assertIsNone(find_gguf())
        self.assertIsNone(find_gguf("nonexistent-model"))

    def test_find_gguf_accepts_explicit_custom_model(self):
        custom = self.dir / "custom-model-F16.gguf"
        custom.write_bytes(b"fake")
        self.assertIsNone(find_gguf())
        self.assertEqual(find_gguf(custom.name), custom)

    def test_find_gguf_returns_none_for_empty_or_missing_dir(self):
        self.assertIsNone(find_gguf())
        (self.dir / "notes.txt").write_text("not a model", encoding="utf-8")
        self.assertIsNone(find_gguf())

    def test_find_gguf_excludes_refine_models_and_find_refine_gguf_selects_tier(self):
        # 即使目录里先放入了 qwen2.5 润色模型，find_gguf 也不应误选它作为翻译主模型
        (self.dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf").write_bytes(b"refine1.5")
        self.assertIsNone(find_gguf())

        (self.dir / "Hy-MT3-1.8B-Q4_K_M.gguf").write_bytes(b"mt1.8")
        (self.dir / "qwen2.5-3b-instruct-q4_k_m.gguf").write_bytes(b"refine3")
        self.assertIsNone(find_gguf("1.8b"))
        self.assertEqual(find_gguf("Hy-MT3-1.8B-Q4_K_M.gguf").read_bytes(), b"mt1.8")
        self.assertEqual(find_refine_gguf("1.5b").name, "qwen2.5-1.5b-instruct-q4_k_m.gguf")
        self.assertEqual(find_refine_gguf("3b").name, "qwen2.5-3b-instruct-q4_k_m.gguf")
        self.assertIsNone(find_refine_gguf("none"))


class TestFindLlamaServer(unittest.TestCase):
    """用临时目录模拟文件系统，验证发现优先级与 Docker Desktop 候选路径。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.fake_home = self.root / "home"
        self.bin_dir = self.root / "bin"
        self.fake_home.mkdir()
        self.bin_dir.mkdir()

        # 先注册清理再启动补丁：cleanup 为后进先出，补丁会先于临时目录删除而恢复。
        for patcher in (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(core_paths, "is_windows", return_value=True),
            mock.patch.object(core_paths, "APP_DIR", self.root),
            mock.patch.object(core_paths, "BIN_DIR", self.bin_dir),
            mock.patch.object(Path, "home", return_value=self.fake_home),
            mock.patch.object(core_paths.shutil, "which", return_value=None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop("LLAMA_SERVER", None)

        # 屏蔽临时目录之外的真实文件（如 C:/llama-cpp），让断言完全确定。
        real_exists = Path.exists

        def fake_exists(path_obj: Path) -> bool:
            return real_exists(path_obj) and path_obj.is_relative_to(self.root)

        exists_patcher = mock.patch.object(Path, "exists", fake_exists)
        exists_patcher.start()
        self.addCleanup(exists_patcher.stop)

        self.docker_exe = self.fake_home / ".docker" / "bin" / "inference" / "llama-server.exe"
        self.path_exe = self.root / "on-path" / "llama-server.exe"
        self.env_exe = self.root / "custom" / "llama-server.exe"
        self.home_exe = self.fake_home / "llama-cpp" / "llama-server.exe"

    @staticmethod
    def _touch(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake")
        return path

    def test_docker_desktop_engine_is_discovered(self):
        self._touch(self.docker_exe)
        self.assertEqual(find_llama_server(), str(self.docker_exe))

    def test_docker_candidate_precedes_other_common_dirs(self):
        self._touch(self.docker_exe)
        self._touch(self.home_exe)
        self.assertEqual(find_llama_server(), str(self.docker_exe))

    def test_legacy_home_candidate_still_works(self):
        self._touch(self.home_exe)
        self.assertEqual(find_llama_server(), str(self.home_exe))

    def test_env_var_overrides_all_other_candidates(self):
        self._touch(self.env_exe)
        self._touch(self.path_exe)
        self._touch(self.bin_dir / "llama-server.exe")
        self._touch(self.docker_exe)
        with mock.patch.object(core_paths.shutil, "which", return_value=str(self.path_exe)):
            os.environ["LLAMA_SERVER"] = str(self.env_exe)
            self.assertEqual(find_llama_server(), str(self.env_exe))

    def test_path_overrides_bin_and_docker(self):
        self._touch(self.path_exe)
        self._touch(self.bin_dir / "llama-server.exe")
        self._touch(self.docker_exe)
        with mock.patch.object(core_paths.shutil, "which", return_value=str(self.path_exe)):
            self.assertEqual(find_llama_server(), str(self.path_exe))

    def test_bin_dir_overrides_docker(self):
        local_exe = self._touch(self.bin_dir / "llama-server.exe")
        self._touch(self.docker_exe)
        self.assertEqual(find_llama_server(), str(local_exe))

    def test_docker_candidate_is_windows_only(self):
        self._touch(self.docker_exe)
        for is_macos in (True, False):
            with self.subTest(is_macos=is_macos):
                with mock.patch.object(core_paths, "is_windows", return_value=False), \
                     mock.patch.object(core_paths, "is_macos", return_value=is_macos):
                    self.assertIsNone(find_llama_server())

    def test_install_hint_mentions_docker_path_on_windows(self):
        hint = install_hint()
        self.assertIn("LLAMA_SERVER", hint)
        self.assertIn(r"%USERPROFILE%\.docker\bin\inference\llama-server.exe", hint)
        self.assertIn("Docker Desktop", hint)
        self.assertIn("自动探测", hint)

    def test_install_hint_unchanged_on_other_platforms(self):
        with mock.patch.object(core_paths, "is_windows", return_value=False), \
             mock.patch.object(core_paths, "is_macos", return_value=True):
            self.assertIn("brew install llama.cpp", install_hint())
        with mock.patch.object(core_paths, "is_windows", return_value=False), \
             mock.patch.object(core_paths, "is_macos", return_value=False):
            self.assertIn("Linux:", install_hint())


class TestCudaDllDiscovery(unittest.TestCase):
    def test_ensure_cuda_dll_dirs_noop_on_non_windows(self):
        with mock.patch.object(core_paths, "is_windows", return_value=False):
            self.assertEqual(core_paths.ensure_cuda_dll_dirs(), [])
            self.assertTrue(core_paths.cublas12_available())

    def test_ensure_cuda_dll_dirs_adds_llama_server_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            dll_dir = root / "inference"
            dll_dir.mkdir()
            (dll_dir / "llama-server.exe").write_bytes(b"exe")
            (dll_dir / "cublas64_12.dll").write_bytes(b"dll")
            with mock.patch.object(core_paths, "is_windows", return_value=True), \
                 mock.patch.object(core_paths, "_can_load_dll", return_value=False), \
                 mock.patch.object(core_paths, "find_llama_server",
                                   return_value=str(dll_dir / "llama-server.exe")), \
                 mock.patch.object(core_paths.os, "add_dll_directory", create=True) as add_dir, \
                 mock.patch.dict(os.environ, {"PATH": ""}, clear=False):
                added = core_paths.ensure_cuda_dll_dirs()
                self.assertIn(str(dll_dir), os.environ["PATH"])
            self.assertIn(str(dll_dir), added)
            add_dir.assert_any_call(str(dll_dir))


if __name__ == "__main__":
    unittest.main()
