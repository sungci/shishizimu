"""无窗口配置。所有硬件探测、安装与偏好写入均由测试替身隔离。"""
import json
import unittest
from pathlib import Path
from unittest import mock

from tests._bootstrap import ROOT

from core import portable, web_setup
from core.hardware import Hardware


class TestWebSetup(unittest.TestCase):
    def setUp(self):
        self.base = ROOT / "测试目录" / "App's 字幕"
        self.data = ROOT / "测试目录" / "模型与记录"
        self.form = {
            "install_dir": str(self.base), "data_dir": str(self.base), "portable_mode": True,
            "quality_preset": "balanced", "custom_asr": "auto", "custom_tier": "auto",
            "asr_lang": "auto", "target_lang": "双语互译", "denoise": True,
            "audio_source": "agent_mix", "refine_tier": "none", "download_source": "auto",
        }
        self.hw = Hardware(32, "RTX 4060", 8, 16, "win32")
        self.report = portable.EnvironmentReport(
            hw=self.hw, recommendation={}, python_exe="private-directory/python.exe",
            python_version=(3, 12, 9), python_kind="venv",
            packages={mod: True for mod, _ in portable.REQUIRED_MODULES},
            ffmpeg_path="private-directory/ffmpeg", llama_server_path="private-directory/llama",
            gguf_path="private-directory/model.gguf", asr_cached=True,
            data_free_gb=56.7, install_free_gb=123.0,
        )
        self.detect = self.enterContext(mock.patch.object(portable, "detect", return_value=self.hw))
        self.quick = self.enterContext(mock.patch.object(portable, "quick_check_installation", return_value=(True, [])))
        self.scan = self.enterContext(mock.patch.object(portable, "probe_environment", return_value=self.report))
        self.save = self.enterContext(mock.patch.object(portable, "save_user_preferences", autospec=True))
        self.install = self.enterContext(mock.patch.object(portable, "run_auto_setup", autospec=True))
        self.log, self.progress = mock.Mock(), mock.Mock()

    def test_defaults_are_a_safe_round_trip_even_before_install(self):
        with mock.patch.object(Path, "mkdir") as mkdir:
            self.assertEqual(web_setup.defaults(None, self.base), self.form)
            self.assertEqual(web_setup.validate(self.form), self.form)
            mkdir.assert_not_called()
        self.detect.assert_not_called()

    def test_old_resolved_models_do_not_override_the_next_preset(self):
        cfg = dict(install_dir=str(self.base), data_dir=str(self.data), portable_mode=True,
                   tier="7b", asr_model="medium", audio_source="tab", quality_preset="auto",
                   mirror=False, auto_launch_subtitle=False, python_exe="private", secret="private")
        form = web_setup.defaults(cfg, ROOT)
        self.assertEqual(form, dict(self.form, audio_source="mix", download_source="official"))
        self.assertEqual(cfg["data_dir"], str(self.data))

    def test_saved_preferences_override_only_their_own_environment_defaults(self):
        cfg = dict(custom_asr="tiny", custom_tier="7b", asr_lang="zh", denoise=False,
                   portable_mode=False, data_dir=str(self.data), refine_tier="3b")
        env = "ASR_LANG=en\nTARGET_LANG=不翻译\nAUDIO_DENOISE=1\nPRIVATE=ignored\n"
        with mock.patch.object(Path, "read_text", return_value=env):
            self.assertEqual(web_setup.defaults(cfg, self.base), dict(self.form, **cfg, target_lang="不翻译"))

    def test_validate_rejects_unknown_missing_or_noncanonical_values(self):
        invalid = {
            "denoise": 1, "portable_mode": "false", "custom_tier": "7B", "custom_asr": [],
            "quality_preset": None, "refine_tier": "7b", "asr_lang": "auto\nEXTRA=1",
            "target_lang": "双语互译\r\nPORT=0", "download_source": "https://other.invalid",
            "audio_source": "tab", "python_exe": "elsewhere", "tier": "1.8b",
        }
        for key, value in invalid.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "[一-龥]"):
                web_setup.validate({**self.form, key: value})
        for form in (None, [], {}, {"install_dir": str(self.base)}):
            with self.assertRaises(ValueError):
                web_setup.validate(form)

    def test_paths_require_a_local_directory_and_no_env_or_search_path_injection(self):
        bad_paths = ("", None, 123, ".", "../App", str(ROOT.anchor), "C:relative", r"\\host\share\dir",
                     "//host/share/a", r"\\?\C:\app", "https://other.invalid", str(ROOT / "a" / ".." / "b"),
                     str(ROOT / "test_web_setup.py") + "\0", str(ROOT / "x\nEXTRA=1"),
                     str(ROOT / "x\u2028EXTRA=1"), str(ROOT / "x;elsewhere"),
                     str(ROOT / "LPT1.txt"), str(ROOT / "invalid."), __file__, str(Path(__file__) / "child"))
        for key in ("install_dir", "data_dir"):
            for path in bad_paths:
                with self.subTest(key=key, path=path), self.assertRaisesRegex(ValueError, "目录"):
                    web_setup.validate({**self.form, "portable_mode": False, key: path})

    def test_portable_data_follows_the_new_install_dir_without_mutating_the_form(self):
        form = dict(self.form, install_dir=str(self.data))
        self.assertEqual(web_setup.validate(form)["data_dir"], str(self.data))
        self.assertEqual(form["data_dir"], str(self.base))

    def test_even_hidden_data_must_be_a_directory_and_resolved_paths_must_be_safe(self):
        for path in (123, [], "//server/share", str(self.data) + "\nNEW_KEY=1"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "数据目录"):
                web_setup.validate(dict(self.form, data_dir=path))
        with mock.patch.object(Path, "resolve", return_value=ROOT / "other;folder"):
            with self.assertRaisesRegex(ValueError, "安装目录"):
                web_setup.validate(self.form)

    def test_ready_uses_the_saved_model_pair_and_never_runs_full_detection(self):
        cfg = dict(self.form, tier="7b", asr_model="medium", refine_tier="1.5b", setup_ready=False)
        self.assertEqual(web_setup.ready(cfg), (True, []))
        self.quick.assert_called_once_with(str(self.base), str(self.base), asr_model="medium", tier="7b", refine_tier="1.5b")
        self.detect.assert_not_called()
        self.scan.assert_not_called()

    def test_bad_or_unavailable_install_does_not_trigger_setup_automatically(self):
        for cfg in (None, {}, {"install_dir": "relative"}):
            ok, missing = web_setup.ready(cfg)
            self.assertFalse(ok)
            self.assertTrue(missing)
        self.quick.assert_not_called()
        self.quick.side_effect = PermissionError("private-directory")
        ok, missing = web_setup.ready(self.form)
        self.assertFalse(ok)
        self.assertNotIn("private-directory", str(missing))
        self.install.assert_not_called()

    def test_damaged_saved_model_cannot_reach_cache_lookup(self):
        for asr in (["medium"], "../folder", "model\ninjection"):
            with self.subTest(asr=asr):
                ok, missing = web_setup.ready(dict(self.form, asr_model=asr))
                self.assertFalse(ok)
                self.assertTrue(missing)
        self.quick.assert_not_called()

    def test_saved_hand_picked_models_win_over_stale_resolved_pair(self):
        cfg = dict(self.form, custom_asr="base", custom_tier="7b", asr_model="small", tier="1.8b")
        web_setup.ready(cfg)
        self.assertEqual(self.quick.call_args.kwargs, dict(asr_model="base", tier="7b", refine_tier="none"))

    def test_detailed_probe_only_exposes_status_and_checks_real_deployment(self):
        self.quick.return_value = (False, ["应用程序文件"])
        self.report.packages["numpy"] = False
        self.report.asr_cached = False
        report = web_setup.probe(self.form)
        self.assertFalse(report["ready"])
        self.assertIn("应用程序文件", report["missing"])
        self.assertIn("语音模型", report["missing"])
        self.assertIn("numpy", str(report["missing"]))
        self.assertEqual((report["asr_model"], report["tier"]), ("large-v3-turbo", "1.8b"))
        self.assertEqual(report["free_gb"], self.report.data_free_gb)
        self.assertIn("RTX 4060", report["hardware"])
        self.assertNotIn("private-directory", json.dumps(report))
        self.save.assert_not_called()
        self.install.assert_not_called()

    def test_probe_preserves_explicit_models_and_reports_missing_refiner(self):
        form = dict(self.form, quality_preset="fast", custom_asr="medium", custom_tier="7b", refine_tier="3b")
        report = web_setup.probe(form)
        self.assertEqual((report["asr_model"], report["tier"], report["refine_tier"]), ("medium", "7b", "3b"))
        self.assertFalse(report["ready"])
        self.assertIn("润色模型", report["missing"])
        self.report.refine_gguf_path = "private-directory/refine.gguf"
        self.assertTrue(web_setup.probe(form)["ready"])

    def test_preferences_only_resolve_models_without_turning_them_into_overrides(self):
        form = dict(self.form, portable_mode=False, data_dir=str(self.data), custom_asr="tiny",
                    audio_source="mic", download_source="official", denoise=False)
        self.save.return_value = dict(form, asr_model="tiny", tier="1.8b", python_exe="existing",
                                      glossary="keep", setup_ready=False, missing_items=["语音模型"])
        result = web_setup.apply(form, repair=False, log=self.log, progress=self.progress)
        self.assertEqual(result["glossary"], "keep")
        self.assertEqual(result["python_exe"], "existing")
        self.assertTrue(result["setup_ready"])
        self.assertEqual(result["missing_items"], [])
        self.assertEqual(self.save.call_args.kwargs, dict(form, asr_model="tiny", tier="1.8b",
                                                        auto_launch_subtitle=True))
        self.install.assert_not_called()
        self.assertEqual(self.progress.call_args.args[0], 1.0)

    def test_missing_dependencies_or_explicit_repair_run_setup_without_pinning_auto_models(self):
        for repair in (False, True):
            with self.subTest(repair=repair):
                self.report.packages["numpy"] = repair
                self.install.return_value = dict(self.form, setup_ready=False, missing_items=["语音模型"])
                result = web_setup.apply(self.form, repair=repair, log=self.log, progress=self.progress)
                kwargs = self.install.call_args.kwargs
                self.assertIsNone(kwargs["asr_model"])
                self.assertEqual(kwargs["tier"], "auto")
                self.assertTrue(kwargs["auto_launch_subtitle"])
                self.assertFalse(kwargs["create_desktop_shortcut"])
                self.assertFalse(result["setup_ready"])
                self.install.reset_mock()
        self.save.assert_not_called()

    def test_forced_setup_preserves_explicit_model_pair_and_redacts_download_credentials(self):
        form = dict(self.form, custom_asr="medium", custom_tier="7b")
        self.install.return_value = dict(form, setup_ready=True, missing_items=[])
        web_setup.apply(form, repair=True, log=self.log, progress=self.progress)
        kwargs = self.install.call_args.kwargs
        self.assertEqual((kwargs["asr_model"], kwargs["tier"]), ("medium", "7b"))
        kwargs["log"]("下载 https://user:private@example.invalid/x?token=private")
        kwargs["progress"](0.25, "API_KEY=private")
        self.assertNotIn("private", str(self.log.call_args))
        self.assertNotIn("private", str(self.progress.call_args))
        self.assertEqual(self.progress.call_args.args[0], 0.25)
        self.scan.assert_not_called()

    def test_invalid_form_cannot_reach_the_probe_or_installation(self):
        form = dict(self.form, install_dir="//server/untrusted")
        with self.assertRaises(ValueError):
            web_setup.probe(form)
        with self.assertRaises(ValueError):
            web_setup.apply(form, repair=True, log=self.log, progress=self.progress)
        self.detect.assert_not_called()
        self.scan.assert_not_called()
        self.install.assert_not_called()
        self.save.assert_not_called()

    def test_probe_and_setup_io_errors_do_not_expose_paths_or_authentication(self):
        self.scan.side_effect = OSError("private-directory")
        with self.assertRaisesRegex(RuntimeError, "目录") as failed_probe:
            web_setup.probe(self.form)
        self.assertNotIn("private", str(failed_probe.exception))
        self.install.side_effect = OSError("private-directory")
        with self.assertRaisesRegex(RuntimeError, "目录") as failed_setup:
            web_setup.apply(self.form, repair=True, log=self.log, progress=self.progress)
        self.assertNotIn("private", str(failed_setup.exception))


if __name__ == "__main__":
    unittest.main()
