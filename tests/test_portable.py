"""可移植运行时、PC 环境探测、桌面快捷方式与桌面端辅助函数单元测试。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests._bootstrap import ROOT, complete_hf_snapshot

sys.path.insert(0, str(ROOT))

from core import APP_DISPLAY_NAME, EXE_NAME  # noqa: E402
import core.paths as core_paths  # noqa: E402
import core.portable as portable  # noqa: E402
import core.shortcut as shortcut  # noqa: E402
import desktop_app  # noqa: E402


class TestPortablePathsAndFfmpeg(unittest.TestCase):
    def test_find_ffmpeg_prefers_env_then_bin_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            local_ff = bin_dir / ("ffmpeg.exe" if core_paths.is_windows() else "ffmpeg")
            local_ff.write_text("bin", encoding="utf-8")
            env_ff = root / "custom-ffmpeg.exe"
            env_ff.write_text("env", encoding="utf-8")

            with mock.patch.object(core_paths, "BIN_DIR", bin_dir):
                with mock.patch.dict("os.environ", {"FFMPEG_PATH": str(env_ff)}, clear=False):
                    self.assertEqual(core_paths.find_ffmpeg(), str(env_ff))
                with mock.patch.dict("os.environ", {"FFMPEG_PATH": ""}, clear=False):
                    self.assertEqual(core_paths.find_ffmpeg(), str(local_ff))


class TestShortcutCreation(unittest.TestCase):
    def test_ps_shortcut_script_quotes_unicode_and_apostrophes(self):
        script = shortcut._build_ps_shortcut_script(
            lnk_path=Path("C:/Users/Test/桌面") / f"{APP_DISPLAY_NAME}.lnk",
            target_path=Path("D:/App's") / EXE_NAME,
            working_dir=Path("D:/App's"),
            icon_location="D:/App's/app_icon.ico",
        )
        self.assertIn("WScript.Shell", script)
        self.assertIn(f"D:\\App''s\\{EXE_NAME}", script)
        self.assertIn(f"{APP_DISPLAY_NAME}.lnk", script)

    def test_create_shortcut_invokes_encoded_powershell(self):
        with tempfile.TemporaryDirectory() as tmp:
            desk = Path(tmp) / "Desktop"
            target = Path(tmp) / EXE_NAME
            target.write_bytes(b"MZ")

            def _fake_run(cmd, **kwargs):
                self.assertEqual(cmd[0], "powershell")
                self.assertIn("-EncodedCommand", cmd)
                (desk / f"{APP_DISPLAY_NAME}.lnk").write_bytes(b"lnk")
                res = mock.Mock()
                res.returncode = 0
                res.stdout = ""
                res.stderr = ""
                return res

            with mock.patch("core.shortcut.is_windows", return_value=True), \
                 mock.patch("core.shortcut.subprocess.run", side_effect=_fake_run):
                lnk = shortcut.create_shortcut(target, directory=desk)
                self.assertEqual(lnk, desk.resolve() / f"{APP_DISPLAY_NAME}.lnk")
                self.assertTrue(lnk.exists())


class TestPortableEngine(unittest.TestCase):
    def test_unpacked_launcher_never_redirects_to_an_older_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, unpacked = root / "old", root / "字幕 新目录"
            old.mkdir()
            unpacked.mkdir()
            (old / "03_server.py").touch()
            with mock.patch.object(portable, "pointer_file_path", return_value=root / "install.json"):
                portable.save_portable_config(old, {"install_dir": str(old), "portable_mode": True})
                (unpacked / "portable.json").write_text(
                    '{"install_dir":".","data_dir":".","portable_mode":true}', encoding="utf-8")
                cfg = portable.detect_existing_installation(unpacked)
                self.assertEqual(Path(cfg["install_dir"]), unpacked.resolve())
                self.assertEqual(Path(cfg["data_dir"]), unpacked.resolve())

    def test_save_and_detect_existing_installation(self):
        with tempfile.TemporaryDirectory() as tmp:
            inst = Path(tmp) / "AppInstall"
            inst.mkdir()
            (inst / "03_server.py").write_text("# server", encoding="utf-8")
            ptr = Path(tmp) / "LocalAppData" / "install.json"

            with mock.patch("core.portable.pointer_file_path", return_value=ptr):
                portable.save_portable_config(
                    inst,
                    {"install_dir": str(inst), "data_dir": str(inst), "portable_mode": True},
                )
                detected_local = portable.detect_existing_installation(current_dir=inst)
                self.assertIsNotNone(detected_local)
                self.assertEqual(Path(detected_local["install_dir"]), inst.resolve())

                # Simulate launching from another dir (e.g. Downloads) finding pointer
                other = Path(tmp) / "Downloads"
                other.mkdir()
                detected_ptr = portable.detect_existing_installation(current_dir=other)
                self.assertIsNotNone(detected_ptr)
                self.assertEqual(Path(detected_ptr["install_dir"]), inst.resolve())

    def test_deploy_app_files_and_env_override_for_separate_data_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            inst = Path(tmp) / "Install"
            data = Path(tmp) / "DataDisk"
            portable.deploy_app_files(
                inst,
                data,
                portable_mode=False,
                tier="1.8b",
                asr_model="large-v3-turbo",
            )
            self.assertTrue((inst / "03_server.py").is_file())
            self.assertTrue((inst / "subtitle.html").is_file())
            self.assertTrue((inst / "core" / "exporter.py").is_file())
            self.assertTrue((data / "models").is_dir())
            self.assertTrue((data / "exports").is_dir())

            env_text = (inst / ".env").read_text(encoding="utf-8")
            self.assertIn(f"MODELS_DIR={data.resolve() / 'models'}", env_text)
            self.assertIn(f"EXPORT_DIR={data.resolve() / 'exports'}", env_text)
            self.assertIn("ASR_MODEL=large-v3-turbo", env_text)

    def test_probe_environment_runs_on_clean_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            inst = Path(tmp) / "EmptyTarget"
            rep = portable.probe_environment(inst, inst)
            self.assertGreater(rep.hw.cpu_cores, 0)
            self.assertGreater(rep.data_free_gb, 0.0)
            self.assertIsInstance(rep.missing_packages, list)

    def test_pick_llama_asset_prefers_cuda_when_gpu_present(self):
        assets = [
            {"name": "llama-b5000-bin-win-avx2-x64.zip"},
            {"name": "llama-b5000-bin-win-cuda-12.4-x64.zip"},
        ]
        self.assertEqual(portable._pick_llama_asset(assets, True)["name"], "llama-b5000-bin-win-cuda-12.4-x64.zip")
        self.assertEqual(portable._pick_llama_asset(assets, False)["name"], "llama-b5000-bin-win-avx2-x64.zip")


class TestDesktopAppHelpers(unittest.TestCase):
    def test_recommended_default_install_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean_dir = Path(tmp) / "Downloads"
            clean_dir.mkdir()
            self.assertEqual(desktop_app.recommended_default_install_dir(clean_dir), portable.default_install_dir())

            portable_dir = Path(tmp) / "USBApp"
            portable_dir.mkdir()
            (portable_dir / "portable.json").write_text("{}", encoding="utf-8")
            self.assertEqual(desktop_app.recommended_default_install_dir(portable_dir), portable_dir)

    def test_read_ui_env_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            inst = Path(tmp)
            (inst / ".env").write_text(
                "ASR_MODEL=medium\nASR_LANG=en\nTARGET_LANG=简体中文\nPORT=8010\nAUDIO_DENOISE=0\n",
                encoding="utf-8",
            )
            cfg = desktop_app.read_env_dict(inst / ".env")
            self.assertEqual(cfg["PORT"], "8010")
            self.assertEqual(cfg["ASR_MODEL"], "medium")
            form = desktop_app.web_setup.defaults({}, inst)
            self.assertEqual(form["target_lang"], "简体中文")
            self.assertEqual(form["asr_lang"], "auto")
            self.assertFalse(form["denoise"])
            self.assertEqual(form["refine_tier"], "none")
            self.assertNotIn("PORT", form)

    def test_web_form_maps_audio_source(self):
        self.assertEqual([k for k, _ in portable.AUDIO_SOURCE_CHOICES], ["agent_mix", "mic", "mix"])
        self.assertEqual(portable.normalize_audio_source("tab"), "mix")
        self.assertEqual(portable.normalize_audio_source("unknown"), "agent_mix")
        for source in ("agent_mix", "mic", "mix", "tab"):
            form = desktop_app.web_setup.defaults({"audio_source": source}, ROOT)
            self.assertEqual(form["audio_source"], "mix" if source == "tab" else source)

    def test_desktop_agent_command_is_accepted_by_audio_agent(self):
        from audio_agent import parse_args

        with mock.patch.object(desktop_app, "load_portable_config", return_value=None):
            app = desktop_app.DesktopApp(initial_dir=ROOT)
        app._sub_port = 18000
        with mock.patch.object(app, "_resolve_target_python", return_value=sys.executable), \
             mock.patch.object(app, "_service_env", return_value={}), \
             mock.patch.object(app, "_diag"), \
             mock.patch.object(desktop_app.subprocess, "Popen") as launch, \
             mock.patch.object(desktop_app.threading, "Thread"):
            app._start_agent_if_needed()
        command = launch.call_args.args[0]
        script = next(i for i, item in enumerate(command) if Path(item).name == "audio_agent.py")
        with mock.patch.object(sys, "argv", command[script:]):
            args = parse_args()
        self.assertEqual(args.url.split("?")[0], "ws://127.0.0.1:18000/asr")
        self.assertEqual(args.source, "mix")

    def test_resolve_quality_preset_and_save_preferences(self):
        from core.hardware import Hardware
        self.assertEqual([k for k, _ in portable.QUALITY_PRESETS], ["fast", "balanced", "accurate"])

        hw_gpu_8g = Hardware(ram_gb=32.0, gpu_name="RTX 4060", vram_gb=8.0, cpu_cores=16, platform="win32")
        self.assertEqual(portable.resolve_quality_preset("fast", hw_gpu_8g), ("x-asr-160", "1.8b"))
        self.assertEqual(portable.resolve_quality_preset("balanced", hw_gpu_8g), ("x-asr-160", "1.8b"))
        self.assertEqual(portable.resolve_quality_preset("auto", hw_gpu_8g), ("x-asr-160", "1.8b"))
        self.assertEqual(portable.resolve_quality_preset("accurate", hw_gpu_8g), ("x-asr-160", "7b"))

        hw_gpu_12g = Hardware(ram_gb=32.0, gpu_name="RTX 4070", vram_gb=12.0, cpu_cores=16, platform="win32")
        self.assertEqual(portable.resolve_quality_preset("accurate", hw_gpu_12g), ("x-asr-160", "7b"))

        hw_cpu = Hardware(ram_gb=16.0, gpu_name="", vram_gb=0.0, cpu_cores=8, platform="win32")
        self.assertEqual(portable.resolve_quality_preset("fast", hw_cpu), ("x-asr-160", "1.8b"))
        self.assertEqual(portable.resolve_quality_preset("balanced", hw_cpu), ("x-asr-160", "1.8b"))
        self.assertEqual(portable.resolve_quality_preset("accurate", hw_cpu), ("x-asr-160", "1.8b"))

        with tempfile.TemporaryDirectory() as tmp:
            inst = Path(tmp)
            ptr = inst / "LocalAppData" / "install.json"
            with mock.patch("core.portable.pointer_file_path", return_value=ptr):
                saved = portable.save_user_preferences(
                    inst, inst,
                    portable_mode=True,
                    quality_preset="balanced",
                    tier="1.8b",
                    asr_model="large-v3-turbo",
                    asr_lang="en",
                    target_lang="简体中文",
                    denoise=False,
                    audio_source="mic",
                    auto_launch_subtitle=True,
                )
            self.assertEqual(saved["asr_lang"], "en")
            self.assertEqual(saved["audio_source"], "mic")
            env_txt = (inst / ".env").read_text(encoding="utf-8")
            self.assertIn("ASR_LANG=en", env_txt)
            self.assertIn("AUDIO_DENOISE=0", env_txt)

            ready, missing = portable.quick_check_installation(inst, inst)
            self.assertFalse(ready)
            self.assertIn("应用程序文件", missing)

            # 有 1.8B 模型时切换目标档位为 7b 应判定翻译模型尚未就绪
            (inst / "models").mkdir(parents=True, exist_ok=True)
            from core.streamrevise import MODEL_FILE
            (inst / "models" / MODEL_FILE).write_bytes(b"1.8b")
            _, miss_18 = portable.quick_check_installation(inst, inst, tier="1.8b")
            _, miss_7b = portable.quick_check_installation(inst, inst, tier="7b")
            self.assertNotIn("翻译模型", miss_18)
            self.assertIn("翻译模型", miss_7b)

            with mock.patch("core.portable.pointer_file_path", return_value=ptr):
                saved_ref = portable.save_user_preferences(
                    inst, inst,
                    refine_tier="3b",
                )
            self.assertTrue(saved_ref["asr_refine"])
            self.assertEqual(saved_ref["refine_tier"], "3b")
            self.assertEqual(saved_ref["refine_model"], "qwen2.5-3b-instruct")
            env_ref = (inst / ".env").read_text(encoding="utf-8")
            self.assertIn("ASR_REFINE=1", env_ref)
            self.assertIn("REFINE_TIER=3b", env_ref)
            self.assertIn("REFINE_MODEL=qwen2.5-3b-instruct", env_ref)

            # 启用内置润色模型但未下载对应 GGUF 时，应判定润色模型未就绪
            _, miss_ref = portable.quick_check_installation(inst, inst, tier="1.8b", refine_tier="3b")
            self.assertIn("润色模型", miss_ref)
            (inst / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf").write_bytes(b"q3b")
            _, miss_ref_ok = portable.quick_check_installation(inst, inst, tier="1.8b", refine_tier="3b")
            self.assertNotIn("润色模型", miss_ref_ok)

            # 便携模式下不得因本机默认 ~/.cache 有 ASR 模型而误报数据目录已就绪；应可迁移复制
            host_hub = Path(tmp) / "host_hub"
            host_snap = host_hub / "models--Systran--faster-whisper-small" / "snapshots" / "rev1"
            host_snap.mkdir(parents=True)
            complete_hf_snapshot(host_snap)
            (host_snap / "model.bin").write_bytes(b"smallbin")
            with mock.patch("core.portable.hf_hub_cache_dir", return_value=host_hub):
                _, miss_asr = portable.quick_check_installation(inst, inst, asr_model="small", tier="1.8b", refine_tier="none")
                self.assertIn("语音模型", miss_asr)
                self.assertTrue(portable.migrate_host_asr_cache(inst, "small"))
                _, miss_asr_ok = portable.quick_check_installation(inst, inst, asr_model="small", tier="1.8b", refine_tier="none")
                self.assertNotIn("语音模型", miss_asr_ok)

    def test_detect_refine_capabilities_builtin_hardware_tiers(self):
        from core.hardware import Hardware

        low_hw = Hardware(ram_gb=8.0, gpu_name="", vram_gb=0.0, cpu_cores=4, platform="win32")
        cap_low = portable.detect_refine_capabilities(low_hw)
        self.assertFalse(cap_low.capable)
        self.assertEqual(cap_low.choices, ("none",))

        mid_cpu = Hardware(ram_gb=16.0, gpu_name="", vram_gb=0.0, cpu_cores=8, platform="win32")
        cap_cpu = portable.detect_refine_capabilities(mid_cpu)
        self.assertTrue(cap_cpu.capable)
        self.assertEqual(cap_cpu.choices, ("none", "1.5b"))
        self.assertEqual(cap_cpu.recommended_tier, "1.5b")

        gpu_hw = Hardware(ram_gb=32.0, gpu_name="RTX 4060", vram_gb=8.0, cpu_cores=16, platform="win32")
        cap_gpu = portable.detect_refine_capabilities(gpu_hw)
        self.assertTrue(cap_gpu.capable)
        self.assertEqual(cap_gpu.choices, ("none", "1.5b", "3b"))
        self.assertEqual(cap_gpu.recommended_tier, "1.5b")

    def test_terminate_process_tree_kills_tree_before_stub_exits_on_windows(self):
        fake_proc = mock.MagicMock()
        fake_proc.pid = 4242
        fake_proc.poll.return_value = None
        with mock.patch.object(desktop_app, "is_windows", return_value=True), \
             mock.patch.object(desktop_app.subprocess, "run") as m_run:
            desktop_app.terminate_process_tree(fake_proc)
        m_run.assert_called_once()
        cmd = m_run.call_args[0][0]
        self.assertEqual(cmd[:4], ["taskkill", "/PID", "4242", "/T"])
        fake_proc.terminate.assert_not_called()

    def test_web_probe_displays_concrete_models_and_device(self):
        from core.hardware import Hardware
        hw = Hardware(ram_gb=32.0, gpu_name="NVIDIA GeForce RTX 4060", vram_gb=8.0,
                      cpu_cores=16, platform="win32")
        form = desktop_app.web_setup.defaults({"custom_asr": "x-asr-160",
                                               "custom_tier": "1.8b", "refine_tier": "1.5b"}, ROOT)
        report = mock.Mock(missing_packages=[], gguf_path=None)
        with mock.patch.object(portable, "detect", return_value=hw), \
                mock.patch.object(portable, "quick_check_installation", return_value=(True, [])), \
                mock.patch.object(portable, "probe_environment", return_value=report):
            result = desktop_app.web_setup.probe(form)
        self.assertEqual(result["asr_model"], "x-asr-160")
        self.assertEqual(result["tier"], "1.8b")
        self.assertEqual(result["refine_tier"], "none")
        self.assertTrue(result["asr_ready"])
        self.assertIsNone(result["refine_ready"])
        self.assertFalse(result["mt_ready"])
        self.assertIn("翻译模型", result["missing"])
        self.assertIn("RTX 4060", result["hardware"])


class TestFreshPcResilience(unittest.TestCase):
    def test_bootstrap_light_pkgs_includes_scipy(self):
        import bootstrap as bs
        self.assertIn("scipy", bs.LIGHT_PKGS)

    def test_vcredist_available_checks_system32_dlls(self):
        with tempfile.TemporaryDirectory() as tmp:
            sys32 = Path(tmp) / "System32"
            sys32.mkdir(parents=True)
            with mock.patch.object(portable, "is_windows", return_value=True), \
                 mock.patch.dict("os.environ", {"SystemRoot": tmp}, clear=False), \
                 mock.patch("ctypes.WinDLL", side_effect=OSError("missing")):
                self.assertFalse(portable.vcredist_available())
                (sys32 / "vcruntime140_1.dll").write_bytes(b"mz")
                (sys32 / "msvcp140.dll").write_bytes(b"mz")
                self.assertTrue(portable.vcredist_available())

    def test_ensure_vcredist_installed_falls_back_to_direct_download(self):
        calls: list[list[str]] = []
        avail_seq = [False, False, True, True]

        def fake_stream(cmd, _log, env=None, cwd=None):
            calls.append(list(cmd))
            return 0

        def fake_download(urls, dest, _log):
            self.assertEqual(urls, (portable.VCREDIST_URL,))
            Path(dest).write_bytes(b"exe")
            return True

        with mock.patch.object(portable, "vcredist_available", side_effect=avail_seq), \
             mock.patch.object(portable.shutil, "which", return_value=None), \
             mock.patch.object(portable, "_download_file", side_effect=fake_download), \
             mock.patch.object(portable, "_stream_cmd", side_effect=fake_stream):
            ok = portable.ensure_vcredist_installed()

        self.assertTrue(ok)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1:], ["/install", "/quiet", "/norestart"])

    def test_bootstrap_pip_from_mirror_uses_whl_pythonpath(self):
        html_body = '<a href="../../packages/ab/cd/pip-25.0.1-py3-none-any.whl#sha256=123">pip</a>'

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return html_body.encode("utf-8")

        captured: dict[str, object] = {}

        def fake_stream(cmd, _log, env=None, cwd=None):
            captured["cmd"] = list(cmd)
            captured["env"] = dict(env or {})
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rt_py = tmp_dir / "python.exe"
            rt_py.write_bytes(b"py")
            with mock.patch("urllib.request.urlopen", return_value=FakeResp()), \
                 mock.patch.object(portable, "_download_file", return_value=True) as m_dl, \
                 mock.patch.object(portable, "_stream_cmd", side_effect=fake_stream):
                ok = portable._bootstrap_pip_from_mirror(rt_py, tmp_dir, lambda _m: None)

        self.assertTrue(ok)
        self.assertIn("pip-25.0.1-py3-none-any.whl", m_dl.call_args[0][0][0])
        self.assertEqual(captured["cmd"][1:7], ["-m", "pip", "install", "--no-input", "pip", "setuptools"])
        self.assertEqual(captured["env"]["PYTHONPATH"], str(tmp_dir / "pip-py3-none-any.whl"))

    def test_cpu_recognizer_does_not_install_gpu_dependencies(self):
        from core.hardware import Hardware

        hw = Hardware(ram_gb=16.0, gpu_name="RTX 4060", vram_gb=8.0, cpu_cores=8, platform="win32")
        pkgs = {m: True for m, _ in portable.REQUIRED_MODULES}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(portable, "probe_python_packages", return_value=pkgs), \
                mock.patch.object(portable, "_bundled_sherpa", return_value=True), \
                mock.patch.object(portable, "_stream_cmd") as run:
            portable.install_python_dependencies("python.exe", tmp, mirror_mode="official", hw=hw)
            run.assert_not_called()
        self.assertIn("sherpa_onnx", pkgs)
        self.assertNotIn("torch", pkgs)

    def test_ensure_portable_ffmpeg_falls_back_to_pypi_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            inst = Path(tmp)
            fake_py = inst / "python.exe"
            fake_py.write_bytes(b"py")

            def fake_stream(cmd, _log, env=None, cwd=None):
                target_idx = cmd.index("--target") + 1
                ff_bin = Path(cmd[target_idx]) / "imageio_ffmpeg" / "binaries" / "ffmpeg-win-x86_64-v7.exe"
                ff_bin.parent.mkdir(parents=True, exist_ok=True)
                ff_bin.write_bytes(b"x" * 1_500_000)
                return 0

            with mock.patch.object(portable, "is_windows", return_value=True), \
                 mock.patch.object(portable.shutil, "which", return_value=None), \
                 mock.patch.object(portable, "_download_file", return_value=False), \
                 mock.patch.object(portable, "_stream_cmd", side_effect=fake_stream):
                got = portable.ensure_portable_ffmpeg(inst, python_exe=str(fake_py), mirror=True)

            self.assertIsNotNone(got)
            self.assertTrue(Path(got).is_file())
            self.assertEqual(Path(got), (inst / "bin" / "ffmpeg.exe").resolve())

    def test_run_auto_setup_reports_missing_items_when_incomplete(self):
        from core.hardware import Hardware

        hw = Hardware(ram_gb=16.0, gpu_name="", vram_gb=0.0, cpu_cores=8, platform="win32")
        with tempfile.TemporaryDirectory() as tmp:
            inst = Path(tmp) / "app"
            (inst / ".venv" / "Scripts").mkdir(parents=True)
            py = inst / ".venv" / "Scripts" / "python.exe"
            py.write_bytes(b"py")
            for name in ("03_server.py", "start.py", "subtitle.html"):
                (inst / name).write_text("ok", encoding="utf-8")

            with mock.patch.object(portable, "detect", return_value=hw), \
                 mock.patch.object(portable, "pointer_file_path", return_value=Path(tmp) / "install.json"), \
                 mock.patch.object(portable, "deploy_app_files", return_value=inst / EXE_NAME), \
                 mock.patch.object(portable, "ensure_vcredist_installed", return_value=True), \
                 mock.patch.object(portable, "ensure_python_runtime", return_value=str(py)), \
                 mock.patch.object(portable, "install_python_dependencies"), \
                 mock.patch.object(portable, "ensure_portable_ffmpeg", return_value=None), \
                 mock.patch.object(portable, "ensure_portable_llama_server", return_value=None), \
                 mock.patch.object(portable.shutil, "which", return_value=None), \
                 mock.patch.object(portable, "find_llama_server", return_value=None), \
                 mock.patch.object(portable, "find_gguf", return_value=None), \
                 mock.patch.object(portable, "hf_model_cached", return_value=False), \
                 mock.patch.object(portable, "_stream_cmd", return_value=1), \
                 mock.patch.object(portable, "ensure_asr_model_cached", return_value=False):
                cfg = portable.run_auto_setup(
                    install_dir=inst,
                    data_dir=inst,
                    portable_mode=True,
                    quality_preset="light",
                )

            self.assertFalse(cfg["setup_ready"])
            self.assertIn("音频组件", cfg["missing_items"])
            self.assertIn("翻译引擎", cfg["missing_items"])
            self.assertIn("翻译模型", cfg["missing_items"])
            self.assertIn("语音模型", cfg["missing_items"])


class TestBundledBinPortableMode(unittest.TestCase):
    def test_recommended_default_install_dir_prefers_dir_with_bundled_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "PortableBundle"
            (bundle_dir / "bin").mkdir(parents=True)
            ll_name = "llama-server.exe" if portable.is_windows() else "llama-server"
            (bundle_dir / "bin" / ll_name).write_bytes(b"exe")
            self.assertEqual(desktop_app.recommended_default_install_dir(bundle_dir), bundle_dir)

    def test_pick_llama_asset_excludes_arm64_and_cudart_and_finds_companion(self):
        assets = [
            {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip"},
            {"name": "llama-b12969-bin-win-cpu-arm64.zip"},
            {"name": "llama-b12969-bin-win-cpu-x64.zip"},
            {"name": "llama-b12969-bin-win-vulkan-x64.zip"},
            {"name": "llama-b12969-bin-win-cuda-12.4-x64.zip"},
        ]
        picked_cuda = portable._pick_llama_asset(assets, True)
        self.assertEqual(picked_cuda["name"], "llama-b12969-bin-win-cuda-12.4-x64.zip")
        companion = portable._pick_llama_cudart_asset(assets, picked_cuda["name"])
        self.assertIsNotNone(companion)
        self.assertEqual(companion["name"], "cudart-llama-bin-win-cuda-12.4-x64.zip")

        picked_univ = portable._pick_llama_asset(assets, False)
        self.assertEqual(picked_univ["name"], "llama-b12969-bin-win-vulkan-x64.zip")
        picked_cpu = portable._pick_llama_asset(assets, True, preferred_mode="cpu")
        self.assertEqual(picked_cpu["name"], "llama-b12969-bin-win-cpu-x64.zip")

    def test_resolve_real_ffmpeg_skips_chocolatey_shim(self):
        with tempfile.TemporaryDirectory() as tmp:
            choco = Path(tmp) / "chocolatey"
            shim = choco / "bin" / "ffmpeg.exe"
            shim.parent.mkdir(parents=True)
            shim.write_bytes(b"s" * 390_000)
            real = choco / "lib" / "ffmpeg" / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
            real.parent.mkdir(parents=True)
            real.write_bytes(b"r" * 6_000_000)

            with mock.patch.object(portable, "is_windows", return_value=True):
                got = portable._resolve_real_ffmpeg(str(shim))
            self.assertEqual(Path(got), real)

    def test_ensure_and_probe_use_exe_seed_bin_without_network(self):
        from core.hardware import Hardware

        hw = Hardware(ram_gb=16.0, gpu_name="", vram_gb=0.0, cpu_cores=8, platform="win32")
        with tempfile.TemporaryDirectory() as tmp:
            seed_root = Path(tmp) / "SeedZip"
            seed_bin = seed_root / "bin"
            seed_bin.mkdir(parents=True)
            ff_name = "ffmpeg.exe" if portable.is_windows() else "ffmpeg"
            ll_name = "llama-server.exe" if portable.is_windows() else "llama-server"
            (seed_bin / ff_name).write_bytes(b"ff")
            (seed_bin / ll_name).write_bytes(b"ll")
            (seed_bin / "ggml.dll").write_bytes(b"dll")

            inst = Path(tmp) / "TargetInstall"
            with mock.patch.object(portable, "_exe_seed_bin_dir", return_value=seed_bin), \
                 mock.patch.object(portable, "find_ffmpeg", return_value=None), \
                 mock.patch.object(portable, "find_llama_server", return_value=None), \
                 mock.patch.object(portable, "detect", return_value=hw):
                rep = portable.probe_environment(inst, inst)
                self.assertEqual(Path(rep.ffmpeg_path), seed_bin / ff_name)
                self.assertEqual(Path(rep.llama_server_path), seed_bin / ll_name)

                got_ff = portable.ensure_portable_ffmpeg(inst)
                got_ll = portable.ensure_portable_llama_server(inst, hw)
                self.assertEqual(Path(got_ff), (inst / "bin" / ff_name).resolve())
                self.assertEqual(Path(got_ll), (inst / "bin" / ll_name).resolve())
                self.assertTrue((inst / "bin" / "ggml.dll").is_file())

    def test_preset_switch_does_not_lock_to_7b_on_existing_config(self):
        from core.hardware import Hardware

        hw = Hardware(ram_gb=32.0, gpu_name="RTX 4060", vram_gb=8.0, cpu_cores=16, platform="win32")
        from core import web_setup
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"install_dir": tmp, "data_dir": tmp, "quality_preset": "accurate",
                   "tier": "7b", "asr_model": "small"}
            prefs = web_setup.defaults(cfg, Path(tmp))
            self.assertEqual(prefs["custom_tier"], "auto")
            self.assertEqual(prefs["custom_asr"], "x-asr-160")
            for preset, expected in (("balanced", ("x-asr-160", "1.8b")), ("fast", ("x-asr-160", "1.8b"))):
                self.assertEqual(portable.resolve_quality_preset(
                    preset, hw, explicit_tier=prefs["custom_tier"], explicit_asr=prefs["custom_asr"]), expected)


class TestModelDownloadProgressAndMirror(unittest.TestCase):
    def test_download_log_forwarder_updates_progress_from_percent_lines(self):
        logs: list[str] = []
        progs: list[tuple[float, str]] = []
        fwd = portable._make_download_log_forwarder(
            0.72, 0.08, "3/5 正在下载翻译模型：",
            lambda p, m: progs.append((round(p, 4), m)),
            logs.append,
        )
        fwd("[*] Selected: Hy-MT3-1.8B-Q4_K_M.gguf")
        self.assertEqual(progs, [])
        fwd("[下载进度] Hy-MT3-1.8B-Q4_K_M.gguf: 643.0 / 1286.0 MB (50%) · 2.50 MB/s")
        self.assertEqual(len(progs), 1)
        self.assertAlmostEqual(progs[0][0], 0.76, places=4)
        self.assertIn("643.0 / 1286.0 MB", progs[0][1])

    def test_modelscope_download_streams_part_and_emits_progress(self):
        import io
        import contextlib
        import download_model

        chunks = [b"A" * 1024, b"B" * 1024, b""]

        class _Resp:
            status = 200
            headers = {"Content-Length": "2048"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, _n=-1):
                return chunks.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            buf = io.StringIO()
            with mock.patch("urllib.request.urlopen", return_value=_Resp()), \
                 contextlib.redirect_stdout(buf):
                got = download_model.download_from_modelscope(
                    "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
                    "qwen2.5-1.5b-instruct-q4_k_m.gguf",
                    out_dir,
                    interval_sec=0.0,
                )
            self.assertEqual(got, out_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf")
            self.assertTrue(got.is_file())
            self.assertEqual(got.read_bytes(), b"A" * 1024 + b"B" * 1024)
            self.assertFalse((out_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf.part").exists())
            self.assertIn("[下载进度] qwen2.5-1.5b-instruct-q4_k_m.gguf:", buf.getvalue())

    def test_progress_tqdm_class_emits_line_progress(self):
        import io
        import contextlib
        import download_model

        cls = download_model.make_progress_tqdm_class("Hy-MT3-1.8B.gguf", interval_sec=0.0)
        if cls is None:
            self.skipTest("tqdm not installed in current python")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bar = cls(total=1024 * 1024, desc="Hy-MT3-1.8B.gguf")
            bar.update(512 * 1024)
            bar.update(512 * 1024)
            bar.close()
        out = buf.getvalue()
        self.assertIn("[下载进度] Hy-MT3-1.8B.gguf:", out)
        self.assertIn("(100%)", out)

    def test_download_log_forwarder_forwards_speed_and_wait_lines(self):
        logs: list[str] = []
        progs: list[tuple[float, str]] = []
        fwd = portable._make_download_log_forwarder(
            0.72, 0.08, "3/5 正在下载翻译模型：",
            lambda p, m: progs.append((round(p, 4), m)),
            logs.append,
        )
        fwd("[测速] 已选最快通道：HF-Mirror (2.1 MB/s)")
        fwd("[等待] 检测到同模型下载锁，正在等待前序任务结束...")
        self.assertEqual(len(progs), 2)
        self.assertIn("[测速]", progs[0][1])
        self.assertIn("[等待]", progs[1][1])

    def test_terminate_active_setup_procs_cleans_tracked_children(self):
        fake_proc = mock.MagicMock()
        fake_proc.pid = 77889
        fake_proc.poll.return_value = None
        portable._ACTIVE_SETUP_PROCS.add(fake_proc)
        try:
            with mock.patch.object(portable, "is_windows", return_value=True), \
                 mock.patch.object(portable.subprocess, "run") as m_run:
                killed = portable.terminate_active_setup_procs()
            self.assertEqual(killed, 1)
            m_run.assert_called_once()
            self.assertEqual(portable._ACTIVE_SETUP_PROCS, set())
        finally:
            portable._ACTIVE_SETUP_PROCS.discard(fake_proc)


if __name__ == "__main__":
    unittest.main()
