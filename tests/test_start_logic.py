"""start.py 启动逻辑测试：编码修复、ASR 缓存检测、下载提示与心跳。

start.py 顶层仅依赖 core.* 标准库模块，可直接 import；
测试覆盖 build_env 环境变量注入、stream 编码回退、缓存检测纯函数与心跳线程。
"""
import contextlib
import hashlib
import io
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests._bootstrap import ROOT, complete_hf_snapshot

sys.path.insert(0, str(ROOT))

import start  # noqa: E402 - 需先注入 ROOT 到 sys.path 才能 import


class TestBuildEnv(unittest.TestCase):
    def test_thread_limits_are_per_child_and_only_for_fast_gpu(self):
        for fast, gpu, device in (("1", True, "auto"), ("1", False, "auto"),
                                  ("0", True, "auto"), ("1", True, "cpu")):
            with mock.patch.dict(os.environ, {"FAST_LIVE": fast, "ASR_DEVICE": device,
                                              "OPENBLAS_NUM_THREADS": "3"}, clear=True):
                env = start.build_env(None, "small", gpu=gpu)
                self.assertEqual(env["OPENBLAS_NUM_THREADS"], "3")
                self.assertEqual("OMP_NUM_THREADS" in env, gpu and fast == "1" and device != "cpu")
                self.assertNotIn("OMP_NUM_THREADS", os.environ)

    def test_injects_utf8_io_encoding(self):
        env = start.build_env(None, "small")
        self.assertEqual(env.get("PYTHONIOENCODING"), "utf-8")

    def test_overrides_external_gbk_encoding(self):
        with mock.patch.dict(os.environ, {"PYTHONIOENCODING": "gbk"}, clear=False):
            env = start.build_env(None, "small")
        self.assertEqual(env.get("PYTHONIOENCODING"), "utf-8",
                         "外部 GBK 设置应被强制覆盖为 UTF-8")

    def test_preserves_existing_env_and_defaults(self):
        custom = {
            "SOURCE_LANG": "法语",
            "TARGET_LANG": "日语",
            "ASR_LANG": "en",
            "ASR_MODEL": "base",
            "MT_URL": "http://custom:9999/v1/chat/completions",
            "HOST": "0.0.0.0",
            "PORT": "9000",
        }
        with mock.patch.dict(os.environ, custom, clear=False):
            env = start.build_env(None, "small")
        for key, value in custom.items():
            self.assertEqual(env.get(key), "auto" if key == "ASR_LANG" else value)

    def test_defaults_when_env_missing(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            env = start.build_env(None, "small")
        self.assertEqual(env["SOURCE_LANG"], "中文")
        self.assertEqual(env["TARGET_LANG"], "简体中文")
        self.assertEqual(env["ASR_LANG"], "auto")
        self.assertEqual(env["ASR_MODEL"], "small")
        self.assertEqual(env["HOST"], "127.0.0.1")
        self.assertEqual(env["PORT"], "8000")
        self.assertIn("8080", env["MT_URL"])


class _FakeProc:
    """最小化的假子进程：仅提供可迭代的 stdout。"""

    def __init__(self, data: bytes):
        self.stdout = io.BytesIO(data)


class TestStreamDecoding(unittest.TestCase):
    def test_gbk_utf8_and_invalid_lines(self):
        data = (
            "中文测试".encode("gbk") + b"\n"          # GBK 中文：应回退解码为中文
            + "hello 世界".encode("utf-8") + b"\n"     # UTF-8 行：严格解码成功
            + b"\xff\xfe\x80bad\n"                      # 无效字节：replace 兜底不抛异常
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            start.stream(_FakeProc(data), "asr")
        out = buf.getvalue()
        self.assertIn("中文测试", out, "GBK 编码中文应被正确解码，不能乱码")
        self.assertIn("hello 世界", out, "UTF-8 行应正确解码")
        self.assertIn("[asr]", out, "应带标签前缀")
        self.assertIn("bad", out, "无效字节行不应导致整行丢失或抛异常")

    def test_decode_line_pure(self):
        self.assertEqual(start.decode_line("你好".encode("utf-8")), "你好")
        self.assertEqual(start.decode_line("你好".encode("gbk")), "你好")
        self.assertIsInstance(start.decode_line(b"\xff\xfe"), str, "replace 兜底不抛异常")


class TestAsrCacheDetection(unittest.TestCase):
    """双缓存检测：SimulStreaming 需 HF model.bin 与内置 whisper .pt 两套齐全。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache = Path(self._tmp.name)
        self.whisper = self.cache / "whisper"
        self.whisper.mkdir(parents=True, exist_ok=True)
        # 用可控的小文件内容替代真实 461MB 模型，避免测试依赖真实缓存或大文件。
        self._pt_content = b"fake-whisper-pt-content-for-test"
        self._pt_hash = hashlib.sha256(self._pt_content).hexdigest()

    def _make_snapshot(self, size: str) -> Path:
        snap = self.cache / f"models--Systran--faster-whisper-{size}" / "snapshots" / "abc123"
        snap.mkdir(parents=True, exist_ok=True)
        return snap

    def _make_hf_complete(self, size: str = "small", nonempty: bool = True) -> None:
        snap = self._make_snapshot(size)
        complete_hf_snapshot(snap)
        (snap / "model.bin").write_bytes(b"x" * 100 if nonempty else b"")

    def _make_pt(self, size: str = "small", content: bytes | None = None) -> Path:
        pt = self.whisper / f"{size}.pt"
        pt.write_bytes(self._pt_content if content is None else content)
        return pt

    def _cached(self, size: str = "small") -> bool:
        """用注入的 hash 表调用被测函数，隔离真实官方 hash。"""
        with mock.patch.dict(start.WHISPER_MODEL_SHA256, {size: self._pt_hash}, clear=False):
            return start.asr_model_cached(size, cache_dir=self.cache,
                                          whisper_cache_dir=self.whisper)

    def test_not_cached_when_repo_missing(self):
        self.assertFalse(start.asr_model_cached("small", cache_dir=self.cache,
                                                whisper_cache_dir=self.whisper))

    def test_only_hf_complete_is_false(self):
        """仅 HF model.bin 完整、small.pt 缺失 → False（本 Bug 的核心场景）。"""
        self._make_hf_complete("small")
        self.assertFalse(self._cached("small"),
                         "旧实现只检查 HF 会误判为已缓存，必须同时检查 .pt")

    def test_only_pt_complete_is_false(self):
        """仅 small.pt 完整、HF model.bin 缺失 → False。"""
        self._make_pt("small")
        self.assertFalse(self._cached("small"))

    def test_both_complete_is_true(self):
        """两套都完整 → True。"""
        self._make_hf_complete("small")
        self._make_pt("small")
        self.assertTrue(self._cached("small"))

    def test_corrupted_pt_sha256_is_false(self):
        """small.pt 存在但 SHA256 不符 → False。"""
        self._make_hf_complete("small")
        self._make_pt("small", content=b"corrupted-content")
        self.assertFalse(self._cached("small"),
                         "损坏的 .pt 必须被识别为未缓存，触发重新下载")

    def test_hf_model_bin_empty_is_false(self):
        """HF model.bin 为 0 字节 → False，即便 .pt 完整。"""
        self._make_hf_complete("small", nonempty=False)
        self._make_pt("small")
        self.assertFalse(self._cached("small"))

    def test_multiple_snapshots_any_valid(self):
        """只允许使用 refs/main 指向的完整快照。"""
        for name in ("aaa", "bbb"):
            snap = self.cache / "models--Systran--faster-whisper-small" / "snapshots" / name
            snap.mkdir(parents=True, exist_ok=True)
            complete_hf_snapshot(snap)
        # 第一个空，第二个非空
        (self.cache / "models--Systran--faster-whisper-small" / "snapshots" / "aaa"
         / "model.bin").write_bytes(b"")
        (self.cache / "models--Systran--faster-whisper-small" / "snapshots" / "bbb"
         / "model.bin").write_bytes(b"x" * 100)
        self._make_pt("small")
        self.assertTrue(self._cached("small"))

        complete_hf_snapshot(snap.parent / "aaa")
        self.assertFalse(self._cached("small"))

    def test_incomplete_tokenizer_is_not_offline_ready(self):
        self._make_hf_complete()
        self._make_pt()
        (self._make_snapshot("small") / "tokenizer.json").write_bytes(b"")
        self.assertFalse(self._cached())

    def test_other_size_pt_path_is_checked(self):
        """不同 size 检查对应 <size>.pt，不能错查 small.pt。"""
        self._make_hf_complete("base")
        self._make_pt("small")  # 只放 small.pt
        self.assertFalse(self._cached("base"), "base 应检查 base.pt，不能被 small.pt 误导")
        self._make_pt("base")   # 再放 base.pt
        self.assertTrue(self._cached("base"))

    def test_unknown_size_is_false(self):
        """无官方 hash 的 size 必须保守返回 False。"""
        self._make_hf_complete("mystery")
        self._make_pt("mystery")
        self.assertFalse(start.asr_model_cached(
            "mystery", cache_dir=self.cache, whisper_cache_dir=self.whisper))

    def test_backward_compat_only_cache_dir(self):
        """旧调用只传 cache_dir 不报 TypeError（向后兼容）。"""
        # 无 whisper_cache_dir 时会去真实默认目录找 .pt，此处仅验证不抛异常。
        result = start.asr_model_cached("small", cache_dir=self.cache)
        self.assertIsInstance(result, bool)

    def test_hf_hub_cache_dir_respects_env(self):
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.cache / "custom")}, clear=False):
            self.assertEqual(start.hf_hub_cache_dir(), self.cache / "custom")
        with mock.patch.dict(os.environ,
                             {"HF_HOME": str(self.cache / "home"), "HF_HUB_CACHE": ""},
                             clear=False):
            self.assertEqual(start.hf_hub_cache_dir(), self.cache / "home" / "hub")

    def test_default_whisper_cache_dir_respects_xdg(self):
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.cache / "xdg")}, clear=False):
            self.assertEqual(start.default_whisper_cache_dir(), self.cache / "xdg" / "whisper")
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": ""}, clear=False):
            self.assertEqual(start.default_whisper_cache_dir(), Path.home() / ".cache" / "whisper")


class TestSha256Matches(unittest.TestCase):
    """纯函数 sha256_matches 的正确/损坏/缺失/异常边界。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_correct_hash_is_true(self):
        p = self.dir / "ok.pt"
        p.write_bytes(b"content")
        self.assertTrue(start.sha256_matches(p, hashlib.sha256(b"content").hexdigest()))

    def test_wrong_hash_is_false(self):
        p = self.dir / "bad.pt"
        p.write_bytes(b"content")
        self.assertFalse(start.sha256_matches(p, "0" * 64))

    def test_missing_file_is_false(self):
        self.assertFalse(start.sha256_matches(self.dir / "missing.pt", "a" * 64))

    def test_empty_expected_is_false(self):
        p = self.dir / "ok.pt"
        p.write_bytes(b"content")
        self.assertFalse(start.sha256_matches(p, ""))

    def test_read_error_does_not_raise(self):
        p = self.dir / "ok.pt"
        p.write_bytes(b"content")
        with mock.patch("builtins.open", side_effect=OSError("boom")):
            self.assertFalse(start.sha256_matches(p, "a" * 64))

    def test_hash_is_case_insensitive(self):
        p = self.dir / "ok.pt"
        p.write_bytes(b"content")
        digest = hashlib.sha256(b"content").hexdigest().upper()
        self.assertTrue(start.sha256_matches(p, digest))


class TestSubtitleWaitTimeout(unittest.TestCase):
    """首次下载放宽等待：asr_cached=False → max(wait,240)，True → wait。"""

    def test_cached_uses_wait(self):
        self.assertEqual(start.subtitle_wait_timeout(120, True), 120)
        self.assertEqual(start.subtitle_wait_timeout(30, True), 30)

    def test_uncached_widens_to_240(self):
        self.assertEqual(start.subtitle_wait_timeout(120, False), 240)
        self.assertEqual(start.subtitle_wait_timeout(30, False), 240)

    def test_uncached_keeps_larger_wait(self):
        self.assertEqual(start.subtitle_wait_timeout(300, False), 300)

    def test_custom_min(self):
        self.assertEqual(start.subtitle_wait_timeout(30, False, first_download_min=90), 90)


class TestHintsAndHeartbeat(unittest.TestCase):
    def test_first_download_hint_content(self):
        hint = start.ASR_FIRST_DOWNLOAD_HINT
        self.assertIn("134 MB", hint)
        self.assertIn("Ctrl+C", hint)
        self.assertIn("缓存", hint)

    def test_heartbeat_stops_immediately_when_pre_set(self):
        stop = threading.Event()
        stop.set()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            start.heartbeat(stop, "[wait] 心跳", interval=0.01)
        self.assertEqual(buf.getvalue(), "", "预置停止信号时不应打印、更不能无限循环")

    def test_heartbeat_prints_then_stops(self):
        stop = threading.Event()
        buf = io.StringIO()

        def stopper():
            time.sleep(0.08)
            stop.set()

        t = threading.Thread(target=stopper)
        with contextlib.redirect_stdout(buf):
            t.start()
            start.heartbeat(stop, "[wait] 心跳", interval=0.01)
            t.join(timeout=2)
        self.assertIn("[wait] 心跳", buf.getvalue(), "心跳应至少打印一次")
        self.assertTrue(stop.is_set())

    def test_heartbeat_accepts_callable_message(self):
        stop = threading.Event()
        buf = io.StringIO()
        tracker = start.StageTracker()
        tracker.advance(start.STAGE_LOADING)

        def stopper():
            time.sleep(0.06)
            stop.set()

        t = threading.Thread(target=stopper)
        with contextlib.redirect_stdout(buf):
            t.start()
            start.heartbeat(
                stop,
                lambda: start.STAGE_HEARTBEAT_MESSAGES[tracker.get()],
                interval=0.01,
            )
            t.join(timeout=2)
        self.assertIn("预热", buf.getvalue())


class TestReshapeAndStageTracker(unittest.TestCase):
    def test_reshape_suppresses_cublas_warmup_and_traceback_once(self):
        state: dict = {}
        lines = [
            "ERROR Model warmup failed: Library cublas64_12.dll is not found",
            "Traceback (most recent call last):",
            '  File "foo.py", line 10, in bar',
            "RuntimeError: cublas missing",
            "INFO Engine ready: faster-whisper/small",
        ]
        out = [item for line in lines for item in start.reshape_line(line, state)]
        self.assertEqual(out, [
            start.CUBLAS_WARMUP_FRIENDLY,
            "INFO Engine ready: faster-whisper/small",
        ])
        # Second occurrence is suppressed without re-printing friendly note.
        self.assertEqual(
            start.reshape_line(
                "ERROR Model warmup failed: Library cublas64_12.dll is not found",
                state,
            ),
            [],
        )

    def test_reshape_preserves_other_errors(self):
        state: dict = {}
        line = "ERROR Out of memory on CUDA"
        self.assertEqual(start.reshape_line(line, state), [line])

    def test_stage_tracker_is_monotonic(self):
        tracker = start.StageTracker()
        self.assertEqual(tracker.get(), start.STAGE_START)
        tracker.advance(start.stage_for_line("SimulStreaming will use CPU"))
        self.assertEqual(tracker.get(), start.STAGE_LOADING)
        tracker.advance(start.STAGE_START)
        self.assertEqual(tracker.get(), start.STAGE_LOADING)
        tracker.advance(start.stage_for_line("Application startup complete"))
        self.assertEqual(tracker.get(), start.STAGE_READY)

    def test_resolve_ports_respects_env(self):
        self.assertEqual(
            start.resolve_ports({
                "MT_URL": "http://127.0.0.1:9090/v1/chat/completions",
                "PORT": "8123",
            }),
            (9090, 8123),
        )
        self.assertEqual(start.resolve_ports({}), (start.MT_PORT, start.SUB_PORT))

    def test_apply_asr_cache_env_sets_offline_only_when_cached(self):
        env1 = {"ASR_MODEL": "small"}
        start.apply_asr_cache_env(env1, True)
        self.assertEqual(env1.get("HF_HUB_OFFLINE"), "1")

        env2 = {"ASR_MODEL": "small"}
        start.apply_asr_cache_env(env2, False)
        self.assertNotIn("HF_HUB_OFFLINE", env2)

        env3 = {"ASR_MODEL": "small", "HF_HUB_OFFLINE": "0"}
        start.apply_asr_cache_env(env3, True)
        self.assertEqual(env3.get("HF_HUB_OFFLINE"), "0")

    def test_hf_repo_dir_name_handles_turbo_and_standard_models(self):
        self.assertEqual(
            start._hf_repo_dir_name("large-v3-turbo"),
            "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo",
        )
        self.assertEqual(
            start._hf_repo_dir_name("small"),
            "models--Systran--faster-whisper-small",
        )
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp)
            snap = hub / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo" / "snapshots" / "rev1"
            snap.mkdir(parents=True)
            complete_hf_snapshot(snap)
            (snap / "model.bin").write_bytes(b"turbo")
            self.assertTrue(start._hf_model_cached("large-v3-turbo", cache_dir=hub))

    def test_no_proxy_health_get_ignores_broken_proxy(self):
        fake_resp = mock.MagicMock()
        fake_resp.status = 200
        fake_resp.__enter__.return_value = fake_resp
        with mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:1"}, clear=False), \
             mock.patch.object(start._NO_PROXY_OPENER, "open", return_value=fake_resp) as open_fn:
            self.assertTrue(start._get("http://127.0.0.1:8080/health"))
        open_fn.assert_called_once()

    def test_prepare_service_ports_fallbacks_when_excluded_by_os(self):
        env = {
            "MT_URL": "http://127.0.0.1:8080/v1/chat/completions",
            "PORT": "8000",
        }
        # 8080 unbindable (WinError 10013 excluded port range), 8000 bindable, 18080 bindable
        def fake_bindable(port: int, host: str = "127.0.0.1") -> bool:
            return port != 8080

        with mock.patch.object(start, "_port_listening", return_value=False), \
             mock.patch.object(start, "_port_bindable", side_effect=fake_bindable):
            mt_port, sub_port = start.prepare_service_ports(
                env, "127.0.0.1", need_mt=True, need_sub=True, replace=True,
            )
        self.assertEqual(mt_port, 18080)
        self.assertEqual(sub_port, 8000)
        self.assertEqual(env["MT_URL"], "http://127.0.0.1:18080/v1/chat/completions")
        self.assertEqual(env["PORT"], "8000")

    def test_find_free_bindable_port_avoids_conflicts(self):
        with mock.patch.object(
            start, "_port_bindable", side_effect=lambda p, host="127.0.0.1": p not in (8000, 18000)
        ):
            picked = start.find_free_bindable_port(8000, fallback_start=18000, avoid={18001})
        self.assertEqual(picked, 18002)

    def test_llama_model_launch_args_uses_basename_and_parent_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            cn_dir = Path(tmp) / "小工具" / "实时字幕" / "models"
            cn_dir.mkdir(parents=True)
            gguf = cn_dir / "Hy-MT3-1.8B-Q4_K_M.gguf"
            gguf.write_bytes(b"gguf")
            arg, cwd = start.llama_model_launch_args(gguf)
            self.assertEqual(arg, "Hy-MT3-1.8B-Q4_K_M.gguf")
            self.assertEqual(cwd, cn_dir.resolve())

    def test_effective_display_rec_reflects_configured_asr_model(self):
        rec = {"tier": "1.8b", "model_file": "Hy-MT3-1.8B-Q4_K_M.gguf", "ngl": 99, "asr_model": "small", "note": ""}
        shown = start.effective_display_rec(rec, {"ASR_MODEL": "large-v3-turbo"})
        self.assertIn("large-v3-turbo", shown["asr_model"])
        self.assertEqual(rec["asr_model"], "small")

    def test_resolve_refine_launch_builtin_port_and_graceful_fallback(self):
        from core.hardware import Hardware
        hw = Hardware(ram_gb=32.0, gpu_name="RTX 4060", vram_gb=8.0, cpu_cores=16, platform="win32")
        self.assertEqual(start.refine_gpu_layers(hw, "1.8b", "3b"), 99)
        self.assertEqual(start.refine_gpu_layers(hw, "7b", "1.5b"), 0)

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            ref_gguf = mdir / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
            ref_gguf.write_bytes(b"qwen")
            srv_exe = mdir / "llama-server.exe"
            srv_exe.write_bytes(b"exe")
            env = {"ASR_REFINE": "1", "REFINE_TIER": "1.5b"}
            with mock.patch.object(start, "find_refine_gguf", return_value=ref_gguf), \
                 mock.patch.object(start, "_port_bindable", side_effect=lambda p, h="127.0.0.1": p != 8081):
                spec = start.resolve_refine_launch(
                    env, hw, mt_port=8080, sub_port=8000, mt_tier="1.8b", explicit_server=str(srv_exe)
                )
            self.assertIsNotNone(spec)
            bin_path, gguf_path, ref_port, ngl = spec
            self.assertEqual(bin_path, str(srv_exe))
            self.assertEqual(gguf_path, str(ref_gguf))
            self.assertEqual(ref_port, 18081)
            self.assertEqual(ngl, 99)
            self.assertEqual(env["REFINE_URL"], "http://127.0.0.1:18081/v1/chat/completions")

            # 缺失模型时应温和回退为直译（ASR_REFINE=0），不阻塞字幕主程序
            env_miss = {"ASR_REFINE": "1", "REFINE_TIER": "3b"}
            with mock.patch.object(start, "find_refine_gguf", return_value=None):
                spec_miss = start.resolve_refine_launch(
                    env_miss, hw, mt_port=8080, sub_port=8000, mt_tier="1.8b", explicit_server=str(srv_exe)
                )
            self.assertIsNone(spec_miss)
            self.assertEqual(env_miss["ASR_REFINE"], "0")

    def test_managed_pids_record_and_cleanup_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            pfile = Path(tmp) / ".running_pids.json"
            processes = {
                999991: ("original", "python.exe"),
                999992: ("original", "llama-server.exe"),
            }
            with mock.patch.object(start, "_process_identity", side_effect=processes.get, create=True), \
                 mock.patch.object(start, "_kill_pid_tree") as m_kill, \
                 mock.patch.object(start.time, "sleep"):
                start.record_managed_pids([os.getpid(), *processes], pid_file=pfile)
                self.assertTrue(pfile.is_file())
                processes[999992] = ("new instance", "llama-server.exe")
                self.assertEqual(start.cleanup_stale_managed_pids(pid_file=pfile), 1)
                m_kill.assert_called_once_with(999991)
            self.assertFalse(pfile.exists())

    def test_old_pid_file_cannot_identify_a_process_to_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            pfile = Path(tmp) / ".running_pids.json"
            pfile.write_text('{"pids":[999991]}', encoding="utf-8")
            with mock.patch.object(start, "_kill_pid_tree") as kill, mock.patch.object(start.time, "sleep"):
                self.assertEqual(start.cleanup_stale_managed_pids(pid_file=pfile), 0)
            kill.assert_not_called()

    def test_prepare_service_ports_auto_fallbacks_when_ports_occupied_by_other_apps(self):
        env = {
            "MT_URL": "http://127.0.0.1:8080/v1/chat/completions",
            "PORT": "8000",
        }
        with mock.patch.object(start, "_port_listening", side_effect=lambda p, h="127.0.0.1": p in (8080, 8000)), \
             mock.patch.object(start, "_port_bindable", side_effect=lambda p, h="127.0.0.1": p not in (8080, 8000)), \
             mock.patch.object(start, "_stop_listeners_on_ports", return_value=[]) as m_stop:
            mt_port, sub_port = start.prepare_service_ports(
                env, "127.0.0.1", need_mt=True, need_sub=True, replace=True,
            )
        m_stop.assert_called_once()
        self.assertEqual(mt_port, 18080)
        self.assertEqual(sub_port, 18000)
        self.assertEqual(env["MT_URL"], "http://127.0.0.1:18080/v1/chat/completions")
        self.assertEqual(env["PORT"], "18000")

        # replace=False 且端口仍被占用时同样自动改用空闲端口，而不是报错退出
        env2 = {"MT_URL": "http://127.0.0.1:8080/v1/chat/completions", "PORT": "8000"}
        with mock.patch.object(start, "_port_listening", side_effect=lambda p, h="127.0.0.1": p in (8080, 8000)), \
             mock.patch.object(start, "_port_bindable", side_effect=lambda p, h="127.0.0.1": p not in (8080, 8000)), \
             mock.patch.object(start, "_stop_listeners_on_ports") as m_stop2:
            mt2, sub2 = start.prepare_service_ports(env2, "127.0.0.1", need_mt=True, need_sub=True, replace=False)
        m_stop2.assert_not_called()
        self.assertEqual(mt2, 18080)
        self.assertEqual(sub2, 18000)

    def test_is_own_service_pid_distinguishes_app_vs_third_party(self):
        with mock.patch.object(start, "_process_cmdline", return_value="python.exe -u 03_server.py"):
            self.assertTrue(start._is_own_service_pid(101))
        with mock.patch.object(start, "_process_cmdline", return_value="llama-server.exe -m Hy-MT3-1.8B.gguf -ctk q8_0 --jinja"):
            self.assertTrue(start._is_own_service_pid(102))
        with mock.patch.object(start, "_process_cmdline", return_value="node.exe vite --port 8000"):
            self.assertFalse(start._is_own_service_pid(103))
        with mock.patch.object(start, "_process_cmdline", return_value=""):
            self.assertFalse(start._is_own_service_pid(104))


if __name__ == "__main__":
    unittest.main()
