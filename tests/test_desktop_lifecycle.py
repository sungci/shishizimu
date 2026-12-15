"""Exercise the local controller and its HTTP surface without launching a UI or hardware."""
import http.client
import json
import os
import threading
import unittest
from pathlib import Path
from unittest import mock

from tests._bootstrap import ROOT

import desktop_app
from core import portable, web_setup
from core.web_host import AppError, WebHost
from desktop_app import DesktopApp


class DesktopFixture(unittest.TestCase):
    def setUp(self):
        self.base = ROOT / "测试目录" / "移动后的字幕"
        self.cfg = dict(install_dir=str(self.base), data_dir=str(self.base), portable_mode=True,
                        tier="1.8b", asr_model="x-asr-160", audio_source="mic")
        self.load = self.enterContext(mock.patch.object(desktop_app, "load_portable_config", return_value=self.cfg))
        self.quick = self.enterContext(mock.patch.object(portable, "quick_check_installation", return_value=(True, [])))
        self.enterContext(mock.patch.object(web_setup, "_env_settings", return_value={}))
        self.enterContext(mock.patch.object(desktop_app, "read_env_dict", return_value={}))
        self.apply = self.enterContext(mock.patch.object(web_setup, "apply"))
        self.spawn = self.enterContext(mock.patch.object(desktop_app.subprocess, "Popen"))
        self.terminate = self.enterContext(mock.patch.object(desktop_app, "terminate_process_tree"))
        self.enterContext(mock.patch.object(desktop_app, "terminate_active_setup_procs"))
        self.request = self.enterContext(mock.patch.object(desktop_app, "local_request"))

    def app(self, **kwargs):
        return DesktopApp(initial_dir=self.base, **kwargs)

    def running_app(self):
        app = self.app()
        app._phase, app._sub_port, app._server_proc = "ready", 18002, mock.Mock()
        return app


class DesktopLifecycle(DesktopFixture):
    def test_browse_uses_native_picker_without_running_exe_or_creating_target(self):
        target = ROOT / "build" / "未创建的测试位置"
        app = self.app()
        picker = mock.Mock()
        tk = mock.Mock()
        picker.askdirectory.return_value = str(self.base)
        tk.filedialog = picker
        with mock.patch.dict("sys.modules", {"tkinter": tk, "tkinter.filedialog": picker}), \
                mock.patch.object(Path, "mkdir", side_effect=AssertionError):
            self.assertEqual(app.command("pick", {"path": str(target)}), {"path": str(self.base)})
            picker.askdirectory.assert_called_once()
            tk.Tk.return_value.destroy.assert_called_once()
            self.spawn.assert_not_called()

    def test_first_run_incomplete_install_and_forced_setup_do_not_launch(self):
        for cfg, ready, force in ((None, False, False), (self.cfg, False, False), (self.cfg, True, True)):
            with self.subTest(ready=ready, force=force):
                self.load.return_value = cfg
                self.quick.return_value = (ready, [] if ready else ["语音模型"])
                app = self.app(force_setup=force)
                state = app.command("connect", {})
                self.assertEqual(state["phase"], "setup")
                self.assertEqual(state["configured"], ready)
                self.assertFalse(state["auto_start"])
                if cfg and not ready:
                    self.assertIn("语音模型", state["message"])
        self.spawn.assert_not_called()
        self.apply.assert_not_called()

    def test_direct_start_once_per_controller_with_local_origin_and_saved_models(self):
        with mock.patch.object(portable, "detect", side_effect=AssertionError), \
                mock.patch.object(DesktopApp, "_resolve_target_python", return_value="python"), \
                mock.patch.object(DesktopApp, "_service_env", return_value={}), \
                mock.patch.object(threading, "Thread"):
            app = self.app()
            app.origin = "http://127.0.0.1:17861"
            first = app.command("connect", {})
            self.assertTrue(first["auto_start"])
            self.assertEqual(first["phase"], "starting")
            self.assertEqual(first["form"]["audio_source"], "mic")
            self.assertFalse(app.command("connect", {})["auto_start"])
        self.spawn.assert_called_once()
        args = self.spawn.call_args.args[0]
        self.assertEqual(args[args.index("--tier") + 1], "1.8b")
        env = self.spawn.call_args.kwargs["env"]
        self.assertEqual(env["HOST"], "127.0.0.1")
        self.assertEqual(env["SHISHIZIMU_WEB_ORIGIN"], app.origin)
        self.quick.assert_called_once()
        self.apply.assert_not_called()

    def test_saved_model_pair_skips_second_probe_and_sources_have_scene_labels(self):
        with mock.patch.object(portable, "detect", side_effect=AssertionError):
            self.assertEqual(portable.resolve_quality_preset(
                "balanced", explicit_asr="x-asr-160", explicit_tier="1.8b"), ("x-asr-160", "1.8b"))
        labels = dict(portable.AUDIO_SOURCE_CHOICES)
        for key, scene in (("agent_mix", "客户端会议"), ("mic", "现场会议"), ("mix", "网页会议")):
            self.assertIn(scene, labels[key])

    def test_live_decoding_follows_saved_preset_without_touching_user_files(self):
        for quality in ("fast", "balanced", "accurate"):
            self.cfg["quality_preset"] = quality
            with self.subTest(quality=quality), mock.patch.dict(os.environ, {}, clear=True):
                env = self.app()._service_env()
                self.assertEqual(env["FAST_LIVE"], "1" if quality == "fast" else "0")
                self.assertEqual(env["ASR_MODEL"], "x-asr-160")

    def test_moved_portable_bundle_uses_its_own_cache_and_models(self):
        self.cfg.update(install_dir="old", data_dir="old", asr_refine=True, refine_tier="1.5b")
        app = self.app()
        stale = dict.fromkeys(("HF_HOME", "HF_HUB_CACHE", "MODELS_DIR", "EXPORT_DIR", "LIVE_JOURNAL_FILE"), "old")
        with mock.patch.dict(os.environ, stale, clear=True):
            env = app._service_env()
        self.assertEqual(Path(env["LIVE_JOURNAL_FILE"]), self.base / "exports" / ".live_session.jsonl")
        for key, folder in (("SHISHIZIMU_HOME", "."), ("MODELS_DIR", "models"), ("EXPORT_DIR", "exports"),
                            ("HF_HOME", "models/.cache/huggingface"), ("HF_HUB_CACHE", "models/.cache/huggingface/hub")):
            self.assertEqual(Path(env[key]), self.base / folder)
        self.assertEqual(env["ASR_MODEL"], "x-asr-160")
        self.assertFalse(env.get("REFINE_URL"))
        self.assertEqual(env["ASR_REFINE"], "0")

    def test_unchanged_settings_keep_the_running_meeting_and_do_not_write(self):
        app = self.running_app()
        app._agent_proc, app._audio_state = mock.Mock(), "recording"
        before = app.state()
        with mock.patch.object(app, "_start_service") as start, mock.patch.object(Path, "write_text") as write:
            self.assertEqual(app.command("apply", before["form"]), before)
            start.assert_not_called()
            write.assert_not_called()
        app._agent_proc.stdin.close.assert_not_called()
        self.apply.assert_not_called()
        self.terminate.assert_not_called()

    def test_changes_and_exit_are_blocked_until_all_audio_sessions_stop(self):
        app = self.running_app()
        changed = dict(app.form, denoise=not app.form["denoise"])
        self.request.return_value = (200, b'{"sessions":1}', "")
        for agent in (mock.Mock(), None):
            app._agent_proc = agent
            for action in ("apply", "repair", "exit", "audio/start"):
                with self.subTest(action=action, managed=agent is not None), self.assertRaises(AppError):
                    app.command(action, changed)
        self.assertFalse(app._closing)
        self.apply.assert_not_called()
        self.spawn.assert_not_called()
        self.terminate.assert_not_called()

    def test_first_install_saves_then_rechecks_before_starting(self):
        self.load.return_value = None
        for ready in (True, False):
            with self.subTest(ready=ready):
                app = self.app()
                form = app.command("connect", {})["form"]
                self.apply.return_value = {**form, "tier": "1.8b", "asr_model": "x-asr-160"}
                self.quick.return_value = (ready, [] if ready else ["语音模型"])
                with mock.patch.object(app, "_start_service") as start:
                    app.command("apply", form)
                    app._worker.join(timeout=3)
                    self.assertFalse(app._worker.is_alive())
                    self.assertEqual(start.call_count, int(ready))
                state = app.state()
                self.assertEqual(state["configured"], ready)
                self.assertEqual(state["revision"], 1)
                if not ready:
                    self.assertEqual(state["phase"], "failed")
                    self.assertIn("语音模型", state["message"])

    def test_publishes_actual_service_port_only_on_ready_and_clears_it_on_exit(self):
        app = self.app()
        app._phase = "starting"
        app._server_proc = proc = mock.Mock()

        def output():
            yield b"=== READY ===\n"
            self.assertEqual(app.state()["phase"], "starting")
            yield b"[wait] subtitle service on :18007 ...\n"
            self.assertEqual(app.state()["port"], 0)
            yield b"=== READY ===\n"
            self.assertEqual(app.state()["phase"], "ready")
            self.assertEqual(app.state()["port"], 18007)

        proc.stdout = output()
        app._read_server(proc, {})
        self.assertEqual(app.state()["phase"], "failed")
        self.assertEqual(app.state()["port"], 0)
        with self.assertRaises(AppError):
            app.forward("GET", "/health")
        self.request.assert_not_called()

    def test_restart_ignores_outdated_ready_recording_and_exit_events(self):
        app = self.running_app()
        app._audio_state, app._agent_proc = "starting", mock.Mock()
        server, agent = app._server_proc, app._agent_proc
        before = app.state()
        old = mock.Mock()
        old.stdout = [b"[wait] subtitle service on :18007 ...", b"=== READY ==="]
        app._read_server(old, {})
        old.stdout = ["[采集] source=system".encode(), b'=== AUDIO INPUTS === {"system":"active"}',
                      b"=== AUDIO DRAINED ==="]
        old.wait.return_value = 0
        finished = threading.Event()
        app._read_agent(old, finished)
        self.assertTrue(finished.is_set())
        self.assertEqual(app.state(), before)
        self.assertIs(app._server_proc, server)
        self.assertIs(app._agent_proc, agent)
        agent.stdin.close.assert_not_called()

    def test_audio_inputs_are_scoped_to_the_current_capture_and_only_expose_known_values(self):
        app = self.running_app()
        self.assertEqual(app.state()["audio_inputs"], {})
        app._audio_state, app._agent_proc = "starting", mock.Mock()
        proc = app._agent_proc

        def output():
            yield "[采集] source=mix".encode()
            yield b'=== AUDIO INPUTS === {"system":"active","mic":"quiet"}'
            expected = {"system": "active", "mic": "quiet"}
            self.assertEqual(app.state()["audio_inputs"], expected)
            app.state()["audio_inputs"].clear()
            for invalid in (b"{", b"[]", b'{"mic":"other"}', b'{"mic":[]}',
                            b'{"system":"active","text":"private"}', b'{}'):
                yield b"=== AUDIO INPUTS === " + invalid
                self.assertEqual(app.state()["audio_inputs"], expected)
                self.assertNotIn("private", str(app.state()))
            yield b'=== AUDIO INPUTS === {"system":"recovering","mic":"active"}'
            self.assertIn("恢复", app.state()["audio_message"])
            yield b'=== AUDIO INPUTS === {"system":"unavailable","mic":"active"}'
            self.assertEqual(app.state()["audio"], "recording")
            self.assertIn("电脑声音", app.state()["audio_message"])
            yield b'=== AUDIO INPUTS === {"system":"quiet","mic":"active"}'
            self.assertEqual(app.state()["audio_message"], "")
            yield b"=== AUDIO DRAINED ==="

        proc.stdout, proc.wait.return_value = output(), 0
        app._read_agent(proc, app._audio_finished)
        self.assertEqual(app.state()["audio"], "idle")
        self.assertEqual(app.state()["audio_inputs"], {})
        self.spawn.assert_not_called()

    def test_fault_log_records_real_exit_before_retry_without_raw_output(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            self.base = Path(temp)
            self.cfg.update(data_dir=temp, install_dir=temp)
            app = self.running_app()
            logs = Path(temp) / "logs"
            self.assertEqual(Path(app._service_env()["CAPTION_DIAG_DIR"]), logs)
            proc = app._agent_proc = mock.Mock()
            app._audio_state = "recording"
            proc.stdout = [b"=== AUDIO DEVICES === " + b"a"*64, b"secret device and transcript"]
            proc.wait.return_value = 0xC0000005
            self.request.return_value = (200, b'{"sessions":0}', "")
            with mock.patch.object(app, "_start_agent_if_needed"):
                app._read_agent(proc, app._audio_finished)
            raw = (logs/"controller.jsonl").read_text("utf8")
            self.assertNotIn("secret", raw)
            self.assertNotIn("aaaa", raw)
            rows = [json.loads(line) for line in raw.splitlines()]
            self.assertEqual(rows[0]["exit_code"], 0xC0000005)
            self.assertEqual([r["event"] for r in rows][:2], ["process_exit", "retry_start"])

    def test_stopped_heartbeats_release_only_our_stalled_recorder(self):
        app = self.running_app()
        old = mock.Mock()
        proc = app._agent_proc = mock.Mock()
        app._audio_state = "recording"
        app._last_input_report = 10
        finished = mock.Mock()
        with mock.patch.object(desktop_app.time, "monotonic", return_value=60):
            for candidate in (old, proc):
                finished.wait.side_effect = [False, True]
                app._monitor_agent(candidate, finished)
        old.terminate.assert_not_called()
        proc.terminate.assert_called_once()
        app._server_proc.terminate.assert_not_called()

    def test_crash_retries_only_current_recording_on_original_inputs_once(self):
        for state, allow, count in (("recording", True, 1), ("stopping", True, 0),
                                    ("recording", False, 0), ("starting", True, 0)):
            with self.subTest(state=state, allow=allow):
                app = self.running_app()
                proc = mock.Mock()
                app._audio_state, app._agent_proc = state, proc
                fingerprint = "a" * 64
                proc.stdout = [("=== AUDIO DEVICES === " + fingerprint).encode()]
                proc.wait.return_value = 0 if not allow else 0xC0000005
                self.request.return_value = (200, b'{"sessions":0}', "")
                with mock.patch.object(app, "_start_agent_if_needed") as start:
                    if allow:
                        app._read_agent(proc, app._audio_finished)
                    else:
                        app._read_agent(proc, app._audio_finished, retry=False)
                    self.assertEqual(start.call_count, count)
                    if count:
                        start.assert_called_once_with(resume=fingerprint)
                    self.assertNotIn(fingerprint, str(app.state()))

    def test_clean_socket_exit_without_final_ack_retries_after_old_slot_is_free(self):
        app = self.running_app()
        proc = app._agent_proc = mock.Mock()
        app._audio_state = "recording"
        proc.stdout = [("=== AUDIO DEVICES === " + "b" * 64).encode()]
        proc.wait.return_value = 0
        self.request.side_effect = [(200, b'{"sessions":1}', ""), (200, b'{"sessions":0}', "")]
        with mock.patch.object(app, "_start_agent_if_needed") as start:
            app._read_agent(proc, app._audio_finished)
            start.assert_called_once_with(resume="b"*64)
        self.assertEqual(self.request.call_count, 2)

    def test_retry_waits_for_previous_session_and_respects_user_stop(self):
        app = self.running_app()
        proc = app._agent_proc = mock.Mock()
        app._audio_state = "recording"
        proc.stdout = [("=== AUDIO DEVICES === " + "a" * 64).encode()]
        proc.wait.return_value = 1
        def stopping(*args, **kwargs):
            app._audio_state = "stopping"
            return 200, b'{"sessions":0}', ""
        self.request.side_effect = stopping
        app._read_agent(proc, app._audio_finished)
        self.request.assert_called_once()
        self.spawn.assert_not_called()
        self.assertEqual(app._audio_state, "error")

    def test_capture_failure_after_drain_is_visible_and_does_not_restart(self):
        app = self.running_app()
        app._audio_state, app._agent_proc = "recording", mock.Mock()
        proc = app._agent_proc
        proc.stdout = [b'=== AUDIO INPUTS === {"system":"unavailable","mic":"unavailable"}',
                       b"=== AUDIO DRAINED ==="]
        proc.wait.return_value = 1
        app._read_agent(proc, app._audio_finished)
        self.assertEqual(app.state()["audio"], "error")
        self.assertIn("设备", app.state()["audio_message"])
        self.assertEqual(app.state()["audio_inputs"], {})
        self.spawn.assert_not_called()

    def managed_audio(self, lines, code):
        app = self.running_app()
        app._audio_state, app._agent_proc = "recording", mock.Mock()
        proc = app._agent_proc
        proc.stdout, proc.wait.return_value = [s.encode() for s in lines], code
        finished = app._audio_finished = mock.Mock()

        def finish(_timeout):
            proc.stdin.close.assert_called_once()
            self.assertEqual(app.state()["audio"], "stopping")
            self.terminate.assert_not_called()
            app._read_agent(proc, finished)
            finished.set.assert_called_once()
            return True

        finished.wait.side_effect = finish
        return app

    def test_managed_stop_requires_drain_and_preserves_untranslated_warning(self):
        warning = "[警告] 仍有 2 句没有译文，原文已保留。"
        app = self.managed_audio(['=== AUDIO INPUTS === {"mic":"active"}', "=== AUDIO DRAINED ===", warning], 0)
        app._audio_inputs = {"mic": "recovering"}
        result = app.command("audio/stop", {})
        self.assertEqual(result["audio"], "idle")
        self.assertEqual(result["audio_inputs"], {})
        self.assertIn("2 句", result["audio_message"])
        self.assertIsNone(app._agent_proc)
        self.assertEqual(result["phase"], "ready")

    def test_disconnect_without_drain_or_failed_exit_never_confirms_a_switch(self):
        for lines, code in (([], 0), (["=== AUDIO DRAINED ==="], 1)):
            with self.subTest(lines=lines, code=code):
                app = self.managed_audio(lines, code)
                for _ in range(2):
                    with self.assertRaises(AppError):
                        app.command("audio/stop", {})
                self.assertEqual(app.state()["audio"], "error")
                self.assertTrue(app.state()["audio_message"])
                self.spawn.assert_not_called()

    def test_drain_timeout_keeps_pending_agent_and_blocks_another_capture(self):
        app = self.managed_audio([], 0)
        app._audio_finished.wait.side_effect = None
        app._audio_finished.wait.return_value = False
        with self.assertRaises(AppError):
            app.command("audio/stop", {})
        self.assertEqual(app.state()["audio"], "stopping")
        with self.assertRaises(AppError):
            app.command("audio/start", {})
        self.spawn.assert_not_called()
        self.terminate.assert_not_called()

    def test_close_waits_for_managed_audio_before_closing_service(self):
        app = self.managed_audio(["=== AUDIO DRAINED ==="], 0)
        server = app._server_proc
        app.close()
        app._audio_finished.wait.assert_called_once()
        self.terminate.assert_called_once_with(server)
        self.assertIsNone(app._agent_proc)
        self.assertIsNone(app._server_proc)

    def test_apply_after_audio_drains_stops_old_service_once_before_saving(self):
        app = self.managed_audio(["=== AUDIO DRAINED ==="], 0)
        server = app._server_proc
        changed = dict(app.form, denoise=not app.form["denoise"])
        self.request.return_value = (200, b'{"sessions":0}', "")
        self.apply.return_value = dict(self.cfg, **changed)
        history = mock.Mock()
        history.attach_mock(self.terminate, "stop")
        history.attach_mock(self.apply, "save")
        with mock.patch.object(app, "_start_service") as start:
            history.attach_mock(start, "start")
            app.command("audio/stop", {})
            app.command("apply", changed)
            app._worker.join(timeout=3)
            self.assertFalse(app._worker.is_alive())
        self.assertEqual([call[0] for call in history.mock_calls], ["stop", "save", "start"])
        self.terminate.assert_called_once_with(server)
        self.assertEqual(app.state()["form"], changed)


class LocalWebHost(DesktopFixture):
    def setUp(self):
        super().setUp()
        self.controller = self.running_app()
        self.host = WebHost(self.controller)
        self.addCleanup(self.host.server_close)
        thread = threading.Thread(target=self.host.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(self.host.shutdown)
        self.addCleanup(self.host.ending.set)
        code, self.page, headers = self.exchange("GET", "/subtitle")
        self.assertEqual(code, 200)
        self.cookie = headers["Set-Cookie"]
        self.cookie_name = f"ssz_web_{self.host.server_port}"
        self.headers = {"Cookie": self.cookie.split(";", 1)[0], "Origin": self.host.origin}

    def exchange(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.host.server_port, timeout=3)
        try:
            conn.request(method, path, body, headers or {})
            response = conn.getresponse()
            return response.status, response.read(), response.headers
        finally:
            conn.close()

    def test_another_trial_cannot_take_over_the_active_controller_address(self):
        with self.assertRaises(OSError):
            with WebHost(self.running_app(), self.host.server_port):
                pass

    def test_page_bootstraps_session_and_state_contains_no_session_value(self):
        self.assertIn(b'name="caption-host"', self.page)
        self.assertEqual(self.cookie.partition("=")[0], self.cookie_name)
        self.assertTrue("HttpOnly" in self.cookie and "SameSite=Strict" in self.cookie)
        # Browsers share a loopback cookie jar across every port on the same address.
        cookies = "ssz_web_1=other; " + self.headers["Cookie"] + "; ssz_web=legacy"
        code, body, headers = self.exchange("GET", "/app/state", headers={"Cookie": cookies})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["port"], 18002)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertFalse(self.host.session.encode() in body or self.host.session.encode() in self.page)
        code, body, _ = self.exchange("GET", "/app/id")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body), {"app": self.controller.identity})

    def test_missing_cookie_wrong_origin_or_host_cannot_reach_controls_or_engine(self):
        cookie_only = {"Cookie": self.headers["Cookie"]}
        for method, path in (("GET", "/app/state"), ("GET", "/health"), ("POST", "/app/connect"),
                             ("POST", "/config")):
            invalid = [{"Origin": self.host.origin}, dict(self.headers, Cookie=self.cookie_name + "=expired"),
                       dict(self.headers, Host="other.invalid"), dict(self.headers, Origin="http://other.invalid"),
                       {**self.headers, "Sec-Fetch-Site": "cross-site"}]
            if method == "POST":
                invalid.append(cookie_only)
            for index, headers in enumerate(invalid):
                with self.subTest(path=path, case=index):
                    self.assertEqual(self.exchange(method, path, headers=headers)[0], 403)
        self.assertFalse(self.controller._activated)
        self.request.assert_not_called()

    def test_post_only_local_commands_validate_body_before_acting(self):
        for body, expected in ((b"[]", 400), (b"{", 400), (b"x" * 65537, 413)):
            self.assertEqual(self.exchange("POST", "/app/connect", body, self.headers)[0], expected)
        self.assertFalse(self.controller._activated)
        code, body, _ = self.exchange("POST", "/app/connect", b"{}", self.headers)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["phase"], "ready")
        self.assertTrue(self.controller._activated)

    def test_unconfirmed_audio_stop_reaches_the_window_as_an_error(self):
        self.controller._audio_state = "error"
        self.controller._audio_message = "未收到末句确认"
        code, body, _ = self.exchange("POST", "/app/audio/stop", b"{}", self.headers)
        self.assertEqual(code, 409)
        self.assertIn("末句", json.loads(body)["error"])
        self.spawn.assert_not_called()

    def test_proxy_forwards_only_allowed_methods_and_keeps_engine_cookie_private(self):
        for method, path in (("GET", "/config"), ("POST", "/health"), ("GET", "/private"),
                             ("POST", "/app/unknown")):
            self.assertEqual(self.exchange(method, path, headers=self.headers)[0], 404)
        self.request.assert_not_called()
        self.request.side_effect = [(200, b'{"sessions":0}', ""), (200, b"", "engine=synthetic"),
                                    (409, b'{"ok":false}', ""), (200, b'{"ok":true}', "")]
        code, body, _ = self.exchange("GET", "/health", headers=self.headers)
        self.assertEqual((code, json.loads(body)), (200, {"sessions": 0}))
        payload = b'{"asr_lang":"en"}'
        for expected in (409, 200):
            code, body, headers = self.exchange("POST", "/config", payload, self.headers)
            self.assertEqual(code, expected)
            self.assertEqual(json.loads(body), {"ok": expected == 200})
            self.assertIsNone(headers.get("Set-Cookie"))
        self.assertEqual(self.request.call_count, 4)
        self.assertEqual(self.request.call_args_list[1], mock.call(18002, "GET", "/subtitle"))
        for call in self.request.call_args_list[2:]:
            self.assertEqual(call.args, (18002, "POST", "/config", payload))
            self.assertTrue(call.kwargs["cookie"] == "engine=synthetic")

    def test_authorized_poll_keeps_app_alive_during_presence_interruption(self):
        self.host.deadline = 0
        self.assertEqual(self.exchange("GET", "/app/state", headers=self.headers)[0], 200)
        self.assertFalse(self.host.should_close())
        self.host.deadline = 0
        self.assertEqual(self.exchange("GET", "/app/state")[0], 403)
        self.assertTrue(self.host.should_close())

    def test_disconnected_window_can_expire_only_when_not_installing(self):
        self.host.deadline = 0
        self.controller._phase = "installing"
        self.assertFalse(self.host.should_close())
        self.controller._phase = "ready"
        self.host.clients = 1
        self.assertFalse(self.host.should_close())
        self.host.clients = 0
        self.assertTrue(self.host.should_close())


if __name__ == "__main__":
    unittest.main()
