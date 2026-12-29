"""Startup diagnostics, preloaded audio hand-off and cancellation. No real devices."""
import io
import json
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import audio_agent
import desktop_app
from core.audio_diag import STARTUP_IDS
from core.web_host import AppError
from tests.test_desktop_lifecycle import DesktopFixture


class StandbyAgent(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(audio_agent, "ensure_deps"))
        self.ws = self.enterContext(mock.patch.object(audio_agent, "websockets"))
        self.enterContext(mock.patch("builtins.print"))
        self.devices = self.enterContext(mock.patch.object(audio_agent, "build_recorders"))

    def test_parent_eof_and_untrusted_input_cannot_enable_devices(self):
        args = SimpleNamespace(url="unchanged")
        self.assertFalse(audio_agent._await_capture(args, io.BytesIO(b"")))
        for command in (b"\n", b"START 0\n", b"START 65536\n", b"START 8080", b"START evil\n"):
            with self.assertRaises(SystemExit):
                audio_agent._await_capture(args, io.BytesIO(command))
        self.assertEqual(args.url, "unchanged")
        self.devices.assert_not_called()
        self.ws.connect.assert_not_called()

    def test_only_loopback_port_is_accepted_without_opening_devices(self):
        args = SimpleNamespace(url="ws://untrusted.example")
        self.assertTrue(audio_agent._await_capture(args, io.BytesIO(b"START 18007\n")))
        self.assertEqual(args.url, "ws://127.0.0.1:18007/asr?mode=full")
        self.devices.assert_not_called()
        self.ws.connect.assert_not_called()

    def test_unmanaged_and_list_devices_flags_refused(self):
        for managed, listing in [(False, False), (True, True)]:
            args = SimpleNamespace(prewarm=True, managed=managed, list_devices=listing)
            with mock.patch.object(audio_agent, "parse_args", return_value=args), self.assertRaises(SystemExit):
                audio_agent.main()
        self.devices.assert_not_called()


class PrewarmLifecycle(DesktopFixture):
    def setUp(self):
        super().setUp()
        self.cfg["audio_source"] = "agent_mix"
        self.app32 = self.running_app()
        self.app32._diag = mock.Mock()
        self.request.return_value = (200, b'{"sessions":0}', "")
        self.enterContext(mock.patch.object(desktop_app, "is_windows", return_value=True))
        self.enterContext(mock.patch.object(self.app32, "_resolve_target_python", return_value="python"))
        self.enterContext(mock.patch.object(threading, "Timer"))
        self.enterContext(mock.patch.object(threading, "Thread"))
        self.warm = self.spawn.return_value
        self.warm.poll.return_value = None
        self.warm.stdout = iter([b"=== AUDIO PREPARED ===\n"])
        self.warm.wait.return_value = 0

    def prepare(self, ready=True):
        app = self.app32
        app._prepare_audio()
        slot = app._prepared
        self.assertIsNotNone(slot)
        self.assertIn("--prewarm", self.spawn.call_args.args[0])
        if ready:
            app._watch_prepared(slot)
        self.assertIsNone(app._agent_proc)
        self.assertEqual(app.state()["audio"], "idle")
        self.warm.stdin.write.assert_not_called()
        return slot

    def test_no_standby_for_web_mic_or_closing(self):
        app = self.app32
        for source in ("mic", "mix"):
            app.form["audio_source"] = source
            app._prepare_audio()
        app.form["audio_source"] = "agent_mix"
        app._closing = True
        app._prepare_audio()
        self.spawn.assert_not_called()

    def test_one_prepared_child_only_handed_off_after_idle_check(self):
        app = self.app32
        slot = self.prepare()
        app._prepare_audio()
        self.request.return_value = (200, b'{"sessions":1}', "")
        with self.assertRaises(AppError):
            app.command("audio/start", {})
        self.warm.stdin.write.assert_not_called()
        self.request.return_value = (200, b'{"sessions":0}', "")
        app._sub_port = 18009
        app.command("audio/start", {})
        self.assertEqual(app.state()["audio"], "starting")
        self.warm.stdin.write.assert_called_once_with(b"START 18009\n")
        self.warm.stdin.flush.assert_called_once()
        self.spawn.assert_called_once()
        self.assertIs(app._agent_proc, self.warm)
        self.assertIsNone(app._prepared)
        app._expire_prepared(slot)
        self.warm.stdin.close.assert_not_called()

    def test_early_claim_keeps_one_reader_and_can_cancel_before_devices(self):
        app = self.app32
        slot = self.prepare(ready=False)
        app.command("audio/start", {})
        self.warm.stdin.write.assert_not_called()
        app._audio_state = "stopping"
        app._watch_prepared(slot)
        self.assertTrue(app._audio_finished.is_set())
        self.assertTrue(app._audio_result)
        self.assertIsNone(app._agent_proc)
        self.warm.stdin.write.assert_not_called()

    def test_early_start_sends_only_when_ready(self):
        app = self.app32
        slot = self.prepare(ready=False)
        app.command("audio/start", {})
        self.warm.stdin.write.assert_not_called()
        with mock.patch.object(app, "_read_agent") as read:
            app._watch_prepared(slot)
        read.assert_called_once_with(self.warm, app._audio_finished)
        self.warm.stdin.write.assert_called_once_with(b"START 18002\n")
        self.spawn.assert_called_once()

    def test_failed_import_after_claim_retries_on_demand_once(self):
        app = self.app32
        slot = self.prepare(ready=False)
        app.command("audio/start", {})
        old_finished = app._audio_finished
        self.warm.stdout = iter([])
        cold = self.spawn.return_value = mock.Mock()
        app._watch_prepared(slot)
        self.assertTrue(old_finished.is_set())
        self.assertIs(app._agent_proc, cold)
        self.assertNotIn("--prewarm", self.spawn.call_args.args[0])
        self.assertEqual(self.spawn.call_count, 2)

    def test_env_change_restarts_cold(self):
        app = self.app32
        self.prepare()
        self.cfg["denoise"] = False
        self.app32.existing_cfg["denoise"] = False
        cold = self.spawn.return_value = mock.Mock()
        app.command("audio/start", {})
        self.assertIs(app._agent_proc, cold)
        self.warm.stdin.write.assert_not_called()
        self.warm.stdin.close.assert_called_once()
        self.assertNotIn("--prewarm", self.spawn.call_args.args[0])

    def test_prepared_process_aged_out_before_start(self):
        app = self.app32
        slot = self.prepare()
        app._expire_prepared(slot)
        self.assertIsNone(app._prepared)
        self.warm.stdin.close.assert_called_once()
        self.warm.stdin.write.assert_not_called()

    def test_close_releases_standby_while_importing(self):
        app = self.app32
        self.prepare(ready=False)
        app.close()
        self.assertIsNone(app._prepared)
        self.warm.stdin.close.assert_called_once()
        self.warm.stdin.write.assert_not_called()

    def test_diagnostics_drop_raw_payload_and_invalid_types(self):
        app = self.app32
        for stage, ms in [("audio_active", 1), ("server_unknown", 1), ([], 3), ("server_asr", False),
                          ("server_asr", -1), ("launcher_ready", 1000000000), ("server_asr", "secret")]:
            app._child_startup("[startup] " + json.dumps({"stage": stage, "elapsed_ms": ms}))
        app._child_startup("[startup] not-json")
        app._diag.assert_not_called()
        app._child_startup('[asr] [startup] {"stage":"server_asr","elapsed_ms":5,"detail":"secret"}')
        app._diag.assert_called_once_with("startup", stage_id=STARTUP_IDS["server_asr"],
                                          elapsed_ms=mock.ANY, stage_ms=5)
        self.assertNotIn("secret", str(app._diag.mock_calls))

    def test_asr_before_mt_does_not_regress_message_and_waits_for_ready(self):
        app = self.app32
        app._phase = "starting"
        proc = app._server_proc

        def lines():
            yield b"[wait] subtitle service on :18009"
            yield b'[startup] {"stage":"launcher_sub_ready","elapsed_ms":10}'
            yield b"[ok]   MT engine ready"
            self.assertEqual(app.state()["phase"], "starting")
            self.assertNotIn("识别", app.state()["message"])
            yield b"=== READY ==="
            self.assertEqual(app.state()["phase"], "ready")
            self.assertEqual(app.state()["port"], 18009)

        proc.stdout = lines()
        app._read_server(proc, {})
        self.assertIsNone(app._prepared)
        self.warm.stdin.close.assert_called_once()
