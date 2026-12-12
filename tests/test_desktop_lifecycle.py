"""Desktop controls without launching a window or touching physical devices."""
import os
import queue
import unittest
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

from core import portable
from desktop_app import DesktopApp, window_layout


class DesktopLifecycle(unittest.TestCase):
    def test_small_laptop_minimum_never_exceeds_screen(self):
        for w, h, dpi in [(1366, 768, 144), (1280, 720, 192), (1024, 600, 96), (3840, 2160, 192)]:
            width, height, min_w, min_h = window_layout(w, h, dpi)
            self.assertLessEqual(min_w, width)
            self.assertLessEqual(min_h, height)
            self.assertLess(width, w)
            self.assertLess(height, h)

    def test_moved_portable_bundle_uses_its_own_cache_and_models(self):
        current = Path("moved").resolve()
        old = {"install_dir": "old", "data_dir": "old", "portable_mode": True,
               "asr_model": "small", "asr_refine": True, "refine_tier": "1.5b"}
        with mock.patch.object(portable, "load_portable_config", return_value=old), \
                mock.patch.object(Path, "is_file", return_value=True):
            cfg = portable.detect_existing_installation(current)
        app = SimpleNamespace(install_dir=Path(cfg["install_dir"]), data_dir=Path(cfg["data_dir"]),
                              existing_cfg=cfg)
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": "old", "MODELS_DIR": "old", "EXPORT_DIR": "old"}):
            env = DesktopApp._service_env(app)
        self.assertEqual(Path(env["MODELS_DIR"]), current / "models")
        self.assertEqual(Path(env["HF_HUB_CACHE"]), current / "models/.cache/huggingface/hub")
        self.assertEqual(Path(env["EXPORT_DIR"]), current / "exports")
        self.assertEqual(env["ASR_MODEL"], "small")
        self.assertEqual(env["REFINE_MODEL"], "qwen2.5-1.5b-instruct")
        self.assertEqual(env["ASR_REFINE"], "1")

    def test_restart_ignores_outdated_process_events(self):
        app = DesktopApp.__new__(DesktopApp)
        app.root, app._ui_queue = mock.Mock(), queue.Queue()
        app._server_proc, app._agent_proc = object(), object()
        app._sub_port = "8001"
        app._service_ready = False
        for event in ("srv_port", "srv_ready", "srv_settings", "srv_exit", "agent_started", "agent_exit"):
            app._ui_queue.put((event, (object(), 1234)))
        app._drain_ui_queue()
        self.assertEqual(app._sub_port, "8001")
        self.assertFalse(app._service_ready)
        self.assertIsNotNone(app._server_proc)
        self.assertIsNotNone(app._agent_proc)

    def test_direct_start_respects_current_view_and_saved_choice(self):
        app = DesktopApp.__new__(DesktopApp)
        app._probe_seq = 3
        app._start_server, app.var_skip_confirm = mock.Mock(), mock.Mock()
        app.var_skip_confirm.get.return_value = True
        app._active_view = "setup"
        app._start_if_current(3)
        app._active_view = "launcher"
        app._start_if_current(2)
        app.var_skip_confirm.get.return_value = False
        app._start_if_current(3)
        app._start_server.assert_not_called()
        app.var_skip_confirm.get.return_value = True
        app._start_if_current(3)
        app._start_server.assert_called_once()

    def test_direct_start_skips_second_probe_and_labels_audio_modes(self):
        with mock.patch.object(portable, "detect", side_effect=AssertionError):
            self.assertEqual(portable.resolve_quality_preset(
                "balanced", explicit_asr="small", explicit_tier="1.8b"), ("small", "1.8b"))
        labels = dict(portable.AUDIO_SOURCE_CHOICES)
        for key, scene in (("agent_mix", "客户端会议"), ("mic", "现场会议"), ("mix", "网页会议")):
            self.assertIn(scene, labels[key])

    def test_viewing_or_saving_unchanged_settings_keeps_meeting(self):
        app = DesktopApp.__new__(DesktopApp)
        app._paused_view, app._server_proc = mock.Mock(), mock.Mock()
        app._initial_setup = ("inst", "data", False, {"asr": "small"})
        app._setup_snapshot = mock.Mock(return_value=app._initial_setup)
        app._back_to_launcher, app._run_setup_worker = mock.Mock(), mock.Mock()
        app._start_or_save_setup()
        app._back_to_launcher.assert_called_once()
        app._run_setup_worker.assert_not_called()

    def test_apply_waits_for_audio_and_resumes_once(self):
        app = DesktopApp.__new__(DesktopApp)
        app._ui_queue, app.root = queue.Queue(), mock.Mock()
        app._busy = app._quit_after_audio = app._agent_stopping = False
        app._active_view = "setup"
        app._server_proc, app._agent_proc = mock.Mock(), mock.Mock()
        agent = app._agent_proc
        agent.poll.return_value = None
        for name in ("btn_start_srv", "btn_stop_srv", "btn_audio", "btn_install", "btn_repair",
                     "lbl_srv_hint", "var_install_dir", "var_portable", "_selected_preferences"):
            setattr(app, name, mock.Mock())
        with mock.patch("desktop_app.terminate_process_tree") as terminate, \
                mock.patch("desktop_app.messagebox.askokcancel", side_effect=[False, True]):
            app._run_setup_worker(force_full=False)
            agent.stdin.close.assert_not_called()
            app._run_setup_worker(force_full=False)
            agent.stdin.close.assert_called_once()
            terminate.assert_not_called()
            app._run_setup_worker = mock.Mock()
            app._ui_queue.put(("agent_exit", (agent, 0)))
            app._drain_ui_queue()
            terminate.assert_called_once()
            app._run_setup_worker.assert_called_once_with(force_full=False)
            self.assertFalse(app._stop_after_audio)
            self.assertIsNone(app._apply_after_stop)

    def test_stop_waits_for_agent_before_closing_server(self):
        app = DesktopApp.__new__(DesktopApp)
        app.root, app._ui_queue = mock.Mock(), queue.Queue()
        app._server_proc, app._agent_proc = mock.Mock(), mock.Mock()
        server, agent = app._server_proc, app._agent_proc
        agent.poll.return_value = None
        app._active_view = "launcher"
        app._agent_stopping = app._quit_after_audio = False
        app._apply_after_stop = None
        for name in ("btn_start_srv", "btn_stop_srv", "btn_audio", "btn_config",
                     "lbl_srv_hint", "lbl_srv_dot", "source_box"):
            setattr(app, name, mock.Mock())
        with mock.patch("desktop_app.terminate_process_tree") as terminate:
            app._stop_server()
            agent.stdin.close.assert_called_once()
            terminate.assert_not_called()
            app._ui_queue.put(("agent_exit", (agent, 0)))
            app._drain_ui_queue()
            terminate.assert_called_once_with(server)
        self.assertIsNone(app._agent_proc)
        self.assertIsNone(app._server_proc)
