"""Launcher integration without sockets, real models, audio or process creation."""
import contextlib
import io
import json
import os
import sys
import threading
import unittest
from unittest import mock

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))
import start


class TestParallelStartup(unittest.TestCase):
    def patch(self, obj, attr, **kwargs):
        return self.enterContext(mock.patch.object(obj, attr, **kwargs))

    def setUp(self):
        self.out = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.out))
        self.enterContext(mock.patch.dict(os.environ, {}, clear=True))
        self.patch(start, "load_env", return_value=0)
        self.patch(start, "prepend_bin_to_path")
        self.patch(start, "detect").return_value.recommend.return_value = {"tier": "1.8b"}
        self.patch(start, "describe", return_value="test")
        self.patch(start, "find_gguf", return_value="fixture.gguf")
        self.patch(start, "find_llama_server", return_value="llama-server")
        self.probe = self.patch(start, "probe_layers", return_value=99)
        self.check = self.patch(start.xasr, "ready", return_value=True)
        self.repair = self.patch(start.xasr, "ensure")
        self.ports = self.patch(start, "prepare_service_ports", return_value=(18080, 18000))
        self.patch(start, "is_windows", return_value=False)
        self.record = self.patch(start, "record_managed_pids")
        self.pidfile = self.patch(start, "managed_pids_file").return_value
        self.check_url = self.patch(start, "_get", return_value=True)
        self.children = []
        self.spawn = self.patch(start.subprocess, "Popen", side_effect=self.child)
        # Only the final foreground monitor sleeps. The probes use Event.wait().
        self.patch(start.time, "sleep", side_effect=KeyboardInterrupt)

    def child(self, cmd, **kwargs):
        proc = mock.Mock(stdout=[], pid=3000 + len(self.children))
        proc.poll.return_value = None
        proc.cmd, proc.env = cmd, kwargs["env"].copy()
        self.children.append(proc)
        return proc

    def launch(self, *opts):
        with mock.patch.object(sys, "argv", ["start.py", *opts]):
            start.main()

    def stages(self):
        rows = [json.loads(line.removeprefix("[startup] "))
                for line in self.out.getvalue().splitlines() if line.startswith("[startup] ")]
        self.assertTrue(all(isinstance(row["elapsed_ms"], int) and row["elapsed_ms"] >= 0
                            for row in rows))
        return [row["stage"].removeprefix("launcher_") for row in rows]

    def test_checks_and_health_probes_overlap_before_double_ready(self):
        checks = threading.Barrier(3, timeout=5)
        real_configure = start.configure_mt_model

        def validate(env, gguf):
            checks.wait()
            real_configure(env, gguf)

        self.patch(start, "configure_mt_model", side_effect=validate)
        self.probe.side_effect = lambda *_: (checks.wait(), 99)[1]
        self.check.side_effect = lambda *a, **kw: (checks.wait(), True)[1]
        probes = threading.Barrier(2, timeout=5)

        def health(url, timeout):
            self.assertEqual(len(self.children), 2)
            self.assertNotIn("=== READY ===", self.out.getvalue())
            probes.wait()
            return True

        self.check_url.side_effect = health
        self.launch()
        self.assertEqual({call.args[0] for call in self.check_url.call_args_list},
                         {"http://127.0.0.1:18080/health", "http://127.0.0.1:18000/health"})
        self.assertTrue(self.check.call_args.kwargs["verify"])
        self.repair.assert_not_called()
        self.assertEqual(self.record.call_args.args[0], [os.getpid(), 3000, 3001])
        self.assertEqual(self.children[1].env["MT_ACCELERATION"], "Vulkan")
        self.assertIn("[wait] subtitle service on :18000", self.out.getvalue())
        self.assertEqual(self.out.getvalue().count("=== READY ==="), 1)
        stages = self.stages()
        self.assertEqual(stages[-1], "ready")
        self.assertEqual(set(stages[-3:-1]), {"mt_ready", "sub_ready"})
        for child in self.children:
            child.terminate.assert_called_once()
            child.wait.assert_called_once()
        self.pidfile.unlink.assert_called_once()

    def test_fallback_rebuilds_only_own_batch_with_accurate_environment(self):
        def health(url, proc, timeout, stop):
            return proc.pid != 3000

        self.patch(start, "wait_health", side_effect=health)
        self.launch()
        self.assertEqual([p.env["MT_ACCELERATION"] for p in self.children],
                         ["Vulkan", "Vulkan", "CPU", "CPU"])
        cmd = self.children[2].cmd
        self.assertEqual(cmd[cmd.index("-ngl") + 1], "0")
        self.assertEqual(self.record.call_args.args[0], [os.getpid(), 3002, 3003])
        for child in self.children:
            child.terminate.assert_called_once()
            child.wait.assert_called_once()
        self.assertEqual(self.stages().count("fallback"), 1)
        self.assertEqual(self.out.getvalue().count("=== READY ==="), 1)

    def test_subtitle_failure_cancels_mt_and_never_advertises_ready(self):
        cancelled = threading.Event()

        def health(url, proc, timeout, stop):
            if proc.pid == 3000:
                if stop.wait(3):
                    cancelled.set()
            return False

        self.patch(start, "wait_health", side_effect=health)
        with self.assertRaises(SystemExit) as exc:
            self.launch()
        self.assertEqual(exc.exception.code, 4)
        self.assertTrue(cancelled.is_set())
        self.assertNotIn("=== READY ===", self.out.getvalue())
        self.assertEqual(len(self.children), 2)
        for child in self.children:
            child.terminate.assert_called_once()
        self.pidfile.unlink.assert_called_once()

    def test_cpu_failure_has_no_retry(self):
        self.probe.return_value = 0
        self.patch(start, "wait_health", side_effect=lambda url, *a: ":18000/" in url)
        with self.assertRaises(SystemExit) as exc:
            self.launch()
        self.assertEqual(exc.exception.code, 3)
        self.assertNotIn("ready", self.stages())
        self.assertEqual(len(self.children), 2)

    def test_spawn_error_cleans_up_first_process(self):
        mt = mock.Mock(stdout=[], pid=3000)
        mt.poll.return_value = None
        self.spawn.side_effect = [mt, OSError("failed")]
        with self.assertRaises(OSError):
            self.launch()
        mt.terminate.assert_called_once()
        mt.wait.assert_called_once()
        self.pidfile.unlink.assert_called_once()

    def test_subtitle_only_repairs_missing_asr_and_does_not_probe_gpu(self):
        self.check.return_value = False
        self.launch("--no-mt")
        self.repair.assert_called_once()
        self.probe.assert_not_called()
        self.assertEqual(len(self.children), 1)
        self.assertIn("03_server.py", self.children[0].cmd)
        self.assertIn("=== READY ===", self.out.getvalue())

    def test_mt_only_has_no_asr_dependency(self):
        self.launch("--only-mt")
        self.check.assert_not_called()
        self.repair.assert_not_called()
        self.assertEqual(len(self.children), 1)
        self.assertIn("=== MT ONLY READY ===", self.out.getvalue())
        self.assertNotIn("=== READY ===", self.out.getvalue())

    def test_invalid_mt_never_triggers_asr_download_or_starts_services(self):
        self.check.return_value = False
        self.patch(start, "configure_mt_model", side_effect=SystemExit(2))
        with self.assertRaises(SystemExit):
            self.launch()
        self.repair.assert_not_called()
        self.spawn.assert_not_called()

    def test_replace_reclaims_vram_before_device_probe(self):
        order = []
        self.patch(start, "cleanup_stale_managed_pids", side_effect=lambda: order.append("cleanup"))
        self.probe.side_effect = lambda *_: (order.append("probe"), 99)[1]
        self.launch("--replace")
        self.assertEqual(order, ["cleanup", "probe"])

    def test_dead_ready_sibling_is_detected_before_ready_banner(self):
        def health(url, proc, timeout, stop):
            if proc.pid == 3000:
                self.children[1].poll.return_value = 9
            return True

        self.patch(start, "wait_health", side_effect=health)
        with self.assertRaises(SystemExit) as exc:
            self.launch()
        self.assertEqual(exc.exception.code, 4)
        self.assertNotIn("=== READY ===", self.out.getvalue())


if __name__ == "__main__":
    unittest.main()
