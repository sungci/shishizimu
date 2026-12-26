"""Privacy, accounting, isolation, and fail-open guarantees for the latency build."""
import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import latency


class LatencyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir="build")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(os.environ, CAPTION_DIAG_DIR=str(self.root))
        env.start()
        self.addCleanup(env.stop)

    def test_audio_is_per_lane_and_in_service_is_not_waiting(self):
        trace = latency.LatencyTrace("engine", session=17)
        trace.add_audio("received", 16000)
        trace.add_audio("dequeued", 6400)
        trace.add_audio("decoded", 3200)
        first = trace.snapshot()
        self.assertEqual(first["waiting_ms"], 600)
        self.assertEqual(first["pending_ms"], 800)
        self.assertEqual(first["peak_pending_ms"], 1000)
        self.assertEqual(first["session"], 17)
        trace.add_audio("dequeued", 9600)
        trace.add_audio("decoded", 12800)
        last = trace.snapshot()
        self.assertEqual(last["pending_ms"], 0)
        self.assertEqual(last["peak_pending_ms"], 800)
        self.assertEqual(last["totals_ms"]["received"], 1000)

    def test_slowest_decode_pairs_wall_thread_and_process_clocks(self):
        trace = latency.LatencyTrace("engine")
        with patch.object(latency.time, "monotonic_ns", side_effect=[0, 40_000_000, 50_000_000, 240_000_000]), \
                patch.object(latency.time, "thread_time_ns", side_effect=[0, 42_000_000, 43_000_000, 68_000_000]), \
                patch.object(latency.time, "process_time_ns", side_effect=[0, 40_000_000, 50_000_000, 109_000_000]):
            for key in ("asr_decode_mic", "asr_decode_system"):
                with trace.span(key):
                    pass
        row = trace.snapshot()
        # Windows CPU clocks may differ by a scheduler tick; negative deltas clamp to zero.
        self.assertEqual(row["asr_slowest_ms"], dict(wall=190, caller_cpu=25, other_cpu=34, gap=165))
        self.assertEqual(row["timings_ms"]["asr_call_gap"], dict(n=2, avg=82.5, max=165))
        self.assertEqual(row["timings_ms"]["asr_call_other_cpu"], dict(n=2, avg=17, max=34))
        with trace.span("speaker_assign"):
            pass
        self.assertNotIn("asr_slowest_ms", trace.snapshot())

    def test_optional_cpu_counters_cannot_break_decode(self):
        trace = latency.LatencyTrace("engine")
        with patch.object(latency.time, "process_time_ns", side_effect=OSError()), \
                patch.object(latency.time, "thread_time_ns", side_effect=OSError()):
            with trace.span("asr_decode_mono"):
                pass
        row = trace.snapshot()
        self.assertEqual(set(row["asr_slowest_ms"]), {"wall"})
        self.assertEqual(set(row["timings_ms"]), {"asr_decode_mono"})
        self.assertIsNone(latency._clock_ns("absent_platform_clock"))

    def test_background_samples_are_filtered_and_per_session(self):
        from unittest.mock import Mock
        scheduler = Mock()
        scheduler.metrics.return_value = {}
        scheduler.processor_types.return_value = {0: "p", 1: "e"}
        with patch("core.latency_hardware.HardwareSampler") as sampler:
            sampler.return_value.sample.return_value = dict(cpu_p_load_pct=25, cpu_e_load_pct=98,
                                                           unknown=5, cpu_load_pct=float("nan"))
            with latency.LatencyTrace("engine", scheduler=scheduler):
                pass
        sampler.assert_called_once_with({0: "p", 1: "e"})
        row = json.loads((self.root / "latency-engine.jsonl").read_text().splitlines()[-1])
        self.assertNotIn("unknown", row)
        self.assertNotIn("cpu_load_pct", row)
        self.assertEqual((row["cpu_p_load_pct"], row["cpu_e_load_pct"]), (25, 98))

    def test_active_and_completed_timings_are_separate(self):
        trace = latency.LatencyTrace("engine")
        with trace.span("mt_preview"):
            self.assertIn("mt_preview", trace.snapshot()["busy_ms"])
        snap = trace.snapshot()
        self.assertEqual(snap["timings_ms"]["mt_preview"]["n"], 1)
        self.assertFalse(snap["busy_ms"])
        self.assertFalse(trace.snapshot()["timings_ms"])

    def test_capture_final_flush_and_no_untrusted_text(self):
        with latency.LatencyTrace("capture") as trace:
            trace.add_audio("captured", 8000)
            trace.add_audio("sent", 6400)
            trace.observe("capture_send", 2.5)
            trace.observe("capture_send", 0.5)
            trace.observe("capture_send", float("nan"))
            trace.observe("secret", 3)
            trace.gauge("queue", "secret")
            trace.gauge("secret", 5)
            trace.add_audio("secret", 14)
            with trace.span("secret"):
                self.assertNotIn("secret", str(trace.snapshot()["busy_ms"]))
            trace.observe("capture_send", 2.5)
            trace.observe("capture_send", 0.5)
        content = (self.root / "latency-capture.jsonl").read_text()
        self.assertNotIn("secret", content)
        row = json.loads(content.splitlines()[-1])
        self.assertTrue(row["final"])
        self.assertEqual(row["pending_ms"], 100)
        self.assertEqual(row["timings_ms"]["capture_send"], {"n": 2, "avg": 1.5, "max": 2.5})

    def test_disabled_and_unwritable_directory_do_not_break_capture(self):
        with patch.dict(os.environ, CAPTION_DIAG_DIR=""):
            with latency.LatencyTrace("capture") as trace:
                self.assertFalse(trace)
                with trace.span("capture_send"):
                    trace.add_audio("sent", 100)
        self.assertFalse(list(self.root.iterdir()))
        blocker = self.root / "file"
        blocker.touch()
        with patch.dict(os.environ, CAPTION_DIAG_DIR=str(blocker)):
            with latency.LatencyTrace("capture") as trace:
                trace.observe("capture_send", 23)
        self.assertTrue(blocker.is_file())

    def test_bounded_files(self):
        with patch.object(latency.LatencyTrace, "limit", 512):
            for _ in range(4):
                with latency.LatencyTrace("capture") as trace:
                    trace.add_audio("captured", 500)
        self.assertEqual({p.name for p in self.root.iterdir()},
                         {"latency-capture.jsonl", "latency-capture.previous.jsonl"})

    def test_context_is_task_local_and_restored_on_error(self):
        async def child(n):
            with latency.LatencyTrace("capture", session=n) as trace:
                await asyncio.sleep(0)
                self.assertIs(latency.current(), trace)
                with self.assertRaisesRegex(ValueError, "original"):
                    with trace.span("capture_send"):
                        raise ValueError("original")
            self.assertFalse(latency.current())
        async def run():
            await asyncio.gather(child(1), child(2))
        asyncio.run(run())

    def test_server_translation_is_separated_by_phase_and_content_is_private(self):
        from tests.test_server_app import _load_server_module
        from unittest.mock import AsyncMock
        with patch.dict(os.environ, MT_STREAMREVISE="1", LIVE_JOURNAL_FILE=str(self.root / "live.jsonl")):
            server = _load_server_module()
        server._mt_client = object()
        server.TARGET_LANG_FULL = "双语互译"

        async def run():
            with patch.object(server, "_mt_completion", AsyncMock(return_value="译文保密")):
                with latency.LatencyTrace("engine", session=23) as trace:
                    self.assertEqual(await server.translate_one("Never log this sentence.", stream=True,
                                                               previous=""), "译文保密")
                    # Confirmed X-ASR rows use a streaming response for the independent final, too.
                    self.assertEqual(await server._render_clause("Never log this sentence.", "双语互译",
                                                                server._get_glossary_snapshot()), "译文保密")
                    result = trace.snapshot()
            return result

        result = asyncio.run(run())
        self.assertNotIn("Never log", str(result))
        self.assertNotIn("译文", str(result))
        timings = result["timings_ms"]
        self.assertEqual(timings["mt_wait"]["n"], 2)
        self.assertEqual(timings["mt_preview"]["n"], 1)
        self.assertEqual(timings["mt_final"]["n"], 1)

    def test_stream_service_and_output_delays_dont_store_chunks(self):
        from tests.test_server_app import _load_server_module
        from contextlib import asynccontextmanager
        from types import SimpleNamespace
        with patch.dict(os.environ, LIVE_JOURNAL_FILE=str(self.root / "live.jsonl")):
            srv = _load_server_module()

        async def pieces():
            yield 'data: {"choices":[{"delta":{"role":"assistant"}}]}'
            for text in ("private", "stream"):
                yield 'data: ' + json.dumps({"choices": [{"delta": {"content": text}}]})
            yield 'data: [DONE]'

        @asynccontextmanager
        async def stream(*args, **kwargs):
            yield SimpleNamespace(status_code=200, headers={}, raise_for_status=lambda: None,
                                  aiter_lines=pieces)

        async def run():
            srv._mt_client = SimpleNamespace(stream=stream)
            with latency.LatencyTrace("capture") as trace:
                text = await srv._mt_completion({"stream": True}, None)
                self.assertEqual(text, "privatestream")
                return trace.snapshot()

        row = asyncio.run(run())
        self.assertNotIn("private", str(row))
        for key in ("mt_headers", "mt_first_text", "mt_output"):
            self.assertEqual(row["timings_ms"][key]["n"], 1)
        self.assertEqual(row["timings_ms"]["mt_fragment_gap"]["n"], 1)
