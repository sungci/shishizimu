"""Deterministic PCM timing checks. Never open devices or load a speech model."""
import asyncio
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from tests._bootstrap import ROOT  # noqa: F401
import audio_agent as agent
from core.latency import LatencyTrace
from core.online_asr import DualProcessor, OnlineProcessor


class _Trace:
    def __init__(self):
        self.calls = []
        self.spans = Counter()
        self.active = set()
        self.wait = []

    @contextmanager
    def span(self, key):
        self.active.add(key)
        try:
            yield
        finally:
            self.active.remove(key)
            self.spans[key] += 1

    def add_audio(self, key, samples):
        self.calls.append((key, samples))

    def observe(self, key, elapsed):
        self.wait.append((key, elapsed))


class CaptureTiming(unittest.IsolatedAsyncioTestCase):
    async def test_each_device_is_timed_and_stereo_counts_only_once(self):
        trace = _Trace()
        stop = asyncio.Event()
        args = SimpleNamespace(rate=16000, frames=32, managed=False, stereo=True)
        recorders = []

        def read(label, n):
            self.assertIn("capture_read_" + label, trace.active)
            self.assertIn("capture_read_total", trace.active)
            return np.zeros(n, dtype=np.float32)

        for label, n in (("system", 31), ("mic", 28)):
            track = agent._Input(None, args, label)
            track.last_signal = float("-inf")
            track.recorder = Mock()
            track.recorder.record.side_effect = lambda numframes, k=label, size=n: read(k, size)
            recorders.append((label, track, 1.))

        async def send(payload):
            self.assertIn("capture_send", trace.active)
            self.assertEqual(trace.calls, [("captured", 31)])
            self.assertEqual(len(payload), 4 * 31)
            stop.set()

        ws = SimpleNamespace(send=send, closed=False)
        with patch.object(agent, "np", np):
            ok = await asyncio.wait_for(agent._send_audio(
                ws, args, recorders, stop, asyncio.Event(), trace=trace), 2)
        self.assertTrue(ok)
        self.assertEqual(trace.calls, [("captured", 31), ("sent", 31)])
        self.assertEqual(trace.spans, {"capture_read_system": 1, "capture_read_mic": 1,
                                      "capture_read_total": 1, "capture_send": 1})

    async def test_pacer_counts_only_successful_packets_and_flushes_the_tail(self):
        trace = _Trace()
        ws = SimpleNamespace(send=AsyncMock())
        args = SimpleNamespace(rate=16000, managed=False, stereo=False)
        pacer = agent._DesktopPacer(ws, args, trace=trace)
        pacer.slow = True
        with patch.object(agent, "monotonic", return_value=1.125):
            await pacer.send(bytes(1024), 1.0)
            await pacer.send(bytes(512), 1.032)
            self.assertEqual(trace.calls, [])
            await pacer.flush()
        ws.send.assert_awaited_once_with(bytes(1536))
        self.assertEqual(trace.calls, [("sent", 768)])
        self.assertEqual(trace.wait, [("pacer_wait", 125.)])
        self.assertEqual(trace.spans["capture_send"], 1)
        pacer.slow = False
        ws.send.side_effect = OSError("private")
        with self.assertRaises(OSError):
            await pacer.send(bytes(128), agent.monotonic())
        self.assertEqual(trace.calls, [("sent", 768)])
        self.assertEqual(trace.spans["capture_send"], 2)


class DecoderTiming(unittest.IsolatedAsyncioTestCase):
    async def test_only_decoder_steps_are_timed_and_final_padding_counts_no_audio(self):
        trace = _Trace()
        rec = Mock()
        system, mic = Mock(), Mock()
        rec.create_stream.side_effect = [system, mic]
        # Three real pairs followed by EOS. Multiple steps per packet and idle polls.
        system.steps = iter([0, 2, 0, 1])
        mic.steps = iter([0, 0, 1, 0])
        for stream in (system, mic):
            stream.accept_waveform.side_effect = (
                lambda rate, data, lane=stream: setattr(lane, "remaining", next(lane.steps)))
        rec.is_ready.side_effect = lambda lane: lane.remaining > 0

        def decode(lane):
            key = "asr_decode_system" if lane is system else "asr_decode_mic"
            self.assertEqual(trace.active, {"asr_thread", key})
            lane.remaining -= 1

        rec.decode_stream.side_effect = decode
        rec.get_result.return_value = "private"
        processor = DualProcessor(rec)
        processor.latency = trace
        for samples in (512, 256, 31, 0):
            await processor.process_audio((bytes(samples * 2), bytes(samples * 2)))
        frames = await processor.create_tasks()
        async for _ in frames:
            pass
        self.assertEqual(trace.calls, [(key, samples) for samples in (512, 256, 31)
                                       for key in ("dequeued", "decoded")])
        self.assertEqual(trace.spans, {"asr_thread": 4, "asr_decode_system": 3, "asr_decode_mic": 1})
        self.assertFalse(trace.active)
        for stream in (system, mic):
            stream.input_finished.assert_called_once()

    async def test_in_service_packet_is_not_waiting_in_the_queue(self):
        # Exercise the real accumulator without starting its file writer.
        with patch.dict("os.environ", CAPTION_DIAG_DIR="build"):
            trace = LatencyTrace("engine")
        rec = Mock()
        rec.is_ready.side_effect = [True, False, False, False]
        rec.get_result.return_value = "private"
        snapshots = []
        rec.decode_stream.side_effect = lambda stream: snapshots.append(trace.snapshot())
        processor = OnlineProcessor(rec)
        processor.latency = trace
        for samples in (512, 256, 0):
            if samples:
                trace.add_audio("received", samples)
            await processor.process_audio(bytes(samples * 2))
        frames = await processor.create_tasks()
        async for _ in frames:
            pass
        busy, = snapshots
        self.assertEqual(set(busy["busy_ms"]), {"asr_thread", "asr_decode_mono"})
        self.assertEqual((busy["waiting_ms"], busy["pending_ms"]), (16, 48))
        final = trace.snapshot()
        self.assertEqual(final["totals_ms"], {"received": 48, "dequeued": 48, "decoded": 48})
        self.assertEqual(final["timings_ms"]["asr_thread"]["n"], 3)
        self.assertEqual(final["timings_ms"]["asr_decode_mono"]["n"], 1)
        self.assertNotIn("private", str(final))

    async def test_decode_error_does_not_mark_the_packet_complete(self):
        trace = _Trace()
        rec = Mock()
        rec.is_ready.return_value = True
        rec.decode_stream.side_effect = RuntimeError("private")
        processor = OnlineProcessor(rec)
        processor.latency = trace
        await processor.process_audio(bytes(1024))
        frames = await processor.create_tasks()
        with self.assertRaises(RuntimeError):
            await anext(frames)
        self.assertEqual(trace.calls, [("dequeued", 512)])
        self.assertEqual(trace.spans, {"asr_thread": 1, "asr_decode_mono": 1})
        self.assertFalse(trace.active)
