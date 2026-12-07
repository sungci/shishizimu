"""audio_agent.py 单元测试：混音对齐、设备匹配、WS 状态兼容与延迟译文输出。"""
import asyncio
import contextlib
import io
import json
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))

import audio_agent  # noqa: E402


class _FakeRecorder:
    def __init__(self, samples):
        self._samples = samples

    def record(self, numframes):
        return self._samples


class TestAudioAgent(unittest.TestCase):
    def setUp(self):
        audio_agent.np = np

    def test_capture_chunk_aligns_lengths_and_clips_int16(self):
        r_sys = _FakeRecorder(np.array([[0.5, 0.5], [0.8, 0.8], [0.2, 0.2]], dtype=np.float32))
        r_mic = _FakeRecorder(np.array([0.8, 0.8], dtype=np.float32))
        raw = audio_agent.capture_chunk([("system", r_sys, 1.0), ("mic", r_mic, 1.0)], 3)
        arr = np.frombuffer(raw, dtype="<i2")
        self.assertEqual(len(arr), 2, "两路长度不同应按最短截断对齐")
        self.assertEqual(arr[0], 32767, "相加超过 1.0 应限幅到 int16 最大值")
        self.assertEqual(arr[1], 32767)

    def test_ws_is_closed_handles_legacy_and_modern_websockets(self):
        self.assertTrue(audio_agent.ws_is_closed(SimpleNamespace(closed=True)))
        self.assertFalse(audio_agent.ws_is_closed(SimpleNamespace(closed=False)))
        self.assertFalse(audio_agent.ws_is_closed(SimpleNamespace(close_code=None)))
        self.assertTrue(audio_agent.ws_is_closed(SimpleNamespace(close_code=1000)))

    def test_resolve_speaker_exact_and_unique_substring(self):
        fake_sc = SimpleNamespace(
            all_speakers=lambda: [
                SimpleNamespace(name="Speakers (Realtek Audio)"),
                SimpleNamespace(name="CABLE Input (VB-Audio)"),
            ]
        )
        with mock.patch.object(audio_agent, "sc", fake_sc):
            self.assertEqual(
                audio_agent.resolve_speaker("CABLE Input (VB-Audio)").name,
                "CABLE Input (VB-Audio)",
            )
            self.assertEqual(
                audio_agent.resolve_speaker("CABLE").name,
                "CABLE Input (VB-Audio)",
            )
            with self.assertRaises(RuntimeError):
                audio_agent.resolve_speaker("Nonexistent")

    def test_receiver_prints_delayed_translation_when_backfilled(self):
        frames = [
            json.dumps({"type": "config"}),
            json.dumps({"lines": [{"speaker": 1, "start": "0:00:01", "text": "你好"}]}),
            json.dumps({"lines": [{"speaker": 1, "start": "0:00:01", "text": "你好", "translation": "Hello."}]}),
            json.dumps({"type": "ready_to_stop"}),
        ]

        class _FakeWs:
            def __aiter__(self):
                return self

            async def __anext__(self):
                if not frames:
                    raise StopAsyncIteration
                return frames.pop(0)

        buf = io.StringIO()
        done = asyncio.Event()
        args = SimpleNamespace(show_buffer=False)
        with contextlib.redirect_stdout(buf):
            asyncio.run(audio_agent.receiver(_FakeWs(), args, done))
        out = buf.getvalue()
        self.assertIn("[1] 你好", out)
        self.assertIn("(翻译中…)", out)
        self.assertIn("[译文] 你好", out)
        self.assertIn("-> Hello.", out)
        self.assertTrue(done.is_set())


if __name__ == "__main__":
    unittest.main()
