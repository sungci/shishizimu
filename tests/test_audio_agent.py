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

    def test_resolve_loopback_prefers_speaker_id_and_loopback_flag_over_same_name_mic(self):
        # 蓝牙耳机（如 OpenFit 2+）的扬声器环回与免提麦克风往往同名，必须选中 isloopback=True 端点
        lb_dev = SimpleNamespace(
            id="{0.0.0.00000000}.{loopback}",
            name="耳机 (OpenFit 2+ by Shokz)",
            isloopback=True,
        )
        hf_mic = SimpleNamespace(
            id="{0.0.1.00000000}.{handsfree}",
            name="耳机 (OpenFit 2+ by Shokz)",
            isloopback=False,
        )
        spk = SimpleNamespace(
            id="{0.0.0.00000000}.{loopback}",
            name="耳机 (OpenFit 2+ by Shokz)",
        )
        fake_sc = SimpleNamespace(
            all_microphones=lambda include_loopback=False: [lb_dev, hf_mic] if include_loopback else [hf_mic],
            get_microphone=mock.Mock(side_effect=AssertionError("should match via all_microphones id/isloopback")),
        )
        with mock.patch.object(audio_agent, "sc", fake_sc):
            chosen = audio_agent.resolve_loopback(spk)
        self.assertIs(chosen, lb_dev)
        self.assertTrue(chosen.isloopback)

    def test_resolve_loopback_matches_isloopback_by_name_when_speaker_id_missing(self):
        hf_mic = SimpleNamespace(id="mic-1", name="USB Headset", isloopback=False)
        lb_dev = SimpleNamespace(id="lb-1", name="USB Headset", isloopback=True)
        spk = SimpleNamespace(name="USB Headset")
        fake_sc = SimpleNamespace(
            all_microphones=lambda include_loopback=False: [hf_mic, lb_dev] if include_loopback else [hf_mic],
        )
        with mock.patch.object(audio_agent, "sc", fake_sc):
            chosen = audio_agent.resolve_loopback(spk)
        self.assertIs(chosen, lb_dev)

    def test_windows_loopback_never_substitutes_physical_microphone(self):
        mic = SimpleNamespace(id="same", isloopback=False, name="USB")
        devices = SimpleNamespace(all_microphones=lambda **kw: [mic], get_microphone=lambda **kw: mic)
        with mock.patch.object(audio_agent, "sc", devices), mock.patch.object(sys, "platform", "win32"):
            with self.assertRaisesRegex(RuntimeError, "系统回放"):
                audio_agent.resolve_loopback(SimpleNamespace(id="same", name="USB"))

    def test_mix_keeps_system_when_mic_cannot_open_and_releases_it(self):
        system, mic = mock.MagicMock(), mock.MagicMock()
        mic.__enter__.side_effect = OSError("device busy")
        with audio_agent.open_recorders([("system", system, 1), ("mic", mic, 1)]) as active:
            self.assertEqual(active, [("system", system, 1)])
        system.__exit__.assert_called_once()
        with self.assertRaises(RuntimeError):
            with audio_agent.open_recorders([("mic", mic, 1)]):
                self.fail("missing mic")

    def test_receiver_prints_delayed_translation_when_backfilled(self):
        frames = [
            json.dumps({"type": "config"}),
            json.dumps({"lines": [{"speaker": 1, "start": "0:00:01", "text": "你好"}]}),
            json.dumps({"lines": [], "lines_from": 1,
                        "line_edits": [[0, {"speaker": 1, "start": "0:00:01", "text": "你好", "translation": "Hello."}]]}),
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
        self.assertEqual(out.count("-> Hello."), 1)
        self.assertTrue(done.is_set())


if __name__ == "__main__":
    unittest.main()
