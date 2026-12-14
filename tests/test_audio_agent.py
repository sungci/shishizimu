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


class _Device:
    """Each open uses the next scripted recorder, never an actual audio device."""
    name = "private-device"

    def __init__(self, *recorders):
        self.recorder = mock.Mock(side_effect=recorders)


def _recorder(*chunks):
    rec = mock.MagicMock()
    rec.__enter__.return_value = rec
    rec.record.side_effect = list(chunks) if len(chunks) > 1 else None
    if len(chunks) == 1:
        if isinstance(chunks[0], Exception):
            rec.record.side_effect = chunks[0]
        else:
            rec.record.return_value = chunks[0]
    return rec


class TestManagedCapture(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(audio_agent, "np", np))
        self.now = 0.0
        self.enterContext(mock.patch.object(audio_agent, "monotonic", side_effect=lambda: self.now))
        self.args = SimpleNamespace(source="mix", rate=16000, frames=32, gain_system=1.0, gain_mic=1.0,
                                    speaker="", mic="", managed=True)
        self.stop = asyncio.Event()
        self.done = asyncio.Event()
        self.loud = np.full((32, 1), .25, dtype=np.float32)
        self.silent = np.zeros_like(self.loud)
        self.chunks = []
        self.output = io.StringIO()

    async def drive(self, system, mic, *, count=10, step=1.0):
        async def send(chunk):
            self.assertTrue(chunk, "空帧会被字幕服务识别成结束信号")
            self.chunks.append(np.frombuffer(chunk, dtype="<i2").copy())
            self.now += step
            if len(self.chunks) >= count:
                self.stop.set()

        with mock.patch.object(audio_agent, "resolve_speaker", return_value=SimpleNamespace(name="private")), \
             mock.patch.object(audio_agent, "resolve_loopback", return_value=system) as loopback, \
             mock.patch.object(audio_agent, "resolve_mic", return_value=mic) as microphone, \
             contextlib.redirect_stdout(self.output), \
             audio_agent.open_recorders(audio_agent.build_recorders(self.args)) as opened:
            healthy = await asyncio.wait_for(audio_agent._send_audio(
                SimpleNamespace(send=send, closed=False), self.args, opened, self.stop, self.done), timeout=10)
            self.assertLessEqual(loopback.call_count, 1)
            self.assertLessEqual(microphone.call_count, 1)
        self.assertNotIn("private", self.output.getvalue())
        prefix = "=== AUDIO INPUTS === "
        states = [json.loads(s[len(prefix):]) for s in self.output.getvalue().splitlines() if s.startswith(prefix)]
        return healthy, states

    async def test_signal_is_per_input_before_cancellation_and_silence_does_not_reopen(self):
        system = _Device(_recorder(self.loud))
        mic = _Device(_recorder(-self.loud, *([self.silent] * 29)))
        ok, states = await self.drive(system, mic, count=30, step=.1)
        self.assertTrue(ok)
        self.assertTrue(np.all(self.chunks[0] == 0))
        self.assertEqual(states, [{"system": "active", "mic": "active"},
                                  {"system": "active", "mic": "quiet"}])
        mic.recorder.assert_called_once()
        system.recorder.assert_called_once()

    async def test_nonfinite_input_does_not_mask_the_valid_track(self):
        system = _Device(_recorder(np.full_like(self.loud, np.inf)), _recorder(self.silent))
        ok, states = await self.drive(system, _Device(_recorder(self.loud)), count=3)
        self.assertTrue(ok)
        self.assertEqual(states[0], {"system": "recovering", "mic": "active"})
        self.assertTrue(all(np.all(chunk == int(.25 * 32767)) for chunk in self.chunks))

    async def test_only_the_faulty_input_reopens_and_healthy_audio_keeps_flowing(self):
        broken = _recorder(OSError("private"))
        broken.__exit__.side_effect = OSError("device gone")
        replaced = _recorder(self.loud)
        system, mic = _Device(broken, replaced), _Device(_recorder(self.loud))
        ok, states = await self.drive(system, mic, step=.25)
        self.assertTrue(ok)
        self.assertEqual(states[0], {"system": "recovering", "mic": "active"})
        self.assertEqual(states[-1], {"system": "active", "mic": "active"})
        self.assertEqual(self.chunks[0][0], int(.25 * 32767))
        self.assertEqual(self.chunks[-1][0], int(.5 * 32767))
        self.assertEqual(system.recorder.call_count, 2)
        mic.recorder.assert_called_once()
        broken.__exit__.assert_called_once()
        replaced.__exit__.assert_called_once()

    async def test_continuous_silence_still_reports_liveness(self):
        self.args.source = "mic"
        ok, states = await self.drive(None, _Device(_recorder(self.silent)), count=7)
        self.assertTrue(ok)
        self.assertGreaterEqual(self.output.getvalue().count("=== AUDIO ALIVE ==="), 2)
        self.assertEqual(states, [{"mic": "quiet"}])

    async def test_healthy_period_restores_device_retry_budget(self):
        recorders = [_recorder(self.loud, self.loud, OSError("reset")) for _ in range(4)]
        mic = _Device(*recorders, _recorder(self.loud))
        ok, states = await self.drive(_Device(_recorder(self.silent)), mic, count=14, step=15)
        self.assertTrue(ok)
        self.assertEqual(states[-1]["mic"], "active")
        self.assertEqual(mic.recorder.call_count, 5)

    async def test_recovery_refuses_changed_devices_before_opening_microphone(self):
        device = _Device(_recorder(self.loud))
        device.id = "new-private-id"
        with mock.patch.dict(audio_agent.os.environ, {"CAPTION_RESUME_INPUTS": "a"*64}), \
             mock.patch.object(audio_agent, "resolve_mic", return_value=device), \
             mock.patch.object(audio_agent, "resolve_loopback", return_value=device), \
             mock.patch.object(audio_agent, "resolve_speaker"):
            with self.assertRaisesRegex(RuntimeError, "设备已改变"):
                audio_agent.build_recorders(self.args)
        device.recorder.assert_not_called()

    async def test_repeated_failed_reads_have_a_finite_budget_even_if_open_succeeds(self):
        unavailable = _Device(*[_recorder(OSError("private")) for _ in range(6)])
        ok, states = await self.drive(_Device(_recorder(self.silent)), unavailable, count=15)
        self.assertTrue(ok)
        self.assertEqual(states, [{"system": "quiet", "mic": "recovering"},
                                  {"system": "quiet", "mic": "unavailable"}])
        self.assertEqual(unavailable.recorder.call_count, 4)
        self.assertEqual(len(self.chunks), 15)

    async def test_initial_mic_open_failure_does_not_block_system_or_switch_devices(self):
        mic = _Device(OSError("private"), _recorder(self.silent))
        ok, states = await self.drive(_Device(_recorder(self.loud)), mic)
        self.assertTrue(ok)
        self.assertEqual(states[0], {"system": "active", "mic": "recovering"})
        self.assertEqual(states[-1], {"system": "active", "mic": "quiet"})
        self.assertEqual(mic.recorder.call_count, 2)

    async def test_missing_initial_input_is_visible_while_only_the_selected_peer_runs(self):
        for missing in ("system", "mic"):
            with self.subTest(missing=missing):
                self.output = io.StringIO()
                self.stop.clear()
                self.chunks.clear()
                devices = {"system": _Device(_recorder(self.loud)), "mic": _Device(_recorder(self.loud))}
                devices[missing] = None
                ok, states = await self.drive(**devices, count=5)
                self.assertTrue(ok)
                self.assertEqual(states, [{"system": "active", "mic": "active", missing: "unavailable"}])
                self.assertTrue(np.all(self.chunks[0] == int(.25 * 32767)))

    async def test_stop_while_waiting_for_last_device_suppresses_recovery(self):
        self.args.source = "system"
        system = _Device(_recorder(OSError("private")), _recorder(self.loud))
        async def stop_during_wait(delay):
            self.now += 10
            self.stop.set()
        with mock.patch.object(audio_agent.asyncio, "sleep", side_effect=stop_during_wait):
            ok, states = await self.drive(system, None)
        self.assertTrue(ok)
        self.assertEqual(states, [{"system": "recovering"}])
        self.assertEqual(self.chunks, [])
        system.recorder.assert_called_once()

    async def test_all_endpoints_lost_returns_failure_without_sending_end_frame_early(self):
        self.args.source = "mic"
        mic = _Device(_recorder(np.empty((0, 1))), *[OSError("private") for _ in range(4)])
        async def advance(delay):
            self.now += max(.1, delay)
        with mock.patch.object(audio_agent.asyncio, "sleep", side_effect=advance):
            ok, states = await self.drive(None, mic)
        self.assertFalse(ok)
        self.assertEqual(states, [{"mic": "recovering"}, {"mic": "unavailable"}])
        self.assertEqual(self.chunks, [])
        self.assertEqual(mic.recorder.call_count, 4)

    async def test_total_capture_failure_still_releases_devices_and_drains_once_before_failing(self):
        self.args.source = "mic"
        self.args.url = "ws://test.invalid/asr?private"
        self.args.language, self.args.context, self.args.token = "auto", "", "private"
        failed = _recorder(OSError("private"))
        mic = _Device(failed, *[OSError("private") for _ in range(3)])
        sent = []
        ended = asyncio.Event()

        async def advance(delay):
            self.now += delay

        async def send(payload):
            failed.__exit__.assert_called_once()
            sent.append(payload)
            ended.set()

        async def reply():
            await ended.wait()
            yield json.dumps({"type": "error", "error": "private"})
            yield json.dumps({"type": "ready_to_stop"})

        ws = mock.MagicMock(closed=False)
        ws.send = mock.AsyncMock(side_effect=send)
        ws.__aiter__.side_effect = reply
        client = mock.Mock()
        conn = mock.MagicMock()
        conn.__aenter__.return_value = ws
        client.connect.return_value = conn
        with mock.patch.object(asyncio.get_running_loop(), "add_signal_handler"), \
             mock.patch.object(audio_agent, "threading"), \
             mock.patch.object(audio_agent, "websockets", client), \
             mock.patch.object(audio_agent, "resolve_mic", return_value=mic), \
             mock.patch.object(audio_agent.asyncio, "sleep", side_effect=advance), \
             contextlib.redirect_stdout(self.output):
            with self.assertRaisesRegex(RuntimeError, "收音中断"):
                await audio_agent.run(self.args)
        self.assertEqual(sent, [b""])
        self.assertEqual(self.output.getvalue().count("=== AUDIO DRAINED ==="), 1)
        self.assertNotIn("private", self.output.getvalue())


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
