"""Private, bounded diagnostics and local desktop backpressure regressions."""
import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests._bootstrap import ROOT  # noqa: F401
import audio_agent as agent


class TestPacing(unittest.IsolatedAsyncioTestCase):
    async def play(self, slow, stop_after=129):
        clock, sent, captured = [0.0], [], []
        stop = asyncio.Event()
        waits = []

        async def ping():
            pong = asyncio.get_running_loop().create_future()
            if not slow:
                pong.set_result(.001)
            waits.append(pong)
            return pong

        async def send(payload):
            sent.append(payload)
            self.assertTrue(payload)
            self.assertLessEqual(len(payload), 512*4*5)

        def capture(recorders, frames):
            clock[0] += .032
            if len(captured) == stop_after:
                stop.set()
                return b""
            block = (len(captured).to_bytes(2, "little") + b"\x01\x00") * frames
            captured.append(block)
            return block

        ws = NS(send=send, closed=False, ping=ping)
        args = NS(managed=True, rate=16000, frames=512, stereo=True)
        track = NS(retry_if_due=lambda now: None, recorder=True, failed=False, state="active")
        with patch.object(agent, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(agent, "capture_stereo", side_effect=capture), contextlib.redirect_stdout(io.StringIO()):
            ok = await agent._send_audio(ws, args, [("system", track, 1)], stop, asyncio.Event())
        self.assertTrue(ok)
        self.assertEqual(b"".join(sent), b"".join(captured))
        self.assertLessEqual(sum(not p.done() for p in waits), 1)
        return len(sent)

    async def test_healthy_loopback_keeps_32ms_chunks(self):
        self.assertEqual(await self.play(False), 129)

    async def test_late_pong_bounds_packet_pressure_and_flushes_tail_in_order(self):
        self.assertLess(await self.play(True), 50)


class TestDiagnostics(unittest.TestCase):
    def test_no_free_text_credentials_transcript_or_device_identifiers(self):
        from core.audio_diag import AudioDiagnostics
        with tempfile.TemporaryDirectory() as path:
            private = "VERY_PRIVATE_capture?token=never_logged"
            log = AudioDiagnostics("capture", path)
            err = OSError(22, private)
            err.sent = NS(code=1011, reason="keepalive ping timeout")
            err.rcvd = NS(code=1006, reason=private)
            log("socket_error", error=err, label=private, token=123456, text=private, frames=12)
            raw = log.path.read_text("utf8")
            self.assertNotIn("PRIVATE", raw)
            self.assertNotIn("123456", raw)
            row = json.loads(raw)
            self.assertEqual((row["errno"],row["sent"],row["received"]),(22,1011,1006))
            self.assertTrue(row["ping_timeout"])
            self.assertEqual(row["frames"], 12)
            self.assertNotIn("text", row)
            self.assertNotIn("token", row)

    def test_rotation_and_unwritable_logging_cannot_interrupt_capture(self):
        from core.audio_diag import AudioDiagnostics
        with tempfile.TemporaryDirectory() as path:
            log = AudioDiagnostics("engine", path)
            log.limit = 550
            for i in range(60):
                log("progress", frames=i)
            files = list(Path(path).iterdir())
            self.assertEqual(len(files), 2)
            self.assertTrue(all(f.stat().st_size <= 550 for f in files))
            self.assertEqual(json.loads(log.path.read_text("utf8").splitlines()[-1])["frames"],59)
            AudioDiagnostics("engine", log.path)("socket_error", error=RuntimeError("secret"))

    def test_heartbeat_vs_traffic_errors(self):
        from core.audio_diag import AudioDiagnostics
        with tempfile.TemporaryDirectory() as path:
            log = AudioDiagnostics("capture", path)
            err = RuntimeError("private")
            err.rcvd = NS(code=1011, reason="keepalive ping timeout")
            log("socket_error", error=err, code=1011)
            self.assertTrue(json.loads(log.path.read_text("utf8"))["ping_timeout"])
            log("socket_error", error=OSError("private"))
            last = json.loads(log.path.read_text("utf8").splitlines()[-1])
            self.assertFalse(last.get("ping_timeout", False))
