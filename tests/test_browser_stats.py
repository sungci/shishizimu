"""Browser-only, opt-in diagnostics must not enter the PCM queue."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from tests.test_server_app import _deps_available, _FakeAudioProcessor, _load_server_module


@unittest.skipUnless(_deps_available(), "server dependencies missing")
class BrowserStats(unittest.IsolatedAsyncioTestCase):
    async def test_opt_in_requires_diagnostics_and_preserves_pcm_and_eos(self):
        observed = []

        class Recorder(_FakeAudioProcessor):
            scripted_frames = []

            async def process_audio(self, data):
                observed.append(data)

        with tempfile.TemporaryDirectory(dir="build") as folder, patch.dict(os.environ, {
                "CAPTION_DIAG_DIR": folder, "LIVE_JOURNAL_FILE": str(Path(folder) / "live.jsonl")}):
            srv = _load_server_module()
            srv.AudioProcessor = Recorder
            srv.origin_ok = srv.token_ok = lambda _: True
            srv.AUDIO_AGC = srv.AUDIO_DENOISE = srv.SPEAKER_DIARIZATION = False
            for opts, expected in [({}, False), ({"capture_stats":"1", "desktop_source":"mix"}, False),
                                   ({"capture_stats":"1"}, True), ({"capture_stats":"1"}, False)]:
                if opts == {"capture_stats":"1"} and not expected:
                    os.environ["CAPTION_DIAG_DIR"] = ""
                observed.clear()
                ws = AsyncMock()
                ws.query_params = opts
                audio = [b"\x02\x00"*256, b"\x03\x00"*256, b""]
                ws.receive_bytes.side_effect = audio
                frames = [{"type":"websocket.receive", "bytes": b} for b in audio]
                frames[1:1] = [{"type":"websocket.receive", "text": t} for t in (
                    "should never be logged", "c:9999999999999999:1", "c:44:-1", "c:128:350")]
                ws.receive.side_effect = frames
                # Production close deliberately bounds its wait at 250 ms. Hardware
                # counter initialization may outlive that budget on busy machines.
                # Wait for this session's actual writer before reading the file
                # or starting another session that appends to the same path.
                workers = []
                close = srv.latency.LatencyTrace.close

                def observe_close(trace):
                    if trace._worker is not None:
                        workers.append(trace._worker)
                    close(trace)

                with patch.object(srv.latency.LatencyTrace, "close", observe_close):
                    await srv.websocket_endpoint(ws)
                for worker in workers:
                    await asyncio.to_thread(worker.join, 5)
                    self.assertFalse(worker.is_alive(), "diagnostic writer did not finish")
                messages = [item.args[0] for item in ws.send_json.await_args_list]
                self.assertEqual(bool(messages[0].get("capture_stats")), expected)
                self.assertEqual(messages[-1]["type"], "ready_to_stop")
                self.assertEqual(observed, audio)
            raw = (Path(folder) / "latency-engine.jsonl").read_text("utf8")
            self.assertNotIn("should never", raw)
            row = json.loads(raw.splitlines()[-1])
            self.assertEqual(row["totals_ms"]["received"], 32)
            for key, expected in [("web_buffer_ms", 128), ("web_send_gap_ms", 350)]:
                sample = row["timings_ms"][key]
                self.assertEqual(sample["n"], 1)
                self.assertEqual(sample["max"], expected)
