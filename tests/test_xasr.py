"""2.0 live path tests. No model download, microphone or prior engine required."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from core import online_asr, translation_route, xasr
from tests.test_server_app import _load_server_module


class RouteTests(unittest.TestCase):
    def test_technical_terms_and_mixed_speech(self):
        for terms in ("API", "USB", "CPU", "USB-C", "A P I", "API USB CPU", "SQL", "API and USB"):
            source = f"我们今天检查{terms}。"
            self.assertEqual(translation_route.plan(source, "简体中文"), ())
            self.assertEqual(translation_route.plan(source, "英语"), (source,))
        self.assertEqual(translation_route.plan("第一项 please check the API，第二项 send the report。", "简体中文"),
                         ("please check the API", "send the report"))
        self.assertEqual(translation_route.plan("Please call me.", "英语"), ())
        self.assertEqual(translation_route.plan("Hello", "不翻译"), ())
        self.assertEqual(translation_route.plan("No.", "简体中文"), ("No.",))

    def test_reject_wrong_profile_and_size_before_native_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (*xasr.MODELS, "../models", "stream", ""):
                self.assertFalse(xasr.ready(root, name))
            folder = root / xasr.DEFAULT
            folder.mkdir()
            for f in xasr.FILES:
                (folder / f).write_bytes(b"invalid")
            self.assertFalse(xasr.ready(root, xasr.DEFAULT, verify=True))
            with patch.object(online_asr, "model_dir", return_value=root), self.assertRaises(RuntimeError):
                online_asr.load()

    def test_decimal_and_abbreviation_boundaries(self):
        for s in ("Dr. Li set a budget of 3.14", "U.S. dollars", "Cost: 5.", "请核对 3.14 万元"):
            self.assertFalse(online_asr.clause_end(s), s)
        for s, first in (("Good morning. Next", "Good morning."), ("上午开会。下午", "上午开会。"),
                         ("It costs 3.14. See details.", "It costs 3.14.")):
            self.assertEqual(s[:online_asr.clause_end(s)], first)

    def test_only_confirmed_audio_can_create_a_speaker(self):
        import numpy as np
        from core.speaker import SpeakerDiarizer

        d = SpeakerDiarizer(enable=False)
        d.enabled = True
        d._embedder = Mock()
        d._embedder.embed.side_effect = np.eye(2, dtype=np.float32)
        d.feed_pcm16_bytes(bytes(32000 * 12))
        for start in (0, 6):
            for end in range(start + 1, start + 6):
                partial = dict(start=str(start), end=str(end), text="两位发言人可能会重复同一句话。", confirmed=False)
                d.assign_speakers([partial])
            self.assertEqual(d._embedder.embed.call_count, start // 6)
            final = dict(partial, confirmed=True)
            d.assign_speakers([final])
            d.assign_speakers([final, {"speaker": -2}])
            self.assertEqual(final["speaker"], 1 + start // 6)
        self.assertEqual(d._embedder.embed.call_count, 2)


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_monotone_partial_then_multiple_sentences_and_stop(self):
        processor = online_asr.OnlineProcessor(Mock())
        decoded = ["Go", "Good morning.", "Good morning. 请核对 API。还有", "Good morning. 请核对 API。还有一句"]
        with patch.object(processor, "_decode", side_effect=decoded):
            for _ in range(3):
                await processor.process_audio(bytes(4096))
            await processor.process_audio(b"")
            frames = [f.to_dict()["lines"] async for f in await processor.create_tasks()]
        self.assertFalse(frames[0][-1]["confirmed"])
        self.assertEqual([r["text"] for r in frames[-1]], ["Good morning.", "请核对 API。", "还有一句"])
        self.assertTrue(all(r["confirmed"] for r in frames[-1]))

    async def test_pause_then_late_punctuation_does_not_reopen_the_translation(self):
        processor = online_asr.OnlineProcessor(Mock())
        with patch.object(processor, "_decode", side_effect=["Hello", "Hello", "Hello.", "Hello. How are you?"]):
            for audio in (bytes(32000), bytes(40000), bytes(4096), b""):
                await processor.process_audio(audio)
            frames = [f.to_dict()["lines"] async for f in await processor.create_tasks()]
        self.assertEqual([r["text"] for r in frames[-1] if r["speaker"] != -2], ["Hello", "How are you?"])

    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.dict("os.environ", {"LIVE_JOURNAL_FILE": str(Path(tmp.name) / "live.jsonl")}):
            self.srv = _load_server_module()
        self.srv.TARGET_LANG_FULL = "简体中文"
        self.state = self.srv.SessionState(epoch=1)

    def publish(self, rows):
        srv, state = self.srv, self.state
        frame = srv._prepare_frame(state, {"lines": rows})
        srv._update_frame(state, frame)
        srv.schedule_translations(state.active_frame(), state, speech_offset=state.fixed_speech)
        return state.latest_payload["lines"]

    async def test_clause_commits_once_and_never_emits_drafts(self):
        srv, state = self.srv, self.state
        text = "今天请大家 please check the API。"
        started, gate = asyncio.Event(), asyncio.Event()

        async def mt(source, target, *, stream, snapshot):
            self.assertTrue(stream)
            self.assertEqual((source, target), ("please check the API", "简体中文"))
            started.set()
            await gate.wait()
            return "请检查 API。"

        row = dict(speaker=1, start="0:00:00", text=text, confirmed=False)
        with patch.object(srv, "translate_one", side_effect=mt) as call, patch.object(srv, "refine_asr_text") as refine:
            self.assertEqual(self.publish([row])[0]["text"], text)
            self.assertFalse(state.inflight)
            row["confirmed"] = True
            self.publish([row])
            await asyncio.wait_for(started.wait(), timeout=2)
            other = dict(speaker=2, start="0:00:06", text="使用 USB 和 CPU。", confirmed=True)
            lines = self.publish([row, other])
            self.assertNotIn("preview", lines[0])
            self.assertFalse(lines[0].get("translation"))
            self.assertTrue(lines[1]["same_lang"])
            self.assertNotIn("buffer_translation", state.latest_payload)
            gate.set()
            await srv._finish_translations(state)
            self.assertEqual(state.latest_payload["lines"][0]["translation"], "请检查 API。")
            self.assertEqual(srv.journal.all_records()[0]["dst"], "请检查 API。")
            call.assert_awaited_once()
            refine.assert_not_called()

    async def test_reverse_translation_and_backlog_drain(self):
        self.srv.TARGET_LANG_FULL = "英语"
        rows = [dict(speaker=1, start=str(i), text=f"请确认第{i}项。", confirmed=True) for i in range(16)]
        mt = AsyncMock(return_value="Confirmed.")
        with patch.object(self.srv, "translate_one", mt):
            self.publish(rows)
            await self.srv._finish_translations(self.state)
        self.assertEqual(mt.await_count, len(rows))
        self.assertTrue(all(call.args[1] == "英语" for call in mt.await_args_list))
        self.assertFalse(self.state.pending_lines)
        self.assertTrue(all(row.get("translation") == "Confirmed." for row in self.state.latest_payload["lines"]))
