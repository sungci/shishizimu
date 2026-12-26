"""3.0 per-track visible drafts and independent sentence translation."""
import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from tests.test_server_app import _load_server_module


class StreamReviseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.dict(os.environ, MT_STREAMREVISE="1", LIVE_JOURNAL_FILE=str(Path(tmp.name) / "live.jsonl")):
            self.s = _load_server_module()
        self.s.TARGET_LANG_FULL = "双语互译"
        self.session = self.s.SessionState(epoch=1)
        self.s._mt_client = object()

    def row(self, text, track="system", confirmed=False, stable=True):
        return dict(start="0:00:00", end="0:00:04", speaker=8 if track == "mic" else 1,
                    track=track, text=text, confirmed=confirmed, stable=stable)

    def publish(self, *rows):
        s, state = self.s, self.session
        s._update_frame(state, s._prepare_frame(state, {"lines": list(rows)}))
        s.schedule_translations(state.active_frame(), state, speech_offset=state.fixed_speech)

    async def refresh(self):
        await asyncio.wait_for(self.session.dirty.wait(), 1)
        await asyncio.sleep(0)
        self.session.dirty.clear()
        self.s._update_frame(self.session, self.s._refresh_frame(self.session))
        return self.session.latest_payload["lines"]

    async def test_visible_preview_never_promoted_or_recorded(self):
        s = self.s
        with patch.object(s, "_mt_completion", AsyncMock(side_effect=["暂译", "补充后的暂译", "独立定稿"])) as mt:
            self.publish(self.row("Please check the bridge"))
            rows = await self.refresh()
            self.assertEqual(rows[0]["preview"]["translation"], "暂译")
            self.assertFalse(rows[0].get("translation"))
            public = s._public_frame(self.session.latest_payload)
            self.assertEqual(public["lines"][0]["preview"]["translation"], "暂译")
            self.assertFalse(s.journal.all_records()[0]["dst"])
            self.publish(self.row("Please check the bridge tomorrow"))
            self.assertEqual((await self.refresh())[0]["preview"]["translation"], "补充后的暂译")
            self.publish(self.row("Please check the bridge tomorrow.", confirmed=True))
            await s._finish_translations(self.session)
            self.assertEqual(s.journal.all_records()[0]["dst"], "独立定稿")
            self.assertNotIn("preview", self.session.latest_payload["lines"][0])
            requests = [call.args[0] for call in mt.await_args_list]
            self.assertEqual(len(requests), 3)
            self.assertTrue(all(q["temperature"] == 0 and q["seed"] == 42 for q in requests))
            prompts = [q["messages"][0]["content"] for q in requests]
            self.assertIn("状态：进行中", prompts[0])
            self.assertIn("上一版译文：\n暂译", prompts[1])
            self.assertIn("状态：本句结束", prompts[2])
            self.assertNotIn("上一版译文：", prompts[2])
            self.assertNotIn("暂译", prompts[2])

    async def test_dual_independent_no_stale_values(self):
        async def respond(text, *args, **kwargs):
            return "这是英语声道" if text.startswith("Can") else "This is the microphone"
        with patch.object(self.s, "translate_one", AsyncMock(side_effect=respond)) as mt:
            a = self.row("Can we proceed")
            b = self.row("请你先检查一下", "mic")
            self.publish(a, b)
            data = await self.refresh()
            self.assertEqual([v["preview"]["translation"] for v in data], ["这是英语声道", "This is the microphone"])
            self.publish(self.row("Can we proceed without testing", stable=False), b)
            data = self.session.latest_payload["lines"]
            self.assertNotIn("preview", data[0])
            self.assertIn("preview", data[1])
            self.s.TARGET_LANG_FULL = "不翻译"
            self.publish(a, b)
            self.assertFalse(any("preview" in v for v in self.session.latest_payload["lines"]))
            self.assertEqual(mt.await_count, 2)

    async def test_latest_only_and_no_previews_after_stop(self):
        entered, release = asyncio.Event(), asyncio.Event()
        seen = []

        async def slow(text, *args, **kwargs):
            seen.append(text)
            if len(seen) == 1:
                entered.set()
                await release.wait()
            return "快速检查"

        with patch.object(self.s, "translate_one", AsyncMock(side_effect=slow)):
            self.session.congested = True
            self.publish(self.row("Please check the bridge"))
            await asyncio.sleep(0)
            self.assertFalse(seen)
            self.session.congested = False
            self.publish(self.row("Please check the bridge"))
            await asyncio.wait_for(entered.wait(), 1)
            for end in ("again", "again tomorrow", "again tomorrow morning"):
                self.publish(self.row("Please check the bridge " + end))
            release.set()
            await self.refresh()
            self.assertEqual(seen, ["Please check the bridge", "Please check the bridge again tomorrow morning"])
            await self.s._finish_translations(self.session)
            self.s._update_frame(self.session, self.s._refresh_frame(self.session))
            self.assertNotIn("preview", self.session.latest_payload["lines"][0])

    async def test_deferred_stable_prefix_retries_without_a_new_asr_frame(self):
        self.session.congested = True
        self.publish(self.row("Please check the bridge"))
        self.session.congested = False
        shown, stop = asyncio.Event(), asyncio.Event()

        async def send(frame):
            if frame["lines"][-1].get("preview"):
                shown.set()
                stop.set()

        socket = AsyncMock()
        socket.query_params = {}
        socket.send_json.side_effect = send
        with patch.object(self.s, "translate_one", AsyncMock(return_value="请检查这座桥。")) as mt:
            await asyncio.wait_for(self.s.flusher(self.session, socket, stop), 1)
            self.assertTrue(shown.is_set())
            self.assertEqual(mt.await_count, 1)

    async def test_stop_drains_new_target_after_both_slots_were_busy(self):
        busy, release = asyncio.Event(), asyncio.Event()
        called = 0

        async def delayed(src, *args, **kwargs):
            nonlocal called
            called += 1
            if called <= 2:
                if called == 2:
                    busy.set()
                await release.wait()
                return "过期结果"
            return "新定稿"

        with patch.object(self.s, "translate_one", AsyncMock(side_effect=delayed)):
            self.publish(self.row("Where is the next station?", confirmed=True),
                         self.row("What time is the meeting?", "mic", confirmed=True))
            await asyncio.wait_for(busy.wait(), 1)
            self.s.TARGET_LANG_FULL = "简体中文"
            asyncio.get_running_loop().call_later(.02, release.set)
            await asyncio.wait_for(self.s._finish_translations(self.session), 1)
            self.assertEqual([r["dst"] for r in self.s.journal.all_records()], ["新定稿", "新定稿"])

    async def test_disconnect_withdraws_both_watcher_snapshots_for_this_epoch(self):
        s = self.s
        frame = {"session_epoch": 1, "journal_revision": s._journal_revision,
                 "lines": [dict(self.row("Hello again"), preview={"translation": "你好"})]}
        s._latest_desktop = s._latest_broadcast = frame
        await s._withdraw_previews(2)
        self.assertIn("preview", s._latest_broadcast["lines"][0])
        await s._withdraw_previews(1)
        for snapshot in [s._latest_desktop, s._latest_broadcast]:
            self.assertNotIn("preview", snapshot["lines"][0])
            self.assertEqual(snapshot["lines"][0]["text"], "Hello again")

    async def test_preview_errors_do_not_trip_final_circuit(self):
        s = self.s
        with patch.object(s, "_mt_completion", AsyncMock(side_effect=TimeoutError)):
            for _ in range(s.CIRCUIT_THRESHOLD):
                self.assertFalse(await s.translate_one("Check the plan", previous=""))
        self.assertFalse(s.mt_state.degraded)
        self.assertEqual(s.mt_state.preview_failures, s.CIRCUIT_THRESHOLD)
        with patch.object(s, "_mt_completion", AsyncMock(return_value="检查计划。")):
            self.assertEqual(await s.translate_one("Check the plan."), "检查计划。")

    async def test_seal_cancels_inflight_draft_instead_of_adopting_it(self):
        entered, cancelled = asyncio.Event(), asyncio.Event()

        async def slow(text, *args, **kwargs):
            if not entered.is_set():
                entered.set()
                try:
                    await asyncio.sleep(5)
                finally:
                    cancelled.set()
            return "真实定稿"

        with patch.object(self.s, "translate_one", AsyncMock(side_effect=slow)) as mt:
            self.publish(self.row("Please check the bridge"))
            await asyncio.wait_for(entered.wait(), 1)
            self.publish(self.row("Please check the bridge.", confirmed=True))
            await asyncio.wait_for(self.s._finish_translations(self.session), 1)
            self.assertTrue(cancelled.is_set())
            self.assertEqual(mt.await_count, 2)
            self.assertEqual(self.s.journal.all_records()[0]["dst"], "真实定稿")
