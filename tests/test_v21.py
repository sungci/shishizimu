"""Offline, adaptive decoding, track separation and speculative MT contracts."""
import asyncio
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import audio_agent
from core import online_asr, xasr
from tests.test_server_app import _load_server_module


class Deployment(unittest.TestCase):
    def test_release_folder_rejects_private_files_and_edited_settings(self):
        from build_exe import check_output_folder
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "portable.json"
            marker.write_text("{}", "utf8")
            check_output_folder(root, "{}")
            with self.assertRaises(FileExistsError):
                check_output_folder(root, '{"portable_mode":true}')
            (root / "会议记录.docx").touch()
            with self.assertRaises(FileExistsError):
                check_output_folder(root, "{}")

    def test_offline_builder(self):
        self.assertIsNotNone(importlib.util.find_spec("build_offline"))
        from build_offline import runtime_paths, portable_config
        cfg = portable_config()
        self.assertEqual((cfg["install_dir"], cfg["data_dir"], cfg["portable_mode"]), (".", ".", True))
        self.assertEqual(cfg["custom_asr"], "auto")
        self.assertFalse(cfg.get("python_exe"))
        self.assertIn("..", runtime_paths())
        for item in runtime_paths():
            self.assertFalse(Path(item).is_absolute())
            self.assertNotIn("import site", item)

    def test_budget_and_user_override(self):
        self.assertTrue(hasattr(online_asr, "recommend"))
        self.assertEqual(online_asr.recommend(.3, True), (xasr.DEFAULT, True))
        self.assertEqual(online_asr.recommend(.56, True), (xasr.DEFAULT, False))
        self.assertEqual(online_asr.recommend(.85, True), (xasr.ECO, False))
        self.assertEqual(online_asr.recommend(.85, False), (xasr.DEFAULT, False))
        self.assertEqual(online_asr.recommend(.56, True, two_inputs=True), (xasr.ECO, False))
        self.assertEqual(online_asr.recommend(.375, True, two_inputs=True), (xasr.DEFAULT, True))
        self.assertEqual(online_asr.recommend(.56, False, two_inputs=True), (xasr.DEFAULT, False))

    def test_capture_does_not_collapse_two_tracks(self):
        self.assertTrue(hasattr(audio_agent, "capture_stereo"))
        self.enterContext(patch.object(audio_agent, "np", np))
        sys = Mock()
        mic = Mock()
        sys.record.return_value = np.array([.25, .5, .75])
        mic.record.return_value = np.array([-.25, -.5])
        tracks = [("system", sys, 1), ("mic", mic, 1)]
        pcm = audio_agent.capture_stereo(tracks, 3)
        self.assertEqual(np.frombuffer(pcm, "<i2").tolist(), [8191, -8191, 16383, -16383, 24575, 0])
        sys.record.return_value = None
        mic.record.return_value = np.ones(3)
        self.assertEqual(np.frombuffer(audio_agent.capture_stereo(tracks, 3), "<i2").tolist(),
                         [0, 32767] * 3)

    def test_vulkan_detection(self):
        import start
        self.assertTrue(hasattr(start, "gpu_layers"))
        self.assertEqual(start.gpu_layers("Vulkan0: AMD Radeon (8176 MiB, 7080 MiB free)", "1.8b"), 99)
        self.assertEqual(start.gpu_layers("Vulkan0: Intel (8192 MiB, 512 MiB free)", "1.8b"), 0)
        self.assertEqual(start.gpu_layers("", "1.8b"), 0)


class Streaming(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.dict(os.environ, {"LIVE_JOURNAL_FILE": str(Path(tmp.name) / "meeting.jsonl")}):
            self.srv = _load_server_module()
        self.srv.TARGET_LANG_FULL = "简体中文"
        self.state = self.srv.SessionState(epoch=1)

    def row(self, text, confirmed=False):
        return dict(start="0:00:00", end="0:00:04", speaker=1, text=text, confirmed=confirmed)

    def publish(self, *rows):
        srv, s = self.srv, self.state
        srv._update_frame(s, srv._prepare_frame(s, {"lines": list(rows)}))
        srv.schedule_translations(s.active_frame(), s, speech_offset=s.fixed_speech)
        return s.latest_payload["lines"]

    async def test_sentence_survives_both_splitters(self):
        for text in ("今天上午我们一起讨论本月的销售情况，首先请大家看一下屏幕上的表格，然后再讨论未来的销售计划。",
                     "After the technical meeting with all of the engineers, we should check the turnouts and review the timetable.",
                     "Please check the track; then check the tunnel!"):
            with self.subTest(text=text):
                self.assertEqual(online_asr.clause_end(text), len(text))
                self.assertFalse(online_asr.clause_end(text[:-1]))
                payload = {"lines":[self.row(text, True)]}
                self.srv.postprocess_payload(payload)
                self.assertEqual(len(payload["lines"]), 1)
        stream = online_asr._Transcript()
        stream.advance("After the meeting,", bytes(32000))
        pause = stream.advance("After the meeting,", bytes(40000))
        self.assertFalse(any(row["confirmed"] for _,row in pause))
        self.assertEqual(stream.advance("After the meeting, check the rail.", b"")[-1][1]["text"],
                         "After the meeting, check the rail.")
        self.assertTrue(online_asr.clause_end("the line is still open " * 20))

    async def test_screenshot_at_does_not_reach_mt_or_captions(self):
        srv = self.srv
        cases = [
            ("because like as an example, if uh we went back and looked at uh J unit tests and reporting, "
             "you know, if we said unlimited, that's you know, that's a tough engineering call, right?"),
            ("we'll call them infrastruct structure or SRE stable counterparts to be involved "
             "in vetting and looking at issues."),
        ]
        with patch.object(srv, "translate_one", AsyncMock(return_value="我们会查看相关问题。")):
            for src in cases:
                self.assertNotIn("自耦变压器", srv.build_prompt(src, "简体中文"))
                self.publish(self.row(src, True))
                await srv._finish_translations(self.state)
                self.assertNotIn("fact_warning", self.state.latest_payload["lines"][0])
        self.assertEqual(srv.mt_state.term_misses, 0)

    async def test_possessive_waits_for_its_noun_without_losing_final_words(self):
        stream = online_asr._Transcript()
        first = stream.advance("our", bytes(16000))
        self.assertFalse(first[-1][1]["confirmed"])
        pause = stream.advance("our", bytes(5 * 32000))
        self.assertFalse(any(row["confirmed"] for _, row in pause))
        self.assertEqual(stream.advance("our product team.", b"")[-1][1]["text"], "our product team.")
        tail = online_asr._Transcript()
        tail.advance("our", bytes(16000))
        self.assertTrue(tail.advance("our", b"")[-1][1]["confirmed"])
        idle = online_asr._Transcript()
        idle.advance("our", bytes(16000))
        self.assertTrue(any(row["confirmed"] for _, row in idle.advance("our", bytes(10*32000))))
        self.assertTrue(online_asr._Transcript().advance("Yes.", bytes(3200))[0][1]["confirmed"])

    async def test_glossary_route_validation_and_source_integrity(self):
        srv = self.srv
        snap = srv._get_glossary_snapshot()
        with patch.object(srv, "translate_one", AsyncMock(return_value="请检查投票率。")) as mt:
            self.publish(self.row("HSR.", True))
            await srv._finish_translations(self.state)
            self.assertIn("高速铁路", self.state.latest_payload["lines"][0]["translation"])
            self.assertEqual(mt.await_count, 0)
            self.assertEqual(await srv._render_clause("API", "简体中文", snap), "")
            self.assertEqual(await srv._render_clause("请检查无渣轨道。", "英语", snap), "请检查投票率。")
            self.assertIn("无砟轨道", mt.await_args.args[0])
            mt.reset_mock()
            self.publish(self.row("Please inspect the turnouts.", True))
            await srv._finish_translations(self.state)
            line = self.state.latest_payload["lines"][0]
            self.assertEqual(line["text"], "Please inspect the turnouts.")
            self.assertNotIn("fact_warning", line)
            self.assertEqual(srv.mt_state.term_misses, 1)
            self.publish(self.row("Please inspect the turnouts.", True))
            self.assertEqual(srv.mt_state.term_misses, 1)
            self.assertEqual(mt.await_count, 1)

    async def test_pretranslation_private_until_confirmation(self):
        srv = self.srv
        with patch.object(srv, "translate_one", AsyncMock(return_value="明天见。")) as mt:
            row = dict(self.row("See you tomorrow"), stable=True)
            self.publish(row)
            await asyncio.sleep(.02)
            self.assertEqual(mt.await_count, 1)
            self.assertFalse(self.state.latest_payload["lines"][0].get("translation"))
            self.assertFalse(srv.journal.all_records()[0]["dst"])
            lines = self.publish(self.row("See you tomorrow.", True))
            self.assertEqual(lines[0]["translation"], "明天见。")
            self.assertEqual(mt.await_count, 1)

    async def test_revised_amount_discards_speculation(self):
        srv = self.srv
        with patch.object(srv, "translate_one", AsyncMock(side_effect=["费用为五美元", "费用为五十美元"])) as mt:
            self.publish(dict(self.row("It costs five dollars"), stable=True))
            await asyncio.sleep(.02)
            self.assertEqual(mt.await_count, 1)
            self.publish(self.row("It costs fifty dollars.", True))
            await srv._finish_translations(self.state)
            self.assertEqual(srv.journal.all_records()[0]["dst"], "费用为五十美元")

    async def test_dual_tail_does_not_confirm_the_other_track(self):
        rows = self.publish(dict(self.row("I believe the price"), track="system"),
                            dict(self.row("先不要确认"), track="mic", speaker=8))
        self.assertEqual([r["confirmed"] for r in rows], [False, False])
        self.assertFalse(self.state.fixed_raw)
        self.assertFalse(self.state.inflight)

    async def test_channels_reject_live_switch_and_report_actual(self):
        import json
        srv = self.srv
        request = AsyncMock()
        request.json.return_value = {"channel_mode": "dual"}
        with patch.object(srv, "write_request_ok", return_value=True):
            with patch.object(srv, "sessions", 1):
                self.assertEqual((await srv.update_config(request)).status_code, 409)
            self.assertEqual((await srv.update_config(request)).status_code, 200)
            self.assertTrue(json.loads((await srv.health()).body)["dual_enabled"])
            self.assertEqual(json.loads((await srv.get_config()).body)["channel_mode"], "dual")
            request.json.return_value = {"channel_mode": "not-allowed"}
            self.assertEqual((await srv.update_config(request)).status_code, 400)

    async def test_adopt_inflight_once_and_skip_on_backpressure(self):
        srv = self.srv
        wait = asyncio.Event()

        async def slow(*args, **kwargs):
            await wait.wait()
            return "明天见。"

        with patch.object(srv, "translate_one", AsyncMock(side_effect=slow)) as mt:
            row = dict(self.row("See you tomorrow"), stable=True)
            self.state.congested = True
            self.publish(row)
            self.assertIsNone(self.state.early_task)
            self.state.congested = False
            self.publish(row)
            await asyncio.sleep(0)
            self.publish(self.row("See you tomorrow.", True))
            wait.set()
            await srv._finish_translations(self.state)
            self.assertEqual(mt.await_count, 1)
            self.assertEqual(srv.journal.all_records()[0]["dst"], "明天见。")

    async def test_stereo_separate_decoders_and_final_flush(self):
        self.assertTrue(hasattr(online_asr, "DualProcessor"))
        rec = Mock()
        rec.create_stream.side_effect = [Mock(), Mock()]
        rec.is_ready.return_value = False
        rec.get_result.side_effect = ["Good", "早上", "Good morning.", "早上好。"]
        p = online_asr.DualProcessor(rec)
        await p.process_audio((bytes(2048), bytes(2048)))
        await p.process_audio((b"", b""))
        frames = [x.to_dict()["lines"] async for x in await p.create_tasks()]
        self.assertEqual(rec.create_stream.call_count, 2)
        self.assertEqual([(r["track"], r["text"]) for r in frames[-1]],
                         [("system", "Good morning."), ("mic", "早上好。")])
        self.assertTrue(all(r["confirmed"] for r in frames[-1]))
