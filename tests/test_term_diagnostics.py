"""Receipt of actual hints and timing without duplicating a user's transcript."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, AsyncMock

from core import latency
from tests.test_server_app import _load_server_module


class TermDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = patch.dict(os.environ, CAPTION_DIAG_DIR=directory.name, MT_STREAMREVISE="1",
                         LIVE_JOURNAL_FILE=str(self.root / "journal.jsonl"), GLOSSARY="铁道工程")
        env.start()
        self.addCleanup(env.stop)

    async def flushed(self):
        # Closing a live trace deliberately never waits on slow Windows counters
        # beyond 250 ms. Wait for the worker's final write in this test only.
        for _ in range(150):
            path = self.root / "terms.jsonl"
            if path.is_file() and path.stat().st_size:
                return self.rows()
            await asyncio.sleep(.025)
        self.fail("diagnostics did not drain")

    def rows(self):
        path = self.root / "terms.jsonl"
        self.assertTrue(path.exists())
        raw = path.read_text("ascii")
        for value in ("secret42", "CONFIDENTIAL", "private", "rolling stock", "机车车辆"):
            self.assertNotIn(value, raw)
        return [json.loads(r) for r in raw.splitlines()]

    async def test_actual_prompt_and_publication(self):
        s = _load_server_module()
        s._mt_client = object()
        s.TARGET_LANG_FULL = "双语互译"
        state = s.SessionState(epoch=91)
        text = "The depot inspects the rolling stock CONFIDENTIAL secret42."
        def publish(confirmed):
            line = dict(start="0:00:03", end="0:00:06", text=text, speaker=1, confirmed=confirmed,
                        track="system", stable=True)
            s._update_frame(state, s._prepare_frame(state, dict(lines=[line])))
            s.schedule_translations(state.active_frame(), state, speech_offset=state.fixed_speech)
        with latency.LatencyTrace("engine", session=91), patch.object(
                s, "_mt_completion", AsyncMock(return_value="机车车辆 private")) as mt:
            publish(False)
            await asyncio.gather(*state.revision_tasks)
            s._update_frame(state, s._refresh_frame(state))
            publish(True)
            await asyncio.gather(*state.inflight)
            s._update_frame(state, s._refresh_frame(state))
        self.assertEqual(mt.await_count, 2)
        self.assertIn("机车车辆", mt.await_args.args[0]["messages"][0]["content"])
        rows = await self.flushed()
        events = [r for r in rows if r["phase"] == "final"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["track"], "system")
        self.assertEqual(events[0]["session"], 91)
        self.assertEqual(events[0]["row"], 0)
        self.assertEqual(events[0]["requests"], 1)
        self.assertIn(["prompt", "injected", s.term_diagnostics.identifier("机车车辆")], events[0]["events"])
        self.assertTrue(any(r["phase"] == "preview" for r in rows))
        self.assertTrue(any("first_mt_ms" in r for r in rows if r["phase"] == "display"))

    async def test_private_and_task_local(self):
        self.assertTrue(hasattr(latency.LatencyTrace("engine"), "terms"))
        from core import term_diagnostics as td
        async def action(i):
            with td.decision(latency.current().terms, "final", i, "system" if i else "mic", None):
                await asyncio.sleep(0)
                td.note("phonetic_final", "conflict", "secret42"+str(i))
                td.note("private", "CONFIDENTIAL", "private")
        with latency.LatencyTrace("engine", session=22):
            await asyncio.gather(action(0), action(1))
        rows = await self.flushed()
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertEqual(r["events"], [["phonetic_final", "conflict", td.identifier("secret42"+str(r["row"]))]])

    async def test_bounded_and_disable(self):
        tr = latency.LatencyTrace("engine", enabled=False)
        self.assertTrue(hasattr(tr, "terms"))
        self.assertIsNone(tr.terms)
        self.assertIsNone(latency.LatencyTrace("capture").terms)
        from core import term_diagnostics as td
        sink = td.Sink(self.root, 3)
        for i in range(800):
            with td.decision(sink, "final", i, "secret42", None):
                td.note("match", "veto", "private")
        self.assertFalse((self.root/"terms.jsonl").exists())
        sink.flush()
        rows = await self.flushed()
        self.assertLessEqual(len(rows), 512)
        self.assertGreater(sum(x.get("dropped", 0) for x in rows), 0)
        sink.limit = 1
        with td.decision(sink, "final", 0, "system", None):
            pass
        sink.flush()
        self.assertTrue((self.root/"terms.previous.jsonl").exists())
        self.assertEqual(len(self.rows()), 1)

    async def test_queue_cancel_is_not_an_injected_hint(self):
        from core import term_diagnostics as td, glossary
        sink = td.Sink(self.root, 4)
        with self.assertRaises(asyncio.CancelledError):
            with td.decision(sink, "preview", 3, "mic", None):
                glossary.format_terms_prompt([dict(src="过梁", dst="lintel")], "中文")
                raise asyncio.CancelledError()
        sink.flush()
        record = self.rows()[0]
        self.assertTrue(record["interrupted"])
        self.assertEqual(record["requests"], 0)
        self.assertNotIn(["prompt", "injected", td.identifier("过梁")], record["events"])

    async def test_context_means_change_to_the_sent_prompt(self):
        from core import term_diagnostics as td, glossary
        from core.term_context import scope
        from dataclasses import replace
        s = _load_server_module()
        snap = s._get_glossary_snapshot()
        sink = td.Sink(self.root, 4)
        snap = replace(snap, entries=scope(snap.entries, recent=(("@机车车辆",4),)))
        with td.decision(sink, "final", 3, "system", snap):
            prompt = s.get_terms_prompt("Most of this stock is in regular service.", "中文",
                                        snapshot=snap, correct=False)
            td.note("translation", "request")
        self.assertIn("机车车辆", prompt)
        with td.decision(sink, "final", 4, "system", snap):
            s.get_terms_prompt("The rolling stock is in regular service.", "中文",
                               snapshot=snap, correct=False)
            td.note("translation", "request")
        sink.flush()
        first, second = self.rows()
        self.assertIn(["context","inherited",td.identifier("机车车辆")], first["events"])
        self.assertNotIn(["context","inherited",td.identifier("机车车辆")], second["events"])

    async def test_clear_and_restart_separate_revisions(self):
        from core import term_diagnostics as td
        sink = td.Sink(self.root, 12)
        for revision in [3,4]:
            sink.published(0, dict(track="mic", speaker=1, text="secret42", start="0:00:00",
                                   confirmed=True, translation="private"), revision)
        sink.flush()
        self.assertEqual([q.get("revision") for q in self.rows()],[3,4])
