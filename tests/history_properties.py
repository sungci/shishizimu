"""Complement the property run with isolated historical failure families.
Run at repository root. No device capture, downloads or real process termination.
"""

import asyncio
import io
import itertools as it
import json
import os
import sys
import tempfile
import threading
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import desktop_app
import download_model
import start
from core import web_setup
from core.journal import LiveSessionJournal
from tests.caption_properties import check, properties, row, update
from tests.test_desktop_lifecycle import DesktopLifecycle
from tests.test_server_app import _load_server_module


def offline_download(tmp):
    # A server may advertise ranges but then answer each chunk with HTTP 200.
    for n, block in it.product((8, 9, 16, 17, 47), (2, 4, 7)):
        blob = bytes(range(n))

        class Response(io.BytesIO):
            status = 200
            headers = {"Content-Length": str(n), "Accept-Ranges": "bytes"}

            def geturl(self):
                return "https://example.invalid/fixture.gguf"

        with (
            patch("urllib.request.urlopen", side_effect=lambda *a, **kw: Response(blob)),
            patch.object(download_model, "_CHUNK_SIZE", block),
            patch.object(download_model, "_MULTIPART_MIN_BYTES", block),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            result = download_model.download_from_url(
                "test", Response().geturl(), tmp, f"fixture-{n}-{block}.gguf", workers=2
            )
        check(
            "D01_ignored_range",
            bool(result)
            and result.read_bytes() == blob
            and not result.with_suffix(".gguf.part.json").exists(),
            [n, block],
        )


def launch_and_capture(tmp):
    # Intercept ALL process-control calls. No PID is enumerated or signalled.
    for kind, change in it.product(
        ("python.exe", "llama-server.exe"), ("same", "reused", "missing", "legacy")
    ):
        p = tmp / "synthetic.json"
        pid = 999991
        ids = {pid: ("first", kind)}
        with (
            patch.object(start, "_process_identity", side_effect=ids.get),
            patch.object(start, "_kill_pid_tree") as killed,
            patch.object(start.time, "sleep"),
        ):
            start.record_managed_pids([pid], pid_file=p)
            if change == "legacy":
                p.write_text(json.dumps({"pids": [pid]}), encoding="utf8")
            elif change == "reused":
                ids[pid] = ("second", kind)
            elif change == "missing":
                ids.clear()
            actual = start.cleanup_stale_managed_pids(pid_file=p)
            check("S02_pid_reuse", actual == killed.call_count == int(change == "same"), [kind, change])
    for msg, code in it.product(
        (
            [],
            ["=== AUDIO DRAINED ==="],
            ['=== AUDIO INPUTS === {"system":"active"}'],
            ["=== AUDIO DRAINED ===", "[警告] 仍有 2 句没有译文，原文已保留。"],
        ),
        (0, 1, 2),
    ):
        fixture = DesktopLifecycle()
        fixture.setUp()
        try:
            app = fixture.managed_audio(msg, code)
            try:
                app.command("audio/stop", {})
                ok = True
            except desktop_app.AppError:
                ok = False
            expected = code == 0 and "=== AUDIO DRAINED ===" in msg
            check(
                "A04_switch_requires_drain",
                ok == expected and (app.state()["audio"] == "idle") == ok,
                [msg, code],
            )
        finally:
            fixture.doCleanups()
    for flags in it.permutations(
        (b"=== READY ===", b"[wait] subtitle service on :18007 ...", b"=== AUDIO DRAINED ===")
    ):
        fixture = DesktopLifecycle()
        fixture.setUp()
        try:
            app = fixture.running_app()
            app._audio_state, app._agent_proc = "starting", Mock()
            before = app.state()
            old = Mock(stdout=list(flags))
            old.wait.return_value = 0
            app._read_server(old, {})
            old.stdout = list(reversed(flags))
            event = threading.Event()
            app._read_agent(old, event)
            check(
                "S03_stale_events",
                event.is_set() and app.state() == before and not app._agent_proc.stdin.close.called,
                [f.decode() for f in flags],
            )
        finally:
            fixture.doCleanups()
    for preset, audio in it.product(("balanced", "fast", "accurate"), ("mic", "agent_mix", "mix")):
        cfg = dict(
            quality_preset=preset,
            audio_source=audio,
            asr_model="small",
            tier="1.8b",
            portable_mode=True,
            data_dir=str(tmp / "old"),
            install_dir=str(tmp / "new"),
        )
        saved = cfg.copy()
        form = web_setup.defaults(cfg, tmp / "new")
        check(
            "S04_moved_config",
            form["install_dir"] == form["data_dir"] == str((tmp / "new").resolve())
            and form["audio_source"] == audio
            and form["custom_asr"] == "x-asr-160" and form["custom_tier"] == "auto"
            and saved == cfg,
            [preset, audio],
        )


def frames(srv, tmp):
    for n in (1, 2, 5, 9, 31):
        for i in range(n):
            for field, value in (("text", "新版本"), ("speaker", 2), ("end", "21"),
                                 ("text", ""), ("speaker", -2), ("confirmed", False)):
                state = srv.SessionState()
                rows = [dict(row(j), confirmed=True) for j in range(n)]
                srv._update_frame(state, srv._prepare_frame(state, {"lines": rows}))
                rows[i][field] = value
                update = srv._prepare_frame(state, {"lines": rows})
                full = srv._prepare_frame(srv.SessionState(), {"lines": rows})
                def visible(lines):
                    return [(r["speaker"], r.get("text"), r.get("end"), r.get("confirmed")) for r in lines]
                check("W06_native_mutations", visible(state.fixed_lines + update["lines"]) == visible(full["lines"]),
                      [n, i, field, value])
    prompt = srv._SIMPLIFIED_ZH_PROMPT
    for n in range(10, len(prompt) + 1):
        echo = prompt[-n:]
        state = srv.SessionState()
        first = srv._prepare_frame(state, {"lines": [], "buffer_transcription": echo})
        second = srv._prepare_frame(state, {"lines": [dict(row(0), text=echo)]})
        text = "".join(x.get("text", "") for x in second["lines"])
        check("W07_prompt_echo", not first["buffer_transcription"] and text == echo, [n])
    for n in (1, 3, 5, 8):
        for failed in ("write", "rename"):
            j = LiveSessionJournal(tmp / f"split-{n}-{failed}.jsonl")
            j.upsert_payload_lines(j.next_session_epoch(), [row(i) for i in range(n)])
            before = j.all_records()
            j = LiveSessionJournal(j.path)
            try:
                with patch.object(
                    Path,
                    "rename" if failed == "rename" else "write_bytes",
                    side_effect=OSError("simulated"),
                ):
                    j.split()
                blocked = False
            except OSError:
                blocked = True
            check(
                "J06_failed_split",
                blocked
                and before == j.all_records() == LiveSessionJournal(j.path).all_records()
                and not j.list_parts(),
                [n, failed],
            )
    for n in (1, 5, 12):
        for tail in (b'{"k":', b"\xf0\x9f", b"not-json", b"[]"):
            j = LiveSessionJournal(tmp / f"torn-{n}-{tail.hex()}.jsonl")
            j.upsert_payload_lines(j.next_session_epoch(), [row(i) for i in range(n)])
            before = j.all_records()
            with j.path.open("ab") as dst:
                dst.write(tail)
            restored = LiveSessionJournal(j.path)
            restored.upsert_payload_lines(restored.next_session_epoch(), [row(999)])
            check(
                "J07_torn_write", LiveSessionJournal(j.path).all_records()[:-1] == before, [n, tail.hex()]
            )


async def translation(srv, tmp):
    # Complete real tasks in different orders while the journal generation changes.
    for order in it.permutations(range(3)):
        state = srv.SessionState(epoch=srv.journal.next_session_epoch())
        rows = [row(i) for i in range(4)]
        update(srv, state, rows, [], {})
        gates = [asyncio.Event() for _ in rows]

        async def translate(src, *args, **kwargs):
            i = next(k for k, x in enumerate(rows) if x["text"] == src)
            await gates[i].wait()
            return "result " + str(i)

        with patch.object(srv, "translate_one", translate), patch.object(srv, "ASR_REFINE", False):
            tasks = []
            for i in range(3):
                ctx = srv._build_task_context(
                    rows[i],
                    i,
                    rows[i]["text"],
                    srv._get_glossary_snapshot(),
                    srv.TARGET_LANG_FULL,
                    is_committed=True,
                )
                tasks.append(srv._launch_translation(rows[i]["text"], state, ctx=ctx))
            await asyncio.sleep(0)
            for i in order:
                gates[i].set()
                await tasks[i]
                srv._update_frame(state, srv._refresh_frame(state))
                check(
                    "T09_reordered_translation",
                    all(
                        not x.get("translation") or x["translation"] == "result " + str(k)
                        for k, x in enumerate(state.latest_payload["lines"])
                    ),
                    [order, i],
                )
            check(
                "T10_all_matched",
                all(
                    x.get("translation") == "result " + str(k)
                    for k, x in enumerate(state.latest_payload["lines"][:3])
                ),
                list(order),
            )
    for n in (1, 2, 5, 8):
        state = srv.SessionState(epoch=srv.journal.next_session_epoch())

        async def delayed(*args, **kw):
            await asyncio.sleep(0)
            return "obsolete"

        with patch.object(srv, "translate_one", delayed):
            tasks = []
            for i in range(n):
                src = row(i)["text"]
                ctx = srv._build_task_context(
                    row(i), i, src, srv._get_glossary_snapshot(), srv.TARGET_LANG_FULL, is_committed=True
                )
                tasks.append(srv._launch_translation(src, state, ctx=ctx, allow_refine=False))
            await asyncio.sleep(0)
            with patch.object(srv, "_journal_revision", srv._journal_revision + 1):
                await asyncio.gather(*tasks)
        check(
            "T11_invalidate_after_clear",
            not state.text_translations and not state.finalized_results and not state.scheduled,
            n,
        )


def evaluate():
    properties.clear()
    with tempfile.TemporaryDirectory(prefix="caption-regression-") as folder:
        tmp = Path(folder)
        with patch.dict(
            os.environ, {"LIVE_JOURNAL_FILE": str(tmp / "temporary.jsonl"), "HF_HUB_OFFLINE": "1"}
        ):
            srv = _load_server_module()
            srv.FAST_LIVE = True
            srv.TARGET_LANG_FULL = "英语"
            srv.ASR_LANG = "auto"
            offline_download(tmp)
            launch_and_capture(tmp)
            frames(srv, tmp)
            asyncio.run(translation(srv, tmp))
    return dict(properties)


def main():
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
    return int(any(item["failures"] for item in properties.values()))


if __name__ == "__main__":
    raise SystemExit(main())
