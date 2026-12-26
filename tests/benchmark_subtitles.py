"""Local replay benchmark. Run python -m tests.benchmark_subtitles, no model required."""
import asyncio
import json
from importlib.util import find_spec
import os
import statistics
import tempfile
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

from tests.test_server_app import _load_server_module


def replay(srv, count, *, include_wlk=False, samples=60, scenario="tail"):
    """Measure a changing final line after the previous translations have settled."""
    if hasattr(srv.journal, "start_recording"):
        epoch = srv.journal.start_recording()
        try:
            _measure(srv, count, epoch, include_wlk, samples, scenario)
        finally:
            srv.journal.end_recording()
    else:
        _measure(srv, count, srv.journal.next_session_epoch(), include_wlk, samples, scenario)


def _measure(srv, count, epoch, include_wlk, samples, scenario):
    state = srv.SessionState(epoch=epoch)
    ws = SimpleNamespace(query_params={"delta": "1"})
    lines = [dict(speaker=1, start=str(i * 3), end=str(i * 3 + 2),
                  text=f"第{i}项施工进度已确认，请各部门下周三提交报告。") for i in range(count)]
    incremental = hasattr(srv, "_prepare_frame")
    if include_wlk:
        from core.wlk_compat import FrameReader
        from whisperlivekit.timed_objects import FrontData, Segment
        response = FrontData(lines=[Segment(start=float(row["start"]), end=float(row["end"]),
                                            speaker=1, text=row["text"]) for row in lines])
        lines = response.to_dict()["lines"]
        reader = FrameReader() if incremental else None
    for i, row in enumerate(lines[:-1]):
        if scenario == "gap" and i == 2:
            continue
        key = (srv.TARGET_LANG_FULL, srv._stable_line_id(row, i))
        srv._store_finalized(state, key, src=row["text"], same_lang=False,
                             translation="Please submit your reports next Wednesday.")
    timings = []
    rendered = []
    for i in range(samples + 5):
        text = lines[-1]["text"] + str(i)
        if include_wlk:
            response.lines[-1].text = text
            if scenario == "timestamp":
                response.lines[-2].end = (count - 2) * 3 + 1 + i % 2
            elif scenario == "text":
                response.lines[-2].text = lines[-2]["text"] + str(i % 2) + "。"
        else:
            frame = {"lines": [row.copy() for row in lines]}
            frame["lines"][-1]["text"] = text
            if scenario == "timestamp":
                frame["lines"][-2]["end"] = str((count - 2) * 3 + 1 + i % 2)
            elif scenario == "text":
                frame["lines"][-2]["text"] = lines[-2]["text"] + str(i % 2) + "。"
        start = perf_counter_ns()
        if include_wlk:
            frame = reader.read(response) if incremental else response.to_dict()
        if incremental:
            offset = srv._update_frame(state, srv._prepare_frame(state, frame))
            assert offset is not None
            wire = srv._wire_frame(ws, state.latest_payload, offset)
        else:
            srv.postprocess_payload(frame)
            srv.fill_translations(frame, state)
            srv._payload_signature(frame)
            srv.journal.upsert_payload_lines(state.epoch, frame["lines"])
            wire = frame
        data = json.dumps(wire, ensure_ascii=False, separators=(",", ":")).encode()
        elapsed = (perf_counter_ns() - start) / 1e6
        if i >= 5:
            timings.append(elapsed)
        rendered[wire.get("lines_from", 0):] = wire["lines"]
        assert len(rendered) == count and rendered[-1]["text"] == text
    for i, row in enumerate(rendered[:-1]):
        if (scenario == "gap" and i == 2) or (scenario == "text" and i == count - 2):
            assert not row.get("translation")
        else:
            assert row["translation"] == "Please submit your reports next Wednesday."
    assert srv.journal.all_records()[-1]["src"] == text
    print(f"{scenario:10} WLK={include_wlk!s:5} rows={count:4} P50={statistics.median(timings):8.3f} ms "
          f"P95={sorted(timings)[int(0.95 * samples) - 1]:8.3f} ms bytes={len(data)}", flush=True)


async def replay_backfill(srv):
    """Time from translation availability through JSON encoding, without a network or model."""
    epoch = srv.journal.start_recording()
    state = srv.SessionState(epoch=epoch)
    rows = [dict(speaker=1, start=str(i * 3), end=str(i * 3 + 2),
                 text=f"第{i}项施工进度已确认，请各部门下周三提交报告。") for i in range(1200)]
    holes = range(2, 27)
    for i, row in enumerate(rows):
        if i in holes:
            state.scheduled.add(srv._text_cache_key(row["text"]))
        elif i == len(rows) - 1:
            state.remember(srv._text_cache_key(row["text"]), "Already translated.")
        else:
            key = (srv.TARGET_LANG_FULL, srv._stable_line_id(row, i))
            srv._store_finalized(state, key, src=row["text"], same_lang=False, translation="Already translated.")
    srv._update_frame(state, srv._prepare_frame(state, {"lines": rows.copy()}))
    rendered = state.latest_payload["lines"].copy()
    received, stop = asyncio.Event(), asyncio.Event()
    timings, sizes = [], []

    class Socket:
        query_params = {"delta": "1", "patches": "1"}

        async def send_json(self, frame):
            data = json.dumps(frame, ensure_ascii=False, separators=(",", ":")).encode()
            timings.append((perf_counter_ns() - start) / 1e6)
            sizes.append(len(data))
            for index, item in frame.get("line_edits", []):
                rendered[index] = item
            rendered[frame.get("lines_from", 0):] = frame["lines"]
            received.set()

    task = asyncio.create_task(srv.flusher(state, Socket(), stop))
    try:
        await asyncio.sleep(0)
        for i in holes:
            row = rows[i]
            key = (srv.TARGET_LANG_FULL, srv._stable_line_id(row, i))
            srv._store_finalized(state, key, src=row["text"], same_lang=False, translation=f"Late result {i}.")
            state.scheduled.discard(srv._text_cache_key(row["text"]))
            start = perf_counter_ns()
            state.dirty.set()
            await asyncio.wait_for(received.wait(), 2)
            received.clear()
            assert rendered == state.latest_payload["lines"] and rendered[i]["translation"] == f"Late result {i}."
        assert not state.inflight, "the replay must not start any real translation requests"
        records = srv.journal.all_records()[-len(rows):]
        assert all(records[i]["dst"] == f"Late result {i}." for i in holes)
        print(f"backfill   updates={len(holes)} P50={statistics.median(timings):.3f} ms "
              f"P95={sorted(timings)[23]:.3f} ms median_bytes={statistics.median(sizes)}")
    finally:
        stop.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        srv.journal.end_recording()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["LIVE_JOURNAL_FILE"] = str(Path(tmp) / "replay.jsonl")
        srv = _load_server_module()
        # This fixture has one long sentence per row. The fast preset can
        # split each one into several valid rows. pending_replay covers that preset.
        srv.FAST_LIVE = False
        for count in (10, 300, 1200):
            replay(srv, count)
        for scenario in ("timestamp", "text", "gap"):
            replay(srv, 1200, scenario=scenario)
        # Current X-ASR installs do not require the legacy WLK adapter.
        if find_spec("whisperlivekit") is not None:
            for scenario in ("tail", "timestamp", "text", "gap"):
                replay(srv, 1200, include_wlk=True, scenario=scenario)
        if hasattr(srv.journal, "start_recording"):
            asyncio.run(replay_backfill(srv))


if __name__ == "__main__":
    main()
