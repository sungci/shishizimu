"""Reproduce display-path CPU cost. Synthetic input, no live meeting and no model.
Run at repo root with python -B -X utf8 <this file> [--wlk] [--samples 60].
"""

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns as clock
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_server_app import _load_server_module


def p(values, q):
    return round(sorted(values)[math.ceil(len(values) * q) - 1] / 1_000_000, 4)


def measure(srv, pending, samples, wlk, *, mid=False):
    count = 1200
    raw = [
        dict(speaker=1, text=f"现场报告第{i}项已经确认。", start=str(i * 3), end=str(i * 3 + 2))
        for i in range(count)
    ]
    if wlk:
        from whisperlivekit.timed_objects import FrontData, Segment

        feed = FrontData(
            lines=[
                Segment(start=float(row["start"]), end=float(row["end"]), speaker=1, text=row["text"])
                for row in raw
            ]
        )
        raw = feed.to_dict()["lines"]
        reader = srv.FrameReader()
    holes = set(range(3, 3 + pending) if mid else range(count - 1 - pending, count - 1))
    st = srv.SessionState(epoch=srv.journal.start_recording())
    try:
        ws = SimpleNamespace(query_params={"delta": "1", "patches": "1"})
        for i, ln in enumerate(raw[:-1]):
            if i not in holes:
                srv._store_finalized(
                    st,
                    (srv.TARGET_LANG_FULL, srv._stable_line_id(ln, i)),
                    src=ln["text"],
                    same_lang=False,
                    translation="Confirmed.",
                )
        durations = []
        screen = []
        for k in range(6 + samples):
            text = f"本次记录第{k}项"
            if wlk:
                feed.lines[-1].text = text
            else:
                frame = dict(lines=raw[:-1] + [dict(raw[-1], text=text)])
            begin = clock()
            if wlk:
                frame = reader.read(feed)
            serialized = clock()
            prepared = srv._prepare_frame(st, frame)
            ready = clock()
            edits = []
            old = len(st.fixed_lines)
            start = srv._update_frame(st, prepared, edits=edits)
            updated = clock()
            if start is None:
                raise AssertionError("changed source missing from update")
            wire = srv._wire_frame(ws, st.latest_payload, start, edits=edits, tail_from=old)
            data = json.dumps(wire, ensure_ascii=False, separators=(",", ":")).encode()
            end = clock()
            if k >= 6:
                durations.append(
                    (serialized - begin, ready - serialized, updated - ready, end - updated, end - begin)
                )
            # Decode JSON independently. A fast run with a wrong frame is invalid.
            msg = json.loads(data)
            for i, item in msg.get("line_edits", []):
                screen[i] = item
            screen[msg.get("lines_from", 0) :] = msg["lines"]
            if len(screen) != count or screen != st.latest_payload["lines"] or screen[-1]["text"] != text:
                raise AssertionError("client does not match authoritative display")
        records = srv.journal.all_records()[-count:]
        if len(records) != count or records[-1]["src"] != text:
            raise AssertionError("wrong journal tail")
        for i, rec in enumerate(records[:-1]):
            if rec["src"] != raw[i]["text"] or rec["dst"] != ("" if i in holes else "Confirmed."):
                raise AssertionError(f"wrong saved row {i}")
        cols = list(zip(*durations))
        return dict(
            samples=samples,
            rows=count,
            pending=pending,
            location="middle" if mid else "tail",
            total_p50_ms=p(cols[-1], 0.5),
            total_p95_ms=p(cols[-1], 0.95),
            stage_median_ms=dict(
                zip(
                    ("frame_reader", "prepare", "update", "encode"),
                    [round(statistics.median(c) / 1e6, 4) for c in cols[:-1]],
                )
            ),
            sent=len(wire["lines"]),
            wire_bytes=len(data),
        )
    finally:
        srv.journal.end_recording()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=60)
    ap.add_argument("--wlk", action="store_true")
    args = ap.parse_args()
    if args.samples < 1:
        ap.error("samples must be positive")
    with tempfile.TemporaryDirectory(prefix="caption-perf-") as tmp:
        os.environ.update(
            LIVE_JOURNAL_FILE=str(Path(tmp) / "synthetic.jsonl"), FAST_LIVE="1", HF_HUB_OFFLINE="1"
        )
        srv = _load_server_module()
        srv.FAST_LIVE = True
        result = [
            measure(srv, n, args.samples, args.wlk, mid=m)
            for n, m in [(0, False), (25, True), (25, False), (300, False), (1199, False)]
        ]
        print(json.dumps(dict(wlk=args.wlk, results=result), indent=2))


if __name__ == "__main__":
    main()
