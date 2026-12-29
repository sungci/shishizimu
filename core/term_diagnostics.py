"""Local, bounded term decisions. Only identifiers of dictionary entries leave the task.

The latency worker owns disk I/O. An asyncio task owns its decision object,
including during concurrent translation of the other track. Display events are
measured when the server prepares the visible row, before browser rendering.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import blake2s
import json
import threading
import time


_ACTIVE = ContextVar("term_decision", default=None)
_WRITER = threading.Lock()
_STAGES = frozenset(("phonetic", "phonetic_final", "match", "prompt", "context", "translation"))
_REASONS = frozenset("""
    accepted ambiguous collision conflict no_evidence protected veto candidate
    prepared injected budget compound overlap inherited suppressed reordered cached direct
    changed unchanged confirmed empty hypothesis request
""".split())


def identifier(value):
    """Stable lookup key for a dictionary headword, not for a raw source span."""
    return blake2s(value.encode("utf8", errors="replace"), digest_size=8).hexdigest() if value else ""


def active():
    return _ACTIVE.get() is not None


def note(stage, reason, target=""):
    record = _ACTIVE.get()
    if record is None or stage not in _STAGES or reason not in _REASONS:
        return
    if reason == "prepared":
        record["_hints"].append(identifier(target))
        return
    if reason == "request":
        record["requests"] += 1
        hints, local = record["_hints"], record["_local"]
        for code in hints:
            _add(record, "prompt", "injected", code)
        if local is not None:
            for code in hints:
                if code not in local:
                    _add(record, "context", "inherited", code)
            for code in local:
                if code not in hints:
                    _add(record, "context", "suppressed", code)
            if hints != local and set(hints) == set(local):
                _add(record, "context", "reordered", "")
        record["_hints"], record["_local"] = [], None
        return
    _add(record, stage, reason, identifier(target))


@contextmanager
def local_comparison():
    """Compare only complete final hints after overlap selection and prompt budgeting."""
    record = _ACTIVE.get()
    if record is None or record["phase"] != "final":
        yield False
        return
    comparison = dict(events=[], _hints=[])
    token = _ACTIVE.set(comparison)
    try:
        yield True
        record["_local"] = comparison["_hints"]
    finally:
        _ACTIVE.reset(token)


def _add(record, stage, reason, code):
    events = record["events"]
    item = [stage, reason, code]
    if item in events:
        return
    # Reserve space for actual hints even when many candidates are rejected.
    if len(events) >= (48 if stage in ("prompt", "context") else 24):
        record["truncated"] = True
        return
    events.append(item)


def _track(track):
    return track if track in ("mic", "system") else "other"


@contextmanager
def decision(sink, phase, idx, track, snapshot, revision=0):
    if sink is None:
        yield
        return
    entries = getattr(snapshot, "entries", ())
    recent = getattr(entries, "recent", ()) or ()
    record = dict(phase="final" if phase == "final" else "preview",
                  track=_track(track), row=idx if type(idx) is int else -1,
                  glossary=identifier(getattr(snapshot, "cache_version", "")),
                  context=sum(k.startswith("@") and v > 0 for k, v in recent),
                  revision=revision if type(revision) is int else 0,
                  requests=0, events=[], _hints=[], _local=None)
    token = _ACTIVE.set(record)
    try:
        yield
    except BaseException:
        record["interrupted"] = True
        raise
    finally:
        _ACTIVE.reset(token)
        record.pop("_local")
        for code in record.pop("_hints"):
            _add(record, "prompt", "prepared", code)
        if record["phase"] == "final" or record["events"] or record["requests"] or record.get("interrupted"):
            sink.append(record)


class Sink:
    limit = 4 * 1024 * 1024

    def __init__(self, directory, session):
        self.path = directory / "terms.jsonl"
        self.session = session
        self._pending = deque(maxlen=512)
        self._lock = threading.Lock()
        self._dropped = 0
        self._seen = OrderedDict()

    def append(self, record):
        record.update(session=self.session, utc_ms=time.time_ns() // 1_000_000)
        with self._lock:
            if len(self._pending) == self._pending.maxlen:
                self._dropped += 1
            self._pending.append(record)

    def published(self, row, line, revision, degraded=False):
        """No text retention. Independent first-source, first-translation and seal clocks."""
        if line.get("speaker") == -2 or not line.get("text") or "confirmed" not in line:
            return
        track = _track(line.get("track"))
        key = (revision, row, track, line.get("start"))
        now = time.monotonic_ns() // 1_000_000
        if key not in self._seen:
            self._seen[key] = dict(start=now)
            if len(self._seen) > 128:
                self._seen.popitem(last=False)
        state = self._seen[key]
        confirmed = line.get("confirmed")
        if confirmed and "seal" not in state:
            state["seal"] = now
        preview = line.get("preview") or {}
        draft = (not confirmed and not degraded and not line.get("same_lang") and
                 preview.get("translation") and preview.get("text") and
                 line["text"].strip().startswith(preview["text"].strip()))
        final = confirmed and line.get("translation")
        times = {}
        if (draft or final) and "first" not in state:
            state["first"] = now
            times["first_mt_ms"] = now - state["start"]
        if final and "final" not in state:
            state["final"] = now
            times["after_seal_ms"] = now - state["seal"]
        if times:
            self.append(dict(phase="display", track=track, row=row, revision=revision, **times))

    def flush(self):
        # Only the existing latency worker calls this. A slow filesystem
        # cannot hold up either the decoder or the translation event loop.
        with self._lock:
            if not self._pending:
                return
            batch = self._pending
            self._pending = deque(maxlen=batch.maxlen)
            if self._dropped:
                batch[0]["dropped"] = self._dropped
                self._dropped = 0
        data = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in batch).encode("ascii")
        try:
            with _WRITER:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self.path.exists() and self.path.stat().st_size + len(data) > self.limit:
                    self.path.replace(self.path.with_suffix(".previous.jsonl"))
                with self.path.open("ab") as out:
                    out.write(data)
        except OSError:
            with self._lock:
                self._dropped += len(batch) + batch[0].get("dropped", 0)
