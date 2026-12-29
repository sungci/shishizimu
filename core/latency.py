"""Per-session, numeric-only latency diagnostics. Never write from a media thread."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import threading
import time


_TIMINGS = frozenset("""
    capture_read_system capture_read_mic capture_read_total capture_send pacer_wait
    web_buffer_ms web_send_gap_ms
    asr_decode_system asr_decode_mic asr_decode_mono asr_thread
    preprocess_mic preprocess_main speaker_feed speaker_assign enqueue
    mt_wait mt_preview mt_final frame_lock frame_prepare frame_update journal
    send_source send_viewers mt_headers mt_first_text mt_output mt_fragment_gap
""".split())
_GAUGES = frozenset("""
    dual stereo asr_step_ms mt_vulkan mt_streamrevise denoise agc
    queue congested mt_inflight watchers speaker_enabled speaker_onnx
""".split())
_HARDWARE = {"ac_online", "cpu_load_pct", "cpu_effective_mhz", "cpu_p_load_pct", "cpu_e_load_pct"}
_WRITE_LOCK = threading.Lock()


def _number(value):
    return type(value) in (int, bool) or (type(value) is float and math.isfinite(value))


_DECODES = frozenset(("asr_decode_system", "asr_decode_mic", "asr_decode_mono"))


def _clock_ns(name):
    try:
        return getattr(time, name)()
    except (AttributeError, OSError, NotImplementedError):
        return None


class LatencyTrace:
    """Aggregate into fixed-size counters. Both audio lanes share one 16 kHz clock."""
    interval = 5.0
    limit = 4 * 1024 * 1024

    def __init__(self, component, session=0, *, enabled=True, scheduler=None):
        if component not in ("engine", "capture"):
            raise ValueError("unknown component")
        folder = enabled and os.environ.get("CAPTION_DIAG_DIR")
        self.path = Path(folder) / f"latency-{component}.jsonl" if folder else None
        self.engine = component == "engine"
        self.terms = None
        if self.engine and self.path:
            from .term_diagnostics import Sink
            self.terms = Sink(self.path.parent, session if type(session) is int else 0)
        self._scheduler = scheduler if self.engine else None
        self.session = session if type(session) is int else 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._worker = self._token = None
        self._start = self._window = time.monotonic_ns()
        self._stages = {}
        self._slowest = None
        self._busy = {}
        self._gauges = {}
        self._peaks = {}
        self._last = {}
        names = ("received", "dequeued", "decoded") if self.engine else ("captured", "sent")
        self._totals = dict.fromkeys(names, 0)
        self._first, self._last_stage = names[0], names[-1]
        self._peak_pending = self._peak_waiting = 0

    def __bool__(self):
        return self.path is not None

    def start(self):
        if self.path:
            self._token = _CURRENT.set(self)
            worker = threading.Thread(target=self._run, name="caption-latency", daemon=True)
            try:
                worker.start()
                self._worker = worker
            except (OSError, RuntimeError):
                self.path = None
        return self

    __enter__ = start

    def close(self):
        if self._token is not None:
            _CURRENT.reset(self._token)
            self._token = None
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=0.25)
            self._worker = None

    def __exit__(self, *_):
        self.close()

    def _record(self, key, ms):
        stats = self._stages.get(key)
        if stats is None:
            self._stages[key] = [1, ms, ms]
        else:
            stats[0] += 1
            stats[1] += ms
            stats[2] = max(stats[2], ms)

    def observe(self, key, ms):
        if self.path and key in _TIMINGS and _number(ms) and ms >= 0:
            with self._lock:
                self._record(key, ms)

    @contextmanager
    def span(self, key):
        """Include work still blocked at sampling time, even inside a stalled event loop."""
        if not self.path or key not in _TIMINGS:
            yield
            return
        handle = object()
        start = time.monotonic_ns()
        with self._lock:
            self._busy[handle] = (key, start)
        native = key in _DECODES
        if native:
            cpu = _clock_ns("thread_time_ns")
            process = _clock_ns("process_time_ns")
            before = self._scheduler.location() if self._scheduler else None
        try:
            yield
        finally:
            end = time.monotonic_ns()
            if native:
                after = self._scheduler.location() if self._scheduler else None
                process_end = _clock_ns("process_time_ns")
                cpu_end = _clock_ns("thread_time_ns")
            with self._lock:
                del self._busy[handle]
                elapsed = (end - start) / 1e6
                self._record(key, elapsed)
                if native:
                    sample = {"wall": elapsed}
                    if cpu is not None and cpu_end is not None and cpu_end >= cpu:
                        caller = (cpu_end - cpu) / 1e6
                        # Coarse CPU clocks can exceed wall time by one tick. A gap may
                        # include preemption, synchronisation and waiting for workers.
                        sample["caller_cpu"] = caller
                        sample["gap"] = max(0., elapsed - caller)
                        self._record("asr_call_cpu", caller)
                        self._record("asr_call_gap", sample["gap"])
                        if process is not None and process_end is not None and process_end >= process:
                            # All other threads in this process, not just ORT workers.
                            sample["other_cpu"] = max(0., (process_end - process) / 1e6 - caller)
                            self._record("asr_call_other_cpu", sample["other_cpu"])
                    if self._slowest is None or elapsed > self._slowest["wall"]:
                        self._slowest = sample
                    # Endpoints describe the caller only, not worker residency.
                    if before and after:
                        label = before + after if before == after else "cross"
                        self._record("asr_call_" + label, elapsed)

    def gauge(self, key, value):
        if self.path and key in _GAUGES and _number(value):
            with self._lock:
                self._gauges[key] = value
                if key in ("queue", "congested", "mt_inflight"):
                    self._peaks[key] = max(self._peaks.get(key, value), value)

    def add_audio(self, key, samples):
        if not self.path or key not in self._totals or type(samples) is not int or samples <= 0:
            return
        with self._lock:
            totals = self._totals
            totals[key] += samples
            self._last[key] = time.monotonic_ns()
            if key == self._first:
                self._peak_pending = max(self._peak_pending, totals[key] - totals[self._last_stage])
                if self.engine:
                    self._peak_waiting = max(self._peak_waiting, totals[key] - totals["dequeued"])

    def snapshot(self):
        with self._lock:
            now = time.monotonic_ns()
            totals = self._totals.copy()
            pending = max(0, totals[self._first] - totals[self._last_stage])
            row = dict(self._gauges)
            row.update({"peak_" + k: v for k, v in self._peaks.items()})
            self._peaks.clear()
            row.update(pending_ms=pending / 16, peak_pending_ms=self._peak_pending / 16)
            self._peak_pending = pending
            if self.engine:
                waiting = max(0, totals["received"] - totals["dequeued"])
                row.update(waiting_ms=waiting / 16, peak_waiting_ms=self._peak_waiting / 16)
                self._peak_waiting = waiting
            last, active = self._last.copy(), list(self._busy.values())
            stages, self._stages = self._stages, {}
            slowest, self._slowest = self._slowest, None
            window, self._window = self._window, now
        if slowest is not None:
            row["asr_slowest_ms"] = {k: round(v, 3) for k, v in slowest.items()}
        busy = {}
        for key, start in active:
            busy[key] = max(busy.get(key, 0), (now - start) // 1_000_000)
        if self._scheduler:
            row.update(self._scheduler.metrics())
        row.update(pid=os.getpid(), session=self.session, utc_ms=time.time_ns() // 1_000_000,
                   monotonic_ms=now // 1_000_000, elapsed_ms=(now - self._start) // 1_000_000,
                   window_ms=(now - window) // 1_000_000, busy_ms=busy,
                   totals_ms={k: v / 16 for k, v in totals.items()},
                   since_ms={k: (now - v) // 1_000_000 for k, v in last.items()},
                   timings_ms={k: dict(n=n, avg=round(total / n, 3), max=round(top, 3))
                               for k, (n, total, top) in stages.items()})
        return row

    def _write(self, final, hardware):
        try:
            row = self.snapshot()
            row["final"] = final
            row.update({k: v for k, v in hardware.items() if k in _HARDWARE and _number(v)})
            data = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")
            with _WRITE_LOCK:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self.path.exists() and self.path.stat().st_size + len(data) > self.limit:
                    self.path.replace(self.path.with_suffix(".previous.jsonl"))
                with self.path.open("ab") as out:
                    out.write(data)
        except (OSError, ValueError, TypeError, OverflowError):
            # Disk full, read-only volume or unusable sample must not affect recording.
            return

    def _run(self):
        hardware = None
        if self.engine:
            try:
                from .latency_hardware import HardwareSampler
                types = self._scheduler.processor_types() if self._scheduler else None
                hardware = HardwareSampler(types)
                hardware.sample()  # Prime interval counters off the audio/event loop.
            except (ImportError, AttributeError, OSError, RuntimeError, ValueError):
                hardware = None
        try:
            while True:
                final = self._stop.wait(self.interval)
                self._write(final, hardware.sample() if hardware else {})
                if self.terms is not None:
                    self.terms.flush()
                if final:
                    break
        finally:
            if hardware:
                hardware.close()


_CURRENT = ContextVar("latency_trace", default=LatencyTrace("engine", enabled=False))


def current():
    return _CURRENT.get()
