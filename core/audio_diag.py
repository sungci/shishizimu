"""Bounded local incident records. No audio, caption strings, device IDs or exception messages."""
import json
import math
import os
import threading
import time
from pathlib import Path


_NUMERIC = frozenset("""
    code frames packets bytes elapsed_ms duration_ms read_ms send_ms queue wait_ms gap_ms
    rows retry system mic timeout_ms session resumed confirmed stereo dual stalled exit_code
    pressure processor_ms ready ok close_requested interrupted inflight threshold_ms pending
    sample_rate frame_size seconds age_ms lag_ms total_ms
""".split())
_EVENTS = frozenset("""
    capture_start device_missing device_changed device_open_error device_read_error
    input_lost input_restored all_lost progress pressure_on pressure_off
    socket_open socket_error socket_closed server_error stalled drain_start drained drain_timeout
    process_start process_exit user_stop retry_start retry_failed monitor_timeout
    session_start session_exit queue_timeout input_timeout result_error watcher_timeout
    service_exit window_disconnect window_reconnect app_exit
""".split())


def _codes(exc):
    # Device and WS errors can contain device names, URLs or a transcript.
    info = {}
    for field in ("errno", "winerror", "code"):
        value = getattr(exc, field, None)
        if isinstance(value, int):
            info[field] = int(value)
    for attr, name in (("sent", "sent"), ("rcvd", "received")):
        frame = getattr(exc, attr, None)
        if isinstance(getattr(frame, "code", None), int):
            info[name] = int(frame.code)
        if getattr(frame, "reason", None) == "keepalive ping timeout":
            info["ping_timeout"] = True
    for cls in (TimeoutError, ConnectionError, OSError, ValueError, RuntimeError, Exception):
        if isinstance(exc, cls):
            info["error"] = cls.__name__
            break
    return info


class AudioDiagnostics:
    """One file per component plus one previous generation. Low-frequency events only."""
    limit = 512 * 1024

    def __init__(self, component, folder=None):
        if component not in ("controller", "capture", "engine"):
            raise ValueError("unknown component")
        folder = os.environ.get("CAPTION_DIAG_DIR") if folder is None else folder
        self.path = Path(folder) / f"{component}.jsonl" if folder else None
        self.lock = threading.Lock()

    def __call__(self, event, *, error=None, **fields):
        if self.path is None or event not in _EVENTS:
            return
        try:
            data = {k: v for k, v in fields.items() if k in _NUMERIC and
                    (type(v) in (int, bool) or (type(v) is float and math.isfinite(v)))}
            if error is not None:
                data.update(_codes(error))
            data.update(event=event, pid=os.getpid(), utc_ms=time.time_ns() // 1_000_000,
                        monotonic_ms=time.monotonic_ns() // 1_000_000)
            record = (json.dumps(data, separators=(",", ":")) + "\n").encode("ascii")
            with self.lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self.path.exists() and self.path.stat().st_size + len(record) > self.limit:
                    self.path.replace(self.path.with_suffix(".previous.jsonl"))
                with self.path.open("ab") as out:
                    out.write(record)
        except (OSError, ValueError, TypeError, OverflowError):
            # Read-only media, disk pressure or a bad error code cannot stop capture.
            return
