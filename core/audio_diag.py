"""Bounded local incident records. No audio, caption strings, device IDs or exception messages."""
import json
import math
import os
import threading
import time
from pathlib import Path


# Stable numeric identifiers keep user-controlled child output out of the log.
STARTUP_IDS = {
    "desktop_start": 1, "launcher_spawn": 2, "service_ready": 3,
    "prewarm_spawn": 4, "prewarm_ready": 5, "audio_request": 6,
    "audio_dispatch": 7, "audio_active": 8,
    "launcher_imports": 10, "launcher_hardware": 11, "launcher_models": 12,
    "launcher_ports": 13, "launcher_probe": 14, "launcher_mt_started": 15,
    "launcher_sub_started": 16, "launcher_mt_ready": 17, "launcher_sub_ready": 18,
    "launcher_fallback": 19, "launcher_ready": 20,
    "server_imports": 30, "server_glossary": 31, "server_journal": 32,
    "server_routes": 33, "server_lifespan": 34, "server_audio": 35,
    "server_asr": 36, "server_ready": 37,
}

_NUMERIC = frozenset("""
    stage_ms stage_id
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
    startup service_exit window_disconnect window_reconnect app_exit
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
