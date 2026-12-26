"""Optional, process-local Windows CPU Sets for the X-ASR service."""
from __future__ import annotations

import ctypes as ct
import logging
import struct
import sys

log = logging.getLogger(__name__)
_NATIVE_ERRORS = (AttributeError, OSError, ct.ArgumentError, ValueError, OverflowError)
_DWORD = ct.c_uint32
_HANDLE = ct.c_void_p
_PID = _HANDLE(-1)  # GetCurrentProcess pseudo-handle


class _Windows:
    """Use CPU Set IDs, never processor indices, to express a soft preference."""

    def __init__(self):
        kernel = ct.WinDLL("kernel32", use_last_error=True)

        def bind(name, *types):
            fn = getattr(kernel, name)
            fn.argtypes = types
            fn.restype = ct.c_int
            return fn

        pointer = ct.POINTER(_DWORD)
        mask = ct.POINTER(ct.c_size_t)
        self._query = bind("GetSystemCpuSetInformation", _HANDLE, _DWORD, pointer, _HANDLE, _DWORD)
        self._mask = bind("GetProcessAffinityMask", _HANDLE, mask, mask)
        self._get = bind("GetProcessDefaultCpuSets", _HANDLE, pointer, _DWORD, pointer)
        self._set = bind("SetProcessDefaultCpuSets", _HANDLE, pointer, _DWORD)
        self.current = bind("GetCurrentProcessorNumber")
        self.current.restype = _DWORD

    def topology(self):
        length = _DWORD()
        self._query(None, 0, ct.byref(length), _PID, 0)
        if not 0 < length.value <= 1024 * 1024:
            raise OSError("invalid CPU Set buffer size")
        buf = ct.create_string_buffer(length.value)
        allowed, system = ct.c_size_t(), ct.c_size_t()
        if not self._query(buf, len(buf), ct.byref(length), _PID, 0):
            raise ct.WinError(ct.get_last_error())
        if not self._mask(_PID, ct.byref(allowed), ct.byref(system)):
            raise ct.WinError(ct.get_last_error())
        return buf.raw[:length.value], allowed.value

    def defaults(self):
        # Multi-group topologies are excluded before a policy is applied.
        ids, used = (_DWORD * 64)(), _DWORD()
        if not self._get(_PID, ids, len(ids), ct.byref(used)):
            raise ct.WinError(ct.get_last_error())
        return tuple(sorted(ids[:used.value]))

    def apply(self, ids):
        buf = (_DWORD * len(ids))(*ids) if ids else None
        if not self._set(_PID, buf, len(ids)):
            raise ct.WinError(ct.get_last_error())


def _platform_api():
    return _Windows() if sys.platform == "win32" else None


def _topology(data, allowed):
    """Map group-zero logical processors to type and find available fast cores."""
    rows = {}
    offset = 0
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("truncated header")
        size, kind = struct.unpack_from("<II", data, offset)
        if size < 8 or offset + size > len(data):
            raise ValueError("invalid CPU Set record")
        if kind == 0:
            if size < 20:
                raise ValueError("truncated CPU Set")
            ident, group, lp, core, tier, flags = struct.unpack_from("<IHBB2xBB", data, offset + 8)
            if group or lp >= 64 or lp in rows:
                raise ValueError("unsupported processor group")
            rows[lp] = ident, core, tier, flags
        offset += size
    tiers = {row[2] for row in rows.values()}
    if len(tiers) < 2:
        return {}, (), 0
    highest = max(tiers)
    types, ids, cores = {}, [], set()
    for lp, (ident, core, tier, flags) in rows.items():
        types[lp] = "p" if tier == highest else "e"
        # Skip parked, real-time, and other processes' reserved CPU Sets.
        if tier != highest or not (allowed & (1 << lp)) or flags & 9 or flags & 6 == 2:
            continue
        ids.append(ident)
        cores.add(core)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate CPU Set")
    return types, tuple(sorted(ids)), len(cores)


class Scheduler:
    """Install before creating ORT workers. Never override an existing assignment."""

    def __init__(self, factory=_platform_api):
        self._factory = factory
        self._api = None
        self._types = {}
        self._physical = 0
        self._owned = ()
        self._reason = "inactive"
        self._checks = self._repairs = 0

    def __enter__(self):
        self._checks = self._repairs = 0
        self._verify()
        return self

    def begin_recording(self):
        """Recheck once at recording start. Backpressure never changes CPU Sets."""
        if self._reason != "inactive":
            self._checks += 1
            self._verify()

    def _verify(self):
        try:
            if self._api is None:
                self._api = self._factory()
            if self._api is None:
                self._reason = "unsupported"
                return
            self._types, ids, self._physical = _topology(*self._api.topology())
            selected = self._api.defaults()
            if selected and selected != self._owned:
                # Someone else set process defaults. Don't replace or release them.
                self._owned = ()
                self._reason = "external"
            elif self._physical < 2:
                self._release("insufficient" if self._types else "uniform")
            elif selected == ids:
                self._reason = "hybrid"
            else:
                self._api.apply(ids)
                self._owned = ids
                if self._api.defaults() != ids:
                    self._release("unconfirmed")
                else:
                    self._reason = "hybrid"
                    if self._checks:
                        self._repairs += 1
        except _NATIVE_ERRORS:
            self._release("unavailable")
        log.info("X-ASR CPU Sets: %s", self.status())

    def _release(self, reason):
        if self._owned:
            try:
                # Respect changes made by an external process while we ran.
                if self._api.defaults() == self._owned:
                    self._api.apply(())
                    if self._api.defaults() == self._owned:
                        raise OSError("CPU Set assignment unchanged")
                self._owned = ()
            except _NATIVE_ERRORS:
                self._reason = "restore_failed"
                log.warning("X-ASR CPU Set restore failed")
                return
        self._reason = reason

    def __exit__(self, *_):
        self._release("inactive")

    def processor_types(self):
        """Snapshot for background load sampling, indexed by logical processor."""
        return self._types.copy()

    def location(self):
        if self._types:
            try:
                return self._types.get(self._api.current())
            except _NATIVE_ERRORS:
                pass
        return None

    def status(self):
        mode = "performance" if self._owned else "automatic"
        if self._reason == "restore_failed":
            mode = "unknown"
        return dict(mode=mode, reason=self._reason, physical=self._physical, selected=len(self._owned),
                    checks=self._checks, repairs=self._repairs)

    def metrics(self):
        return dict(asr_p_preferred=bool(self._owned) and self._reason != "restore_failed",
                    asr_p_cores=self._physical, asr_pressure_fallback=False,
                    asr_schedule_checks=self._checks, asr_schedule_repairs=self._repairs,
                    asr_schedule_external=self._reason == "external",
                    asr_schedule_error=self._reason in ("restore_failed", "unconfirmed", "unavailable"))
