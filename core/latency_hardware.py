"""Low-rate Windows diagnostics, sampled from one background thread.

PDH's aggregate Processor Time is the non-idle share of the sample interval.
Effective MHz estimates active performance relative to the Windows reference
clock. It is neither an instantaneous core clock nor a thermal sensor.
"""
from __future__ import annotations

import ctypes as ct
import math
import sys

_NATIVE_ERRORS = (AttributeError, OSError, ct.ArgumentError)
_DOUBLE_UNCAPPED = 0x200 | 0x8000  # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
_PROCESSORS = r"\Processor Information(_Total)"


class _CounterValue(ct.Structure):
    # The PDH_FMT_COUNTERVALUE union is read only as a double.
    _fields_ = [("status", ct.c_uint32), ("value", ct.c_double)]


class _PowerStatus(ct.Structure):
    _fields_ = [
        ("ac_line_status", ct.c_ubyte), ("battery_flag", ct.c_ubyte),
        ("percent", ct.c_ubyte), ("system_status", ct.c_ubyte),
        ("lifetime", ct.c_uint32), ("full_lifetime", ct.c_uint32),
    ]


def _nominal_mhz() -> int | None:
    """Only a scaling reference. Never emit this value as a fallback sample."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            base, kind = winreg.QueryValueEx(key, "~MHz")
            if kind == winreg.REG_DWORD and base > 0:
                return base
    except (ImportError, OSError):
        pass
    return None


class HardwareSampler:
    """Keep one PDH query open. CPU counters require two successful collections."""

    def __init__(self, processor_types: dict[int, str] | None = None):
        self._tiers = {}
        self._query = ct.c_void_p()
        self._power = self._load = self._performance = None
        self._primed = False
        if sys.platform != "win32":
            return
        try:
            power = ct.WinDLL("kernel32").GetSystemPowerStatus
            power.argtypes = [ct.POINTER(_PowerStatus)]
            power.restype = ct.c_int
            self._power = power
        except _NATIVE_ERRORS:
            pass
        self._base = _nominal_mhz()
        try:
            pdh = self._pdh = ct.WinDLL("pdh")
            handle = ct.c_void_p
            pdh.PdhOpenQueryW.argtypes = [ct.c_wchar_p, ct.c_size_t, ct.POINTER(handle)]
            pdh.PdhCloseQuery.argtypes = [handle]
            pdh.PdhAddEnglishCounterW.argtypes = [handle, ct.c_wchar_p, ct.c_size_t, ct.POINTER(handle)]
            pdh.PdhCollectQueryData.argtypes = [handle]
            pdh.PdhGetFormattedCounterValue.argtypes = [
                handle, ct.c_uint32, ct.POINTER(ct.c_uint32), ct.POINTER(_CounterValue)]
            if pdh.PdhOpenQueryW(None, 0, ct.byref(self._query)) == 0:
                self._load = self._counter(r"\% Processor Time")
                if self._base:
                    self._performance = self._counter(r"\% Processor Performance")
                if processor_types:
                    # Scheduler topology excludes multi-group hosts. Use all logical
                    # processors in each class, including SMT siblings and idle CPUs.
                    for tier in ("p", "e"):
                        group = [self._counter(r"\% Processor Time", fr"\Processor Information(0,{lp})")
                                 for lp, label in processor_types.items() if tier == label]
                        if group and all(group):
                            self._tiers[tier] = group
        except _NATIVE_ERRORS:
            self._close_query()

    def _counter(self, suffix, path=_PROCESSORS):
        handle = ct.c_void_p()
        if self._pdh.PdhAddEnglishCounterW(self._query, path + suffix, 0, ct.byref(handle)) == 0:
            return handle
        return None

    def _read(self, counter):
        if not counter:
            return None
        data = _CounterValue()
        code = self._pdh.PdhGetFormattedCounterValue(counter, _DOUBLE_UNCAPPED, None, ct.byref(data))
        # PDH_CSTATUS_VALID_DATA or PDH_CSTATUS_NEW_DATA.
        if code == 0 and data.status in (0, 1) and math.isfinite(data.value):
            return data.value
        return None

    def sample(self) -> dict[str, int | float | bool]:
        result = {}
        if self._power is not None:
            status = _PowerStatus()
            try:
                if self._power(ct.byref(status)) and status.ac_line_status in (0, 1):
                    result["ac_online"] = bool(status.ac_line_status)
            except _NATIVE_ERRORS:
                pass
        if not self._query:
            return result
        try:
            ready = self._primed
            self._primed = self._pdh.PdhCollectQueryData(self._query) == 0
            if ready and self._primed:
                load = self._read(self._load)
                if load is not None and 0 <= load <= 100:
                    result["cpu_load_pct"] = round(load, 1)
                perf = self._read(self._performance)
                if perf is not None and perf > 0 and self._base:
                    result["cpu_effective_mhz"] = round(self._base * perf / 100)
                for tier, group in self._tiers.items():
                    loads = [self._read(counter) for counter in group]
                    if all(value is not None and 0 <= value <= 100 for value in loads):
                        result[f"cpu_{tier}_load_pct"] = round(sum(loads) / len(loads), 2)
        except _NATIVE_ERRORS:
            self._primed = False
        return result

    def _close_query(self):
        if self._query:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except _NATIVE_ERRORS:
                pass
            self._query = None

    def close(self) -> None:
        self._power = None
        self._close_query()
