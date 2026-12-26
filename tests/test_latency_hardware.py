"""Exercise real Windows sampler logic with deterministic Win32 boundary data."""
import ctypes
import unittest
from unittest.mock import Mock, patch

from tests._bootstrap import ROOT  # noqa: F401
from core import latency_hardware


class TestHardwareSampler(unittest.TestCase):
    def windows(self, *, nominal=3000, load=40.0, performance=125.0, ac=1, types=None, counts=None):
        """Emulate the native API calls only. A real query needs a baseline."""
        self.pdh = Mock()
        self.kernel = Mock()
        self.counters = {}

        def open_query(source, data, handle):
            handle._obj.value = 1
            return 0

        def add_counter(query, path, data, handle):
            handle._obj.value = 10 + len(self.counters)
            self.counters[handle._obj.value] = path
            return 0

        def read_counter(handle, fmt, kind, value):
            self.assertTrue(fmt & 0x8000)  # Keep boost above 100%.
            self.assertTrue(fmt & 0x200)   # PDH_FMT_DOUBLE
            name = self.counters[handle.value]
            reading = {
                **{fr"\Processor Information(0,{i})\% Processor Time": v for i, v in (counts or {}).items()},
                r"\Processor Information(_Total)\% Processor Performance": performance,
                r"\Processor Information(_Total)\% Processor Time": load,
            }[name]
            value._obj.status = 1 if reading is not None else 0xC0000BBA
            value._obj.value = reading if reading is not None else 100.0
            return 0

        def power(ptr):
            ptr._obj.ac_line_status = ac
            return 1

        self.pdh.PdhOpenQueryW.side_effect = open_query
        self.pdh.PdhAddEnglishCounterW.side_effect = add_counter
        self.pdh.PdhCollectQueryData.return_value = 0
        self.pdh.PdhGetFormattedCounterValue.side_effect = read_counter
        self.kernel.GetSystemPowerStatus.side_effect = power
        self.enterContext(patch.object(latency_hardware.sys, "platform", "win32"))
        self.enterContext(patch.object(latency_hardware, "_nominal_mhz", return_value=nominal))
        self.enterContext(patch.object(
            ctypes, "WinDLL", create=True,
            side_effect=lambda name: {"pdh": self.pdh, "kernel32": self.kernel}[name]))
        self.sampler = latency_hardware.HardwareSampler(types)
        self.addCleanup(self.sampler.close)
        return self.sampler

    def test_hybrid_uses_logical_processor_means_and_omits_incomplete_tiers(self):
        counts = {0: 10, 1: 70, 2: 100}
        sampler = self.windows(types={0: "p", 1: "p", 2: "e"}, counts=counts)
        self.assertEqual(sampler.sample(), {"ac_online": True})
        row = sampler.sample()
        self.assertEqual(row["cpu_p_load_pct"], 40)
        self.assertEqual(row["cpu_e_load_pct"], 100)
        counts[1] = None
        row = sampler.sample()
        self.assertNotIn("cpu_p_load_pct", row)
        self.assertEqual(row["cpu_e_load_pct"], 100)
        self.assertEqual(row["cpu_load_pct"], 40)

    def test_first_sample_is_a_baseline_and_turbo_is_not_clamped(self):
        sampler = self.windows()
        self.assertEqual(sampler.sample(), {"ac_online": True})
        self.assertEqual(sampler.sample(), {
            "cpu_effective_mhz": 3750, "cpu_load_pct": 40.0, "ac_online": True,
        })
        sampler.close()
        sampler.close()
        self.assertEqual(sampler.sample(), {})
        self.pdh.PdhCloseQuery.assert_called_once()

    def test_missing_counter_is_not_replaced_by_base_frequency(self):
        sampler = self.windows(performance=None, ac=0)
        sampler.sample()
        self.assertEqual(sampler.sample(), {"cpu_load_pct": 40.0, "ac_online": False})

    def test_unknown_power_and_missing_base_do_not_hide_load(self):
        sampler = self.windows(nominal=None, ac=255)
        sampler.sample()
        self.assertEqual(sampler.sample(), {"cpu_load_pct": 40.0})

    def test_rejects_invalid_samples(self):
        sampler = self.windows(performance=float("nan"), load=-1, ac=255)
        sampler.sample()
        self.assertEqual(sampler.sample(), {})

    def test_collection_failure_requires_a_fresh_interval(self):
        sampler = self.windows(performance=50, load=0)
        self.pdh.PdhCollectQueryData.side_effect = [0, 1, 0, 0]
        self.kernel.GetSystemPowerStatus.side_effect = OSError("unavailable")
        self.assertEqual([sampler.sample() for _ in range(3)], [{}, {}, {}])
        self.assertEqual(sampler.sample(), {"cpu_effective_mhz": 1500, "cpu_load_pct": 0})

    def test_windows_libraries_unavailable(self):
        with patch.object(latency_hardware.sys, "platform", "win32"), \
                patch.object(ctypes, "WinDLL", create=True, side_effect=OSError("unavailable")), \
                patch.object(latency_hardware, "_nominal_mhz", return_value=2900):
            sampler = latency_hardware.HardwareSampler()
            self.assertEqual(sampler.sample(), {})
            sampler.close()

    def test_unsupported_platform(self):
        with patch.object(latency_hardware.sys, "platform", "linux"):
            sampler = latency_hardware.HardwareSampler()
            self.assertEqual(sampler.sample(), {})
            sampler.close()


if __name__ == "__main__":
    unittest.main()
