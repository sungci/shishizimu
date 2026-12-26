"""Topology, session checks and per-call attribution without touching system settings."""
import asyncio
import json
import os
import struct
import unittest
from unittest.mock import patch

from core import latency


def info(index, core, tier, flags=0, group=0, size=32):
    return struct.pack("<IIIHBBBBBB", size, 0, 100 + index, group, index, core, 0, 0, tier, flags).ljust(size, b"\0")


HYBRID = info(0, 0, 0) + info(1, 1, 2, size=40) + info(2, 1, 2) + info(3, 2, 2) + info(4, 3, 0)


class Api:
    def __init__(self, data=HYBRID, mask=31, existing=()):
        self.data, self.mask, self.selected = data, mask, existing
        self.history = []

    def topology(self):
        return self.data, self.mask

    def defaults(self):
        return self.selected

    def apply(self, ids):
        self.history.append(ids)
        self.selected = ids

    def current(self):
        return 1


class PolicyTests(unittest.TestCase):
    def scheduler(self, api):
        from core import asr_scheduling as impl
        return impl.Scheduler(lambda: api)

    def test_policy_released_on_shutdown_and_startup_failure(self):
        api = Api()
        with self.assertRaisesRegex(RuntimeError, "model"):
            with self.scheduler(api) as policy:
                self.assertEqual(policy.status()["mode"], "performance")
                self.assertEqual(policy.status()["physical"], 2)
                self.assertEqual(api.selected, (101, 102, 103))
                self.assertEqual(policy.location(), "p")
                with patch.object(api, "current", return_value=4):
                    self.assertEqual(policy.location(), "e")
                with patch.object(api, "current", side_effect=OSError()):
                    self.assertIsNone(policy.location())
                raise RuntimeError("model")
        self.assertEqual(api.history, [(101, 102, 103), ()])

    def test_fallback_does_not_override_constraints(self):
        for api in (Api(b""), Api(info(0, 0, 0) + info(1, 1, 0)),
                    Api(HYBRID[:-1]), Api(HYBRID + b"\0" * 10),
                    Api(HYBRID + info(5, 4, 2, group=1)), Api(mask=7),
                    Api(existing=(104,)), Api(info(0, 0, 0) + info(1, 1, 1) + info(2, 2, 1, flags=2)),
                    Api(info(0, 0, 0) + info(1, 1, 1) + info(2, 2, 1, flags=1))):
            with self.subTest(data=len(api.data), mask=api.mask):
                with self.scheduler(api) as policy:
                    self.assertFalse(policy.metrics()["asr_p_preferred"])
                self.assertEqual(api.history, [])

    def test_allowed_sets_only_and_no_overwrite_on_external_change(self):
        api = Api(HYBRID + info(5, 4, 2, flags=2), mask=59)
        with self.scheduler(api):
            self.assertEqual(api.selected, (101, 103))
            api.selected = (100,)
        self.assertEqual(api.history, [(101, 103)])

    def test_fail_open_and_readback(self):
        api = Api()
        with patch.object(api, "apply", side_effect=OSError()):
            with self.scheduler(api) as policy:
                self.assertFalse(policy.metrics()["asr_p_preferred"])
        with patch.object(api, "defaults", side_effect=[(), OSError(), (101, 102, 103), ()]):
            with self.scheduler(api) as policy:
                self.assertFalse(policy.metrics()["asr_p_preferred"])
                self.assertEqual(api.selected, ())
        with self.scheduler(None) as policy:
            self.assertIsNone(policy.location())
            self.assertFalse(policy.metrics()["asr_p_preferred"])

    def test_check_once_per_recording_and_repair_missing_selection(self):
        api = Api()
        with self.scheduler(api) as policy:
            chosen = api.selected
            policy.begin_recording()
            self.assertEqual(api.history, [chosen])
            api.selected = ()
            policy.begin_recording()
            self.assertEqual(api.selected, chosen)
            policy.begin_recording()
            self.assertEqual(policy.metrics()["asr_schedule_checks"], 3)
            self.assertEqual(policy.metrics()["asr_schedule_repairs"], 1)
            self.assertFalse(policy.metrics()["asr_pressure_fallback"])
            self.assertTrue(policy.metrics()["asr_p_preferred"])
            self.assertEqual(policy.status()["mode"], "performance")
        self.assertEqual(api.history, [chosen, chosen, ()])

    def test_external_selection_always_wins_even_between_recordings(self):
        api = Api()
        with self.scheduler(api) as policy:
            api.selected = (100,)
            policy.begin_recording()
            self.assertTrue(policy.metrics()["asr_schedule_external"])
            self.assertFalse(policy.metrics()["asr_p_preferred"])
            self.assertEqual(policy.status()["reason"], "external")
            policy.begin_recording()
        self.assertEqual(api.history, [(101, 102, 103)])
        self.assertEqual(api.selected, (100,))

    def test_recording_rechecks_affinity_and_fails_open(self):
        api = Api()
        with self.scheduler(api) as policy:
            api.mask = 7  # A single physical P-core remains available.
            policy.begin_recording()
            self.assertEqual(api.selected, ())
            self.assertEqual(policy.status()["reason"], "insufficient")
            api.mask = 31
            with patch.object(api, "apply", side_effect=OSError()):
                policy.begin_recording()
                self.assertTrue(policy.metrics()["asr_schedule_error"])
                self.assertFalse(policy.metrics()["asr_p_preferred"])
            policy.begin_recording()
            self.assertTrue(policy.metrics()["asr_p_preferred"])
            self.assertFalse(policy.metrics()["asr_schedule_error"])
            self.assertEqual(policy.metrics()["asr_schedule_repairs"], 1)
            types = policy.processor_types()
            types.clear()
            self.assertEqual(policy.location(), "p")
        with self.scheduler(None) as policy:
            policy.begin_recording()
            self.assertFalse(policy.metrics()["asr_p_preferred"])
            self.assertEqual(policy.status()["reason"], "unsupported")

    def test_thread_clock_unavailable_does_not_break_recognition(self):
        with patch.dict(os.environ, CAPTION_DIAG_DIR="build"), \
                patch("core.latency.time.thread_time_ns", side_effect=OSError(), create=True):
            trace = latency.LatencyTrace("engine")
            with trace.span("asr_decode_system"):
                pass
            snap = trace.snapshot()
        self.assertFalse(snap["busy_ms"])
        self.assertEqual(snap["timings_ms"]["asr_decode_system"]["n"], 1)
        self.assertNotIn("asr_call_cpu", snap["timings_ms"])

    def test_native_metrics_are_bounded_and_reset_each_window(self):
        api = Api()
        with patch.dict(os.environ, CAPTION_DIAG_DIR="build"):
            trace = latency.LatencyTrace("engine")
            with trace.span("asr_decode_mono"):
                pass
            self.assertIn("asr_call_cpu", trace.snapshot()["timings_ms"])
            with self.scheduler(api) as policy:
                trace = latency.LatencyTrace("engine", scheduler=policy)
                with patch.object(api, "current", side_effect=[1, 3, 0, 1, 4, 0]):
                    for key in ("asr_decode_system", "asr_decode_mic", "asr_decode_system"):
                        with trace.span(key):
                            pass
                with trace.span("speaker_assign"):
                    pass
                snap = trace.snapshot()
                self.assertTrue(snap["asr_p_preferred"])
                self.assertEqual(snap["asr_p_cores"], 2)
                times = snap["timings_ms"]
                self.assertEqual(times["asr_call_cpu"]["n"], 3)
                for key in ("asr_call_pp", "asr_call_cross", "asr_call_ee"):
                    self.assertEqual(times[key]["n"], 1)
                self.assertFalse(trace.snapshot()["timings_ms"])

    def test_service_applies_before_loading_and_restores_after(self):
        from tests.test_server_app import _load_server_module
        srv = _load_server_module()
        api = Api()
        observed = []

        def load(profile):
            observed.append(api.selected)
            return object(), 0.15

        async def run():
            async with srv.lifespan(srv.app):
                health = json.loads((await srv.health()).body)
                self.assertEqual(health["asr_scheduler"]["mode"], "performance")
        with patch.object(srv, "_scheduler", self.scheduler(api)), patch.object(srv, "_load_profile", load), \
                patch.object(srv, "ASR_AUTO", False), patch.object(srv, "_reload_glossary_if_needed"):
            asyncio.run(run())
        self.assertEqual(observed, [(101, 102, 103)])
        self.assertEqual(api.selected, ())
