"""Launcher stage boundaries and off-loop DSP initialization."""
import asyncio
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from core import audio_diag, audio_prep


class StartupTest(unittest.TestCase):
    def test_import_does_not_eagerly_load_signal(self):
        code = ("import sys; from core import audio_prep; "
                "print(int('scipy.signal' in sys.modules))")
        output = subprocess.check_output([sys.executable, "-B", "-c", code],
                                         cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(output.strip(), b"0")

    def test_numeric_stage_only(self):
        ids = getattr(audio_diag, "STARTUP_IDS", {})
        self.assertIn("server_audio", ids)
        self.assertEqual(len(ids), len(set(ids.values())))
        with tempfile.TemporaryDirectory() as temp:
            sink = audio_diag.AudioDiagnostics("controller", temp)
            sink("startup", stage_id=ids["server_audio"], stage_ms=125,
                 elapsed_ms=900, text="private", untrusted_name="ignored")
            row = json.loads(sink.path.read_text("ascii"))
        self.assertEqual((row["stage_ms"], row["elapsed_ms"]), (125, 900))
        self.assertEqual(row["stage_id"], ids["server_audio"])
        self.assertNotIn("private", str(row))
        self.assertNotIn("untrusted_name", row)

    def test_model_and_audio_overlap_before_ready(self):
        from tests.test_server_app import _load_server_module
        srv = _load_server_module()
        self.assertTrue(hasattr(audio_prep, "prepare_signal"))
        barrier = threading.Barrier(2, timeout=6)
        loaded = set()

        def model(_):
            barrier.wait()
            loaded.add("model")
            return object(), .01

        def audio():
            barrier.wait()
            loaded.add("audio")

        async def run():
            async with srv._engine_lifespan(srv.app):
                self.assertEqual(loaded, {"model", "audio"})

        with patch.object(srv, "_load_profile", model), patch.object(srv, "ASR_AUTO", False), \
                patch.object(srv, "prepare_signal", audio), patch.object(srv, "_reload_glossary_if_needed"):
            asyncio.run(run())
