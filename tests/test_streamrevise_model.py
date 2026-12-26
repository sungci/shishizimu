"""Validate the packaged StreamRevise model contract with tiny local files."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from tests._bootstrap import ROOT
import download_model
import start


NAME = "Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf"
LEGACY = "Hy-MT3-1.8B-Q4_K_M.gguf"
PIN = "9595d855734410036d8ad96f0b7dce18cd5746b4"


class TestStreamRevise(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.model = self.out / NAME
        self.legacy = self.out / LEGACY
        self.legacy.write_bytes(b"legacy")

    def test_routes_are_pinned_and_do_not_redirect_to_legacy(self):
        self.assertEqual(download_model.REPOS["1.8b"], "febilly/Hy-MT3-1.8B-StreamRevise-GGUF")
        for source in ("official", "mirror"):
            routes = download_model._select_download_routes(download_model.REPOS["1.8b"], NAME, source, tier="1.8b")
            self.assertEqual(len(routes), 2)
            self.assertTrue(all(url.endswith(f"/resolve/{PIN}/{NAME}") for _, url in routes))

    def test_download_rejects_bad_bytes_before_replacing_verified_model(self):
        self.model.write_bytes(b"good")
        with mock.patch("core.streamrevise.MODEL_SIZE", 4), mock.patch(
            "core.streamrevise.MODEL_SHA256", hashlib.sha256(b"good").hexdigest()
        ), mock.patch.object(download_model, "download_from_url", side_effect=self._bad):
            with self.assertRaises(SystemExit):
                download_model.download_streamrevise(self.out, "official", force=True)
        self.assertEqual(self.model.read_bytes(), b"good")
        self.assertEqual(self.legacy.read_bytes(), b"legacy")

    def _bad(self, label, url, out, name):
        (out / name).write_bytes(b"oops")
        return out / name

    def test_download_cli_skips_only_verified_model(self):
        def fetch(label, url, out, name):
            self.assertIn(PIN, url)
            (out / name).write_bytes(b"good")
            return out / name

        with mock.patch("core.streamrevise.MODEL_SIZE", 4), mock.patch(
            "core.streamrevise.MODEL_SHA256", hashlib.sha256(b"good").hexdigest()
        ), mock.patch.object(download_model, "download_from_url", side_effect=fetch) as request, mock.patch.dict(
            os.environ, MODELS_DIR=str(self.out)
        ), mock.patch.object(sys, "argv", ["download_model.py", "--model", "1.8b", "--source", "official"]):
            download_model.main()
            download_model.main()
            self.assertEqual(request.call_count, 1)
            self.assertEqual(self.model.read_bytes(), b"good")
            self.assertEqual(self.legacy.read_bytes(), b"legacy")
            self.model.write_bytes(b"oops")
            download_model.main()
            self.assertEqual(request.call_count, 2)
            self.assertEqual(self.model.read_bytes(), b"good")

    def test_start_rejects_mismatched_size_and_digest(self):
        from core import streamrevise
        with mock.patch.object(streamrevise, "MODEL_SIZE", 4), mock.patch.object(
            streamrevise, "MODEL_SHA256", hashlib.sha256(b"good").hexdigest()
        ):
            for content in (b"tiny!", b"oops"):
                self.model.write_bytes(content)
                with self.assertRaisesRegex(SystemExit, "SHA-256"):
                    start.configure_mt_model({}, self.model)
            self.model.write_bytes(b"good")
            env = {}
            start.configure_mt_model(env, self.model)
            self.assertEqual(env["MT_STREAMREVISE"], "1")
            opts = start.mt_generation_args(env)
            for key, value in (("-np", "2"), ("-c", "1024"), ("--cache-ram", "256"), ("--temp", "0"), ("--seed", "42")):
                self.assertEqual(opts[opts.index(key) + 1], value)

    def test_explicit_legacy_or_7b_disables_incremental_prompt(self):
        for path in (self.legacy, self.out / "Hy-MT3-7B-Q4_K_M.gguf", ""):
            env = {"MT_STREAMREVISE": "1"}
            start.configure_mt_model(env, path)
            self.assertEqual(env["MT_STREAMREVISE"], "0")
            opts = start.mt_generation_args(env)
            self.assertNotIn("--cache-ram", opts)
            self.assertEqual(opts[opts.index("--temp") + 1], "0.7")
