"""Run the fixed label and timeline checks as part of ordinary discovery."""
from pathlib import Path
import subprocess
import sys
import unittest


class RailwayFixtureTests(unittest.TestCase):
    def test_fixed_speech_suite(self):
        folder = Path(__file__).resolve().parent / "fixtures" / "rail_all"
        run = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "unittest", "test_score"],
                             cwd=folder, capture_output=True, encoding="utf8", timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("Ran ", run.stderr)
        self.assertNotIn("Ran 0 tests", run.stderr)
