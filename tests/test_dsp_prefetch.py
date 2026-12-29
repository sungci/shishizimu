"""Read-ahead is optional, bounded and restricted to the bundled signal library."""
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import start


class TestDspReadAhead(unittest.TestCase):
    def test_only_warms_dsp_import_files(self):
        self.assertTrue(hasattr(start, "_dsp_files"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wanted = ["signal/test.py", "signal/sp.pyd",
                      f"stats/__pycache__/sample.{sys.implementation.cache_tag}.pyc"]
            for name in wanted + ["tests/ignored.py", "signal/tests/f.py", "data/corpus",
                                  "signal/__pycache__/old.cpython-39.pyc", "private.txt"]:
                f = root / name
                f.parent.mkdir(exist_ok=True, parents=True)
                f.touch()
            self.assertEqual(set(map(Path, start._dsp_files(root))), {root / n for n in wanted})

    def test_cancellation_and_io_errors_leave_startup_usable(self):
        self.assertTrue(hasattr(start, "_warm_dsp"))
        seen = []
        stop = threading.Event()

        def read(path, mode):
            seen.append(path)
            raise PermissionError("busy")

        with patch.object(start, "_dsp_files", return_value=range(5)), \
                patch("builtins.open", side_effect=read):
            start._warm_dsp(Path("scipy"), stop)
            self.assertEqual(sorted(seen), list(range(5)))
            stop.set()
            start._warm_dsp(Path("scipy"), stop)
            self.assertEqual(len(seen), 5)

    def test_external_interpreters_skip(self):
        self.assertTrue(hasattr(start, "_prefetch_dsp"))
        with patch.object(start, "is_windows", return_value=True), \
                patch.object(start.sys, "executable", "custom/python.exe"), \
                patch.object(start.threading, "Thread") as thread:
            start._prefetch_dsp()
            thread.assert_not_called()
