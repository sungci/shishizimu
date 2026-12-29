"""Regression tests for opt-in, source-checked bytecode in the portable runtime."""
import importlib.util
import json
import marshal
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import build_offline
from core import portable, precompile


class PortableStartupCache(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve() / "测试"
        (self.root / "core").mkdir(parents=True)
        self.src = self.root / "core/sample.py"
        self.src.write_text("value = 10\n", encoding="utf8")
        self.cache = Path(importlib.util.cache_from_source(str(self.src), optimization=""))

    def test_relocatable_cache_is_read_with_B_and_rejects_stale_source(self):
        files = precompile.compile_sources(self.root, [self.src])
        self.assertEqual(files, [self.cache.relative_to(self.root).as_posix()])
        payload = self.cache.read_bytes()
        self.assertEqual(int.from_bytes(payload[4:8], "little"), 3)  # checked hash
        self.assertEqual(marshal.loads(payload[16:]).co_filename, "core/sample.py")
        moved = self.root.parent / "moved"
        shutil.copytree(self.root, moved)
        source = moved / "core/sample.py"
        # ZIP extraction changes mtime. Even in read-only mode no compile should be needed.
        os.utime(source, (1700000000, 1700000000))
        cmd = [sys.executable, "-I", "-B", "-c"]
        load = "import sys; sys.path.insert(0, 'core'); import sample; print(sample.value)"
        forbid = ("from importlib.machinery import SourceFileLoader;"
                  " SourceFileLoader.source_to_code = lambda *args, **kw: 1 / 0; ")
        self.assertEqual(subprocess.check_output(cmd + [forbid + load], cwd=moved).strip(), b"10")
        # Identical size and timestamp but new content must not execute stale bytecode.
        source.write_text("value = 20\n", encoding="utf8")
        os.utime(source, (1700000000, 1700000000))
        self.assertEqual(subprocess.check_output(cmd + [load], cwd=moved).strip(), b"20")
        self.assertEqual((moved / files[0]).read_bytes(), payload)

    def test_only_startup_dependencies_and_local_sources(self):
        lib = self.root / "runtime/Lib"
        lib.mkdir(parents=True)
        dep = lib / "used.py"
        dep.touch()
        (lib / "unused.py").touch()
        other = self.root / "exports/notes.py"
        other.parent.mkdir()
        other.touch()
        with patch.object(precompile.importlib, "import_module"), \
                patch.dict(sys.modules, {"_used": SimpleNamespace(__file__=str(dep)),
                                         "_outside": SimpleNamespace(__file__=str(other))}):
            self.assertEqual(precompile.startup_sources(self.root), {self.src, dep})
        with self.assertRaises(ValueError):
            precompile.compile_sources(self.root, [other])
        self.assertFalse((other.parent / "__pycache__").exists())

    def test_zip_only_carries_fresh_target_cache(self):
        manifest = precompile.compile_sources(self.root, [self.src])
        stale = self.cache.parent / "other.cpython-310.pyc"
        stale.write_bytes(b"stale")
        config = json.dumps(build_offline.portable_config(), ensure_ascii=False, indent=2)
        (self.root / "portable.json").write_text(config, "utf8")
        build_offline.archive(self.root, manifest)
        with zipfile.ZipFile(str(self.root) + ".zip") as archive:
            self.assertIn(self.cache.relative_to(self.root.parent).as_posix(), archive.namelist())
            self.assertNotIn(stale.relative_to(self.root.parent).as_posix(), archive.namelist())

    def test_setup_skips_external_python_and_cache_failure_is_nonfatal(self):
        (self.root / "core/precompile.py").touch()
        python = str(self.root / "runtime/python.exe")
        logs = []
        with patch.object(portable, "_stream_cmd", return_value=1) as run:
            portable._precompile_startup(self.root, sys.executable, logs.append)
            run.assert_not_called()
            portable._precompile_startup(self.root, python, logs.append)
            self.assertIn("-B", run.call_args.args[0])
            self.assertIn("退出码", logs[-1])
            run.side_effect = PermissionError()
            portable._precompile_startup(self.root, python, logs.append)
            self.assertIn("PermissionError", logs[-1])
