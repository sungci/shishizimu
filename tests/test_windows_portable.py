"""Windows release contracts. All test data are local and synthetic."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from core import portable
import build_offline

SR = "Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf"
OLD = "Hy-MT3-1.8B-Q4_K_M.gguf"


class WindowsPortable(unittest.TestCase):
    def test_release_notices_travel_with_launcher_and_portable_install(self):
        import build_exe
        required = {"LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_LICENSES.txt"}
        self.assertTrue(required.issubset(portable.RUNTIME_FILES))
        self.assertTrue(required.issubset(build_exe.PORTABLE_EXTRAS))
        self.assertFalse(any(name.startswith("REVIEW_") for name in build_exe.PORTABLE_EXTRAS))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(build_offline, "ROOT", root):
                for name in required:
                    source = build_offline.runtime_source(name)
                    self.assertEqual(source.name, name)
                    self.assertEqual(source.parent, root / "build" if name == "THIRD_PARTY_LICENSES.txt" else root)

    def test_icon_only_uses_the_same_vector_generator_as_the_app(self):
        import build_exe
        with patch.object(build_exe.subprocess, "check_call") as run:
            build_exe.generate_icon()
        self.assertIn(str(build_exe.ROOT / "tools/build_icon.py"), run.call_args.args[0])

    def test_auto_and_18b_cannot_use_legacy_mt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / OLD).touch()
            (root / "HY-MT-7B.gguf").touch()
            (root / "qwen2.5-3b.gguf").touch()
            for tier in (None, "auto", "1.8b"):
                self.assertIsNone(portable._matching_gguf_in_dir(root, tier))
            self.assertEqual(portable._matching_gguf_in_dir(root, "7b"), str(root / "HY-MT-7B.gguf"))
            self.assertTrue(portable._matching_gguf_in_dir(root, "3b", refine=True))
            (root / SR).touch()
            for tier in (None, "auto", "1.8b"):
                self.assertEqual(portable._matching_gguf_in_dir(root, tier), str(root / SR))

    def test_quick_check_does_not_accept_a_model_from_another_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(portable, "find_gguf", return_value=root / SR):
                _, missing = portable.quick_check_installation(root, root, tier="1.8b")
            self.assertIn("翻译模型", missing)

    def test_windows_never_installs_sherpa_from_pypi(self):
        for available in (False, True):
            pkgs = {name: True for name, _ in portable.REQUIRED_MODULES}
            pkgs["sherpa_onnx"] = available
            with tempfile.TemporaryDirectory() as tmp, patch.object(portable, "is_windows", return_value=True), \
                    patch.object(portable, "probe_python_packages", return_value=pkgs), \
                    patch.object(portable, "_bundled_sherpa", return_value=False), \
                    patch.object(portable, "_stream_cmd", return_value=0) as run:
                with self.assertRaisesRegex(RuntimeError, "native-runtime"):
                    portable.install_python_dependencies("python.exe", tmp, mirror_mode="official")
                run.assert_not_called()

    def test_speaker_runtime_pinned_when_repairing_venv(self):
        initial = {name: True for name, _ in portable.REQUIRED_MODULES}
        with tempfile.TemporaryDirectory() as tmp, patch.object(portable, "is_windows", return_value=True), \
                patch.object(portable, "probe_python_packages", side_effect=[dict(initial, onnxruntime=False), initial]), \
                patch.object(portable, "_bundled_sherpa", return_value=True), \
                patch.object(portable, "_stream_cmd", return_value=0) as run:
            portable.install_python_dependencies("python.exe", tmp, mirror_mode="official")
            self.assertIn("onnxruntime==1.32.0", run.call_args.args[0])
            self.assertNotIn("sherpa-onnx", run.call_args.args[0])

    def test_matching_filename_does_not_prove_abi_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib = root / "native-runtime/sherpa_onnx/lib"
            lib.mkdir(parents=True)
            import importlib.machinery
            (lib / ("_sherpa_onnx" + importlib.machinery.EXTENSION_SUFFIXES[0])).touch()
            self.assertFalse(portable._bundled_sherpa(root, sys.executable))

    def test_build_rejects_untrusted_manifest_or_incomplete_seed_before_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp)
            target = seed / "out"
            (seed / "native-runtime").mkdir()
            (seed / "native-runtime/checksums.json").write_text('{"git":"2fc80d54","files":{}}', "utf8")
            with self.assertRaisesRegex(ValueError, "native-runtime"):
                build_offline.stage(target, seed)
            self.assertFalse(target.exists())

    def test_offline_path_prioritizes_bundled_bindings(self):
        paths = build_offline.runtime_paths()
        self.assertLess(paths.index("../native-runtime"), paths.index("Lib/site-packages"))
