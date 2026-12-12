import unittest
from unittest import mock

from core import asr_runtime as runtime
from core.hardware import Hardware
from core.portable import resolve_quality_preset


class RuntimeTest(unittest.TestCase):
    def test_runtime_matrix(self):
        for mode, hf, pt, ct2, torch, policy, backend, device in [
            ("auto", True, False, False, False, "localagreement", "faster-whisper", "cpu"),
            ("auto", True, False, True, True, "localagreement", "faster-whisper", "cuda"),
            ("auto", True, True, True, False, "localagreement", "faster-whisper", "cuda"),
            ("auto", True, True, True, True, "simulstreaming", "faster-whisper", "cuda"),
            ("auto", False, True, False, False, "simulstreaming", "whisper", "cpu"),
            ("auto", False, False, False, False, "localagreement", "faster-whisper", "cpu"),
            ("simulstreaming", True, True, True, False, "simulstreaming", "whisper", "cpu"),
            ("localagreement", True, True, True, True, "localagreement", "faster-whisper", "cuda"),
        ]:
            with self.subTest(mode=mode, hf=hf, pt=pt, ct2=ct2, torch=torch):
                actual = runtime.select_runtime(mode, hf=hf, pt=pt, ct2_cuda=ct2, torch_cuda=torch)
                self.assertEqual(actual, runtime.AsrRuntime(policy, backend, device))
                self.assertEqual(actual.disable_fast_encoder, backend == "whisper")

    def test_no_cuda_or_forced_cpu_uses_portable_cache(self):
        with mock.patch.object(runtime, "hf_model_cached", return_value=True), \
                mock.patch.object(runtime, "pt_cached", side_effect=AssertionError):
            self.assertTrue(runtime.models_ready("small"))
            for device, cublas in [("cpu", True), ("auto", False)]:
                result = runtime.detect_runtime("small", device, "auto", cublas=cublas)
                self.assertEqual(result, runtime.AsrRuntime("localagreement", "faster-whisper", "cpu"))

    def test_explicit_policy_cannot_use_the_other_cache(self):
        with mock.patch.object(runtime, "hf_model_cached", return_value=False), \
                mock.patch.object(runtime, "pt_cached", return_value=True):
            self.assertTrue(runtime.models_ready("small"))
            self.assertFalse(runtime.models_ready("small", "localagreement"))
            self.assertTrue(runtime.models_ready("small", "simulstreaming"))

    def test_laptop_reserved_memory_and_explicit_choices(self):
        for ram, expected in [(4, "tiny"), (7.6, "base"), (12, "small"), (15.6, "small")]:
            hw = Hardware(ram, "", 0, 4, "win32")
            self.assertEqual(hw.recommend()["asr_model"], expected)
            self.assertEqual(resolve_quality_preset("balanced", hw), (expected, "1.8b"))
            self.assertEqual(resolve_quality_preset("fast", hw, explicit_asr="medium", explicit_tier="7b"),
                             ("medium", "7b"))

    def test_non_nvidia_is_not_cuda(self):
        for gpu in ["Intel Iris Xe", "AMD Radeon", "M3 (Metal)", ""]:
            self.assertFalse(Hardware(16, gpu, 8, 8, "win32").has_nvidia)
