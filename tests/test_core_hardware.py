"""core.hardware.Hardware.recommend 纯逻辑测试（不触发真实硬件探测）。"""
import sys
import unittest

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))
from core.hardware import Hardware  # noqa: E402


def make_hw(ram_gb: float, gpu_name: str = "", vram_gb: float = 0.0) -> Hardware:
    """构造测试用硬件对象，绕过 detect()。"""
    return Hardware(ram_gb=ram_gb, gpu_name=gpu_name, vram_gb=vram_gb,
                    cpu_cores=8, platform="test")


class TestHardwareProperties(unittest.TestCase):
    def test_has_gpu(self):
        self.assertFalse(make_hw(16).has_gpu)
        self.assertTrue(make_hw(16, "RTX 4060", 8.0).has_gpu)

    def test_gpu_vram_enough_7b_boundary(self):
        self.assertFalse(make_hw(16, "GPU", 5.9).gpu_vram_enough_7b)
        self.assertTrue(make_hw(16, "GPU", 6.0).gpu_vram_enough_7b)


class TestHardwareRecommend(unittest.TestCase):
    def test_quality_first_with_vram_uses_7b(self):
        rec = make_hw(16, "RTX 4070", 12.0).recommend(quality_first=True)
        self.assertEqual(rec["tier"], "7b")
        self.assertEqual(rec["model_file"], "Hy-MT3-7B-Q4_K_M.gguf")
        self.assertEqual(rec["ngl"], 99)
        self.assertEqual(rec["asr_model"], "x-asr-160")

    def test_quality_first_without_enough_vram_falls_back(self):
        rec = make_hw(16, "GTX 1650", 4.0).recommend(quality_first=True)
        self.assertEqual(rec["tier"], "1.8b")
        self.assertEqual(rec["ngl"], 99)
        self.assertEqual(rec["asr_model"], "x-asr-160")

    def test_gpu_default_is_latency_optimized_1_8b_full_offload(self):
        rec = make_hw(16, "RTX 4060", 8.0).recommend()
        self.assertEqual(rec["tier"], "1.8b")
        self.assertEqual(rec["model_file"], "Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf")
        self.assertEqual(rec["ngl"], 99)
        self.assertEqual(rec["asr_model"], "x-asr-160")
        self.assertIn("full GPU offload", rec["note"])

    def test_small_vram_gpu_uses_cpu_offload(self):
        rec = make_hw(16, "Tiny GPU", 3.4).recommend()
        self.assertEqual(rec["tier"], "1.8b")
        self.assertEqual(rec["ngl"], 0)
        self.assertEqual(rec["asr_model"], "x-asr-160")

    def test_no_gpu_large_ram(self):
        rec = make_hw(16).recommend()
        self.assertEqual(rec["ngl"], 0)
        self.assertEqual(rec["asr_model"], "x-asr-160")

    def test_no_gpu_medium_ram_uses_streaming_asr(self):
        rec = make_hw(8).recommend()
        self.assertEqual(rec["tier"], "1.8b")
        self.assertEqual(rec["ngl"], 0)
        self.assertEqual(rec["asr_model"], "x-asr-160")

    def test_no_gpu_low_ram_uses_streaming_asr(self):
        rec = make_hw(4).recommend()
        self.assertEqual(rec["tier"], "1.8b")
        self.assertEqual(rec["ngl"], 0)
        self.assertEqual(rec["asr_model"], "x-asr-160")


if __name__ == "__main__":
    unittest.main()
