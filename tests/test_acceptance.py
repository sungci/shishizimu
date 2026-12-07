"""07_acceptance.py 质量评估纯函数测试。"""
import importlib.util
import sys
import unittest

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))


def _load_acceptance():
    spec = importlib.util.spec_from_file_location("acc07", str(ROOT / "07_acceptance.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


ACC = _load_acceptance()


class TestAcceptanceEvaluation(unittest.TestCase):
    def test_valid_translation_passes(self):
        case = ("TC-03", "法力涌动和冷却缩减都需要调整。",
                ["Mana Surge", "Cooldown Reduction"], 0.3, "glossary")
        res = ACC.evaluate(
            case,
            "Both Mana Surge and Cooldown Reduction need adjustment.",
            420.0, 1500.0, "hy-mt3-1.8b",
        )
        self.assertTrue(res["pass"])

    def test_explanation_prefix_fails(self):
        case = ("TC-01", "今天天气真好。", ["weather", "nice"], 0.3, "daily")
        res = ACC.evaluate(case, "Translation: The weather is nice today.", 300.0, 1500.0, "m")
        self.assertFalse(res["pass"])
        self.assertFalse(res["checks"]["no_explanation"])

    def test_latency_above_threshold_fails(self):
        case = ("TC-01", "今天天气真好。", ["weather", "nice"], 0.3, "daily")
        res = ACC.evaluate(case, "The weather is nice today.", 1600.0, 1500.0, "m")
        self.assertFalse(res["pass"])
        self.assertFalse(res["checks"]["latency_ok"])

    def test_empty_boundary(self):
        case = ("TC-12", "", [], 0.0, "empty_boundary")
        self.assertTrue(ACC.evaluate(case, "", 10.0, 1500.0, "m")["pass"])
        self.assertFalse(ACC.evaluate(case, "unexpected", 10.0, 1500.0, "m")["pass"])
        self.assertEqual(ACC.call_mt("http://127.0.0.1:1/unused", "   ", 1.0), ("", 0.0))

    def test_keyword_variant_tuples(self):
        case = ("TC-02", "明天下午三点开会。", [("3", "three"), ("meeting",)], 0.3, "daily")
        self.assertTrue(ACC.evaluate(case, "Meeting at three tomorrow.", 200.0, 1500.0, "m")["pass"])
        self.assertFalse(ACC.evaluate(case, "Lunch at noon tomorrow.", 200.0, 1500.0, "m")["pass"])


if __name__ == "__main__":
    unittest.main()
