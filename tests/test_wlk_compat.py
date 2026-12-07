"""core/wlk_compat.py 版本自适应配置构造测试。

用 mock 的 WhisperLiveKitConfig（模拟不同字段集）验证：
1. 动态过滤当前版本不支持的字段；
2. 构造不会因多余字段抛 TypeError；
3. 被过滤字段有中文 [警告]；
4. 过滤后仍失败时给出含版本与字段列表的清晰中文错误。

不依赖 whisperlivekit 或任何第三方包，纯标准库即可运行。
"""
import dataclasses
import sys
import unittest

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))

from core import wlk_compat  # noqa: E402


@dataclasses.dataclass
class ConfigLike019:
    """模拟 WLK 0.2.19：无 pause / max_buffered / retention 字段。"""

    backend: str = "auto"
    model_size: str = "base"
    lan: str = "auto"
    frame_threshold: int = 25
    pcm_input: bool = False
    host: str = "localhost"
    port: int = 8000


@dataclasses.dataclass
class ConfigLikeFuture:
    """模拟未来版本：原方案三个字段重新支持，其余字段也齐备。"""

    backend: str = "auto"
    model_size: str = "base"
    lan: str = "auto"
    frame_threshold: int = 25
    pcm_input: bool = False
    host: str = "localhost"
    port: int = 8000
    pause_segmentation_seconds: float = 2.0
    max_buffered_audio: float = 30.0
    retention_seconds: float = 3600.0


@dataclasses.dataclass
class ConfigLikeStrict:
    """模拟过滤后仍失败的版本：合法字段也抛 TypeError。"""

    backend: str = "auto"

    def __post_init__(self):
        raise TypeError("simulated internal failure")


class WarnCollector:
    """可调用的警告收集器，记录格式化后的文本。"""

    def __init__(self):
        self.messages: list[str] = []

    def __call__(self, fmt: str, *args) -> None:
        self.messages.append(fmt % args if args else fmt)


def desired_raw() -> dict:
    """还原 03_server.py 中 WLK_DESIRED_CONFIG 的关键结构。"""
    return {
        "backend": "faster-whisper",
        "model_size": "small",
        "lan": "zh",
        "frame_threshold": 18,
        "pcm_input": True,
        "host": "127.0.0.1",
        "port": 8000,
        "pause_segmentation_seconds": 2.0,
        "max_buffered_audio": 30.0,
        "retention_seconds": 3600.0,
    }


class TestSupportedFieldNames(unittest.TestCase):
    def test_matches_dataclass_fields_exactly(self):
        names = wlk_compat.supported_field_names(ConfigLike019)
        self.assertEqual(names, {
            "backend", "model_size", "lan", "frame_threshold",
            "pcm_input", "host", "port",
        })

    def test_non_dataclass_returns_empty_set(self):
        self.assertEqual(wlk_compat.supported_field_names(dict), set())


class TestFilterConfigFields(unittest.TestCase):
    def test_drops_unsupported_fields_and_warns_each(self):
        warn = WarnCollector()
        kept, dropped = wlk_compat.filter_config_fields(
            desired_raw(), wlk_compat.supported_field_names(ConfigLike019), warn)
        self.assertEqual(kept, {
            "backend": "faster-whisper", "model_size": "small", "lan": "zh",
            "frame_threshold": 18, "pcm_input": True,
            "host": "127.0.0.1", "port": 8000,
        })
        self.assertEqual(dropped, [
            "pause_segmentation_seconds", "max_buffered_audio", "retention_seconds",
        ])
        self.assertEqual(len(warn.messages), 3)
        for message, field_name in zip(warn.messages, dropped):
            self.assertIn("[警告]", message)
            self.assertIn("当前 WLK 版本不支持配置参数", message)
            self.assertIn(field_name, message)
            self.assertIn("原方案文档版本有误", message)

    def test_degradation_note_for_pause_segmentation(self):
        warn = WarnCollector()
        wlk_compat.filter_config_fields(
            {"pause_segmentation_seconds": 1.0}, {"backend"}, warn)
        self.assertEqual(len(warn.messages), 1)
        self.assertIn("frame_threshold", warn.messages[0])
        self.assertIn("回退", warn.messages[0])

    def test_no_warning_when_all_fields_supported(self):
        warn = WarnCollector()
        kept, dropped = wlk_compat.filter_config_fields(
            {"backend": "auto", "port": 8001},
            wlk_compat.supported_field_names(ConfigLike019), warn)
        self.assertEqual(kept, {"backend": "auto", "port": 8001})
        self.assertEqual(dropped, [])
        self.assertEqual(warn.messages, [])


class TestBuildWlkConfig(unittest.TestCase):
    def test_missing_fields_version_does_not_raise(self):
        warn = WarnCollector()
        cfg = wlk_compat.build_wlk_config(ConfigLike019, desired_raw(), warn)
        self.assertIsInstance(cfg, ConfigLike019)
        self.assertEqual(cfg.backend, "faster-whisper")
        self.assertEqual(cfg.model_size, "small")
        self.assertEqual(len(warn.messages), 3)

    def test_future_version_keeps_every_desired_field(self):
        warn = WarnCollector()
        cfg = wlk_compat.build_wlk_config(ConfigLikeFuture, desired_raw(), warn)
        self.assertEqual(cfg.pause_segmentation_seconds, 2.0)
        self.assertEqual(cfg.max_buffered_audio, 30.0)
        self.assertEqual(cfg.retention_seconds, 3600.0)
        self.assertEqual(warn.messages, [])

    def test_unknown_field_not_in_desired_also_filtered(self):
        warn = WarnCollector()
        cfg = wlk_compat.build_wlk_config(
            ConfigLike019, {"backend": "auto", "typo_field": 1}, warn)
        self.assertEqual(cfg.backend, "auto")
        self.assertIn("typo_field", warn.messages[0])
        self.assertIn("该参数在当前 WLK 版本中不存在", warn.messages[0])

    def test_non_dataclass_raises_chinese_error(self):
        with self.assertRaises(TypeError) as ctx:
            wlk_compat.build_wlk_config(dict, {"backend": "auto"})
        self.assertIn("[配置错误]", str(ctx.exception))
        self.assertIn("不是 dataclass", str(ctx.exception))

    def test_post_filter_typeerror_has_version_and_supported_fields(self):
        warn = WarnCollector()
        with self.assertRaises(TypeError) as ctx:
            wlk_compat.build_wlk_config(ConfigLikeStrict, {"backend": "auto"}, warn)
        message = str(ctx.exception)
        self.assertIn("[配置错误]", message)
        self.assertIn("当前 WLK 版本", message)
        self.assertIn("当前支持字段", message)
        self.assertIn("backend", message)
        self.assertIn("simulated internal failure", message)


if __name__ == "__main__":
    unittest.main()
