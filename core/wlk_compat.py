"""WhisperLiveKit 版本自适应配置构造（仅依赖标准库，可独立单元测试）。

背景：
    方案文档按 WLK 0.2.28 设计，但 PyPI 实际最高版本为 0.2.19。
    0.2.19 的 WhisperLiveKitConfig 不存在 pause_segmentation_seconds /
    max_buffered_audio / retention_seconds 三个字段，直接传参会触发 TypeError。

策略：
    运行时以 dataclasses.fields(当前配置类) 为准动态过滤配置字典，
    被过滤字段输出中文 [警告] 与降级说明；若过滤后仍 TypeError，
    给出"当前版本 + 支持字段"的清晰中文错误，而不是裸 traceback。
"""
from __future__ import annotations

import importlib.metadata
import logging
from dataclasses import fields, is_dataclass, replace
from typing import Any, Callable, Iterable, Mapping

log = logging.getLogger("wlk-compat")


def common_prefix_size(left: list, right: list, limit: int) -> int:
    """Compare in native list slices, narrowing only the region that changed."""
    if (left if len(left) == limit else left[:limit]) == (right if len(right) == limit else right[:limit]):
        return limit
    lo, hi = 0, limit
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if left[lo:mid] == right[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


class FrameReader:
    """Reuse serialized WLK rows without retaining mutable Segment or token objects."""

    def __init__(self) -> None:
        self._keys: list[tuple] = []
        self._rows: list[dict] = []
        self._front = None
        if wlk_version() == "0.2.19":
            from whisperlivekit.timed_objects import FrontData
            self._front = FrontData

    def read(self, response) -> dict:
        # This version's FrontData.to_dict filters empty non-speech rows and formats
        # two timestamps per segment. Other WLK versions retain their native path.
        if type(response) is not self._front:
            return response.to_dict()
        lines = response.lines
        keys = [(s.start, s.end, s.speaker, s.text, s.detected_language, s.translation)
                for s in lines if s.text or s.speaker == -2]
        if len(keys) != len(lines):
            lines = [s for s in lines if s.text or s.speaker == -2]
        # The last segment normally changes. Exclude it from the history search.
        limit = max(0, min(len(keys), len(self._keys)) - 1)
        n = common_prefix_size(keys, self._keys, limit)
        payload = replace(response, lines=lines[n:]).to_dict()
        payload["lines"] = self._rows[:n] + payload["lines"]
        self._keys = keys
        self._rows = payload["lines"]
        return payload

# 原方案参数在当前 WLK 版本缺失时的降级说明（仅用于警告文本，不臆造新 API）。
DEGRADATION_NOTES: dict[str, str] = {
    "pause_segmentation_seconds": (
        "0.2.19 无按停顿时长切句的参数，切句由 SimulStreaming 的 "
        "frame_threshold 或 LocalAgreement 的 buffer_trimming(_sec) 控制，"
        "已回退到 WLK 默认值"
    ),
    "max_buffered_audio": (
        "0.2.19 无音频缓冲上限参数，已回退到 WLK 内部缓冲策略"
    ),
    "retention_seconds": (
        "0.2.19 无会话保留时长参数，长会话内存约束已回退到 WLK 默认行为"
    ),
}

WarnFn = Callable[[str, Any, Any], None]


def supported_field_names(config_cls: type) -> set[str]:
    """获取当前配置类实际支持的字段名集合；非 dataclass 返回空集合。"""
    if not is_dataclass(config_cls):
        return set()
    return {f.name for f in fields(config_cls)}


def filter_config_fields(
    raw: Mapping[str, Any],
    supported: Iterable[str],
    warn: WarnFn | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """按受支持字段过滤配置，返回 (保留配置, 被过滤字段名列表)。"""
    emit = warn if warn is not None else log.warning
    allowed = set(supported)
    kept: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in raw.items():
        if key in allowed:
            kept[key] = value
            continue
        dropped.append(key)
        note = DEGRADATION_NOTES.get(key, "该参数在当前 WLK 版本中不存在")
        emit(
            "[警告] 当前 WLK 版本不支持配置参数 %s，已忽略（原方案文档版本有误）：%s",
            key, note,
        )
    return kept, dropped


def wlk_version(config_cls: type | None = None) -> str:
    """尽力读取已安装的 WLK 版本；未安装或读取失败返回 '未知'。"""
    name = "whisperlivekit"
    if config_cls is not None:
        module = getattr(config_cls, "__module__", "") or ""
        if module and not module.startswith("tests"):
            name = module.split(".")[0]
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "未知"


def build_wlk_config(
    config_cls: type,
    raw: Mapping[str, Any],
    warn: WarnFn | None = None,
) -> Any:
    """按当前安装的 WLK 版本构造配置实例。

    Args:
        config_cls: 当前版本的 WhisperLiveKitConfig（可注入 mock 便于测试）。
        raw: 方案期望的配置字典，可能含当前版本不支持的字段。
        warn: 可选的警告输出函数，默认使用模块 logger.warning。

    Returns:
        配置类实例。

    Raises:
        TypeError: 配置类不是 dataclass，或过滤后仍无法构造。
    """
    supported = supported_field_names(config_cls)
    if not supported:
        raise TypeError(
            f"[配置错误] {getattr(config_cls, '__name__', config_cls)} "
            "不是 dataclass，无法读取支持字段"
        )
    kept, _ = filter_config_fields(raw, supported, warn)
    try:
        return config_cls(**kept)
    except TypeError as exc:
        raise TypeError(
            f"[配置错误] 当前 WLK 版本 {wlk_version(config_cls)} 构造 "
            f"{config_cls.__name__} 失败：{exc}。"
            f"当前支持字段：{sorted(supported)}。"
            "请核对 .env / 源码中的配置名，或升级/降级 whisperlivekit。"
        ) from exc
