"""ASR 转录结果后处理：繁转简、幻觉过滤、口癖压缩与规范化。

在送入翻译引擎之前先提高源文本质量：
  1. 过滤 Whisper 在静音/低信噪比下常见的片尾/字幕组幻觉（如"字幕by索兰娅"、"谢谢大家收看"等）；
  2. 将繁体中文统一规范为简体中文；
  3. 清理多余空白与连续循环幻觉片段。
"""
from __future__ import annotations

import re

from .zh_conv import to_simplified

# 常见 Whisper 静音/低音量幻觉整句或高频水印片段（匹配时视作噪声丢弃）
_HALLUCINATION_EXACT = {
    "字幕by索兰娅",
    "字幕 by 索兰娅",
    "索兰娅",
    "谢谢大家收看拜拜",
    "谢谢大家收看",
    "感谢收看",
    "请不吝点赞订阅转发",
    "请不吝点赞 订阅 转发",
    "请订阅我的频道",
    "欢迎订阅",
    "thanks for watching",
    "thank you for watching",
    "thank you for watching!",
    "thank you all for watching, bye.",
    "subtitles by amara.org",
    "amara.org",
    "mbc 뉴스",
    "ご視聴ありがとうございました",
    "視聴ありがとうございました",
}

_HALLUCINATION_SUBSTR = (
    "字幕by索兰娅",
    "字幕 by 索兰娅",
    "請不吝點贊",
    "请不吝点赞",
    "amara.org",
    "subtitle by solania",
    "subtitles by the amara",
)

# 连续重复同一词语/短句 >= 4 次（典型的 Whisper 死循环幻觉）
_REPEAT_LOOP_RE = re.compile(r"(.{2,12}?)\1{3,}", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"\s+")
# 仅标点或无实际字符
_ONLY_PUNCT_RE = re.compile(r"^[\s.,!?;:，。！？；：、…—\-~'\"()（）\[\]]+$")


def is_hallucination(text: str) -> bool:
    """判断一条 ASR 文本是否为 Whisper 典型幻觉/无意义噪音。"""
    if not text:
        return True
    norm = to_simplified(text).strip()
    if not norm or _ONLY_PUNCT_RE.match(norm):
        return True
    lowered = norm.lower().rstrip("。.!！?？")
    if lowered in _HALLUCINATION_EXACT or norm.lower() in _HALLUCINATION_EXACT:
        return True
    for marker in _HALLUCINATION_SUBSTR:
        if marker in lowered:
            return True
    # 如果整句几乎全由同一短片段重复 4 次以上构成，判定为循环幻觉
    collapsed = _REPEAT_LOOP_RE.sub(r"\1", norm)
    if len(collapsed) <= max(4, len(norm) // 3) and len(norm) >= 12:
        return True
    return False


def clean_asr_text(text: str, simplify_zh: bool = True) -> str:
    """清洗并优化单条 ASR 转录文本；若判定为幻觉则返回空串。"""
    if not text:
        return ""
    cleaned = _MULTI_SPACE_RE.sub(" ", text).strip()
    if simplify_zh:
        cleaned = to_simplified(cleaned)
    if is_hallucination(cleaned):
        return ""
    # 压缩轻微口癖/循环重复（如"好的好的好的好的" -> "好的"）
    cleaned = _REPEAT_LOOP_RE.sub(r"\1", cleaned).strip()
    return cleaned
