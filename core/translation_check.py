"""Detect explicit relative-day contradictions only. Do not rewrite meeting text."""
import re

_ZH = ("前天", "昨天", "今天", "明天", "后天")
_EN = ("the day before yesterday", "yesterday", "today", "tomorrow", "the day after tomorrow")
_DAYS = dict(zip(_ZH, _EN))
_DAYS.update(dict(zip(_EN, _EN)))
_DAYS.update(dict.fromkeys(("this morning", "this afternoon", "this evening", "tonight"), "today"))
_EN_DAYS = re.compile(r"\b(?:the day before yesterday|the day after tomorrow|yesterday|today|"
                      r"tomorrow|this morning|this afternoon|this evening|tonight)\b", re.I)
_ZH_DAYS = re.compile(r"(?<!大)前天|昨天|今天|明天|(?<!大)后天")


def conflicting_day(source: str, translation: str, target: str) -> tuple[str, str] | None:
    """Return a glossary hint only when each side has one unambiguous, different day."""
    to_en = target in ("英语", "English")
    if not to_en and target not in ("中文", "简体中文"):
        return None
    src_re, dst_re = (_ZH_DAYS, _EN_DAYS) if to_en else (_EN_DAYS, _ZH_DAYS)
    src = src_re.findall(source)
    if len(src) != 1:
        return None
    dst = dst_re.findall(translation)
    day = _DAYS[src[0].lower()]
    if len(dst) != 1 or _DAYS[dst[0].lower()] == day:
        return None
    return src[0], day if to_en else _ZH[_EN.index(day)]
