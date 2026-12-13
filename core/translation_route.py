"""Route whole X-ASR clauses without an auxiliary language classifier."""
import re

_CJK = re.compile(r"[\u3400-\u9fff]")
_LATIN = re.compile(r"[a-zA-Z]+(?:[-'’][A-Za-z]+)*")
_TECH = {"api", "usb", "cpu", "gpu", "sdk", "http", "https", "tcp", "ip",
         "sql", "html", "wifi", "ai", "ui", "ux", "ram", "it", "usb-c", "json", "pdf"}
_CODE = re.compile(r"\b(?:[A-Z]\s+){1,4}[A-Z]\b")
_RUN = re.compile(r"[A-Za-z0-9$%€£][^，。！？；：、\u3400-\u9fff\n]*")
_RESPONSES = {"yes", "no", "stop", "hello", "thanks", "okay", "welcome", "sorry", "confirmed", "agreed"}


def english_phrases(text: str) -> tuple[str, ...]:
    """In a mixed utterance, request just the English spans. Preserve the full source separately."""
    mixed = bool(_CJK.search(text))
    spans = _RUN.findall(text) if mixed else (text,)
    result = []
    for span in spans:
        span = span.strip(" ,;:")
        words = _LATIN.findall(_CODE.sub(lambda m: m[0].replace(" ", ""), span))
        if not words:
            continue
        ordinary = [w for w in words if w.lower() not in _TECH and not (w.isupper() and len(w) <= 5)]
        if ordinary and len(words) > len(ordinary) and all(w.lower() in {"and", "or", "vs"} for w in ordinary):
            if not any(w.lower() in _RESPONSES for w in words):
                continue
        if not ordinary and not any(w.lower() in _RESPONSES for w in words):
            if mixed or all(w.lower() in _TECH for w in words) or len(words) < 2:
                continue
        if mixed and len(words) < 2 and words[0].lower() not in _RESPONSES:
            continue
        result.append(span)
    return tuple(result)


def plan(text: str, target: str) -> tuple[str, ...]:
    if target in ("不翻译", "none", "None"):
        return ()
    if target in ("简体中文", "中文", "Chinese", "zh"):
        return english_phrases(text)
    if target in ("英语", "English") and not _CJK.search(text):
        return ()
    return (text,)
