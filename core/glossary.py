"""内置术语表加载、按句双向匹配与 ASR/润色上下文提示生成。

仅使用 Python 标准库，供 `03_server.py` 与单元测试共同复用。
"""
from __future__ import annotations

from collections import Counter
import csv
import io
import os
import re
import unicodedata
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Sequence

from . import rail_terms, term_senses, term_diagnostics
from .phonetic import PhoneticIndex, protected
from .english_phonetic import EnglishIndex
from .english_evidence import FinalEvidence
from .term_context import SCENES, SCENE_CUES, OFF_TOPIC, ScopedTerms

DEFAULT_GLOSSARY_ID = "铁道工程"
NONE_GLOSSARY_ID = "none"
NONE_GLOSSARY_LABEL = "不使用术语表"
SUPPORTED_GLOSSARY_EXTS: tuple[str, ...] = (".txt", ".csv")

_ZH_HEADER_TOKENS = frozenset({"src", "source", "zh", "cn", "原文", "中文", "源词", "术语", "中文术语"})
_EN_HEADER_TOKENS = frozenset({"dst", "target", "en", "译文", "英文", "目标词", "译法", "英文译名"})
_PAREN_ACRONYM_RE = re.compile(r"\(([A-Z][A-Z0-9\-]{1,10})\)$")
_CLEAN_ZH_TGT = frozenset({"简体中文", "中文"})


@dataclass(frozen=True)
class GlossarySnapshot:
    """不可变词表内存快照：供字幕回填、调度与异步翻译零 I/O 复用。"""

    glossary_id: str
    name: str
    path: str
    mtime: float
    revision: int
    cache_version: str
    entries: tuple[dict[str, str], ...]
    asr_hints: tuple[str, ...]
    full_prompt: str

    def __post_init__(self):
        if self.entries:
            entries = self.entries if isinstance(self.entries, (IndexedTerms, ScopedTerms)) else IndexedTerms(self.entries)
            # Compile on the reload thread, before publishing this version.
            _ = entries.lookup
            object.__setattr__(self, "entries", entries)


def _is_header_pair(src: str, dst: str) -> bool:
    return src.strip().lower() in _ZH_HEADER_TOKENS and dst.strip().lower() in _EN_HEADER_TOKENS


def _parse_data_cols(stripped_line: str, *, prefer_csv: bool = False) -> list[str]:
    """按文件格式解析单行术语记录（TSV 优先制表符，CSV 使用 csv.reader）。"""
    if prefer_csv:
        return [c.strip() for c in next(csv.reader(io.StringIO(stripped_line)), [])]
    if "\t" in stripped_line:
        return [c.strip() for c in stripped_line.split("\t")]
    if "," in stripped_line:
        return [c.strip() for c in next(csv.reader(io.StringIO(stripped_line)), [])]
    return []


def normalize_glossary_id(raw: str | None, fallback: str = DEFAULT_GLOSSARY_ID) -> str:
    """规范化术语表标识（兼容文件路径或空值）。"""
    val = str(raw or "").strip()
    if not val:
        return fallback
    # Old 3.1 bookmarks may still identify a sub-table.
    if val.startswith("交通工程::"):
        return "交通工程"
    low = val.lower()
    if low in (NONE_GLOSSARY_ID, "off", "disabled", "不使用", NONE_GLOSSARY_LABEL.lower()):
        return NONE_GLOSSARY_ID
    if val in (NONE_GLOSSARY_LABEL,):
        return NONE_GLOSSARY_ID
    if any(sep in val for sep in ("/", "\\")):
        return Path(val).stem or fallback
    for ext in SUPPORTED_GLOSSARY_EXTS:
        if low.endswith(ext) and len(val) > len(ext):
            return val[:-len(ext)]
    return val


def parse_glossary_text(
    raw_text: str,
    default_name: str = "",
    *,
    prefer_csv: bool = False,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """解析术语表文本（支持 `# @name:`、`# @asr_hints:` 元信息，TSV 与 CSV）。"""
    meta: dict[str, Any] = {"name": default_name, "asr_hints": []}
    entries: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            directive = line[1:].strip()
            low_dir = directive.lower()
            if low_dir.startswith("@name:") or low_dir.startswith("name:"):
                name_val = directive.split(":", 1)[1].strip()
                if name_val:
                    meta["name"] = name_val
            elif low_dir == "@categories: enabled":
                meta["categories"] = True
            elif low_dir.startswith("@asr_hints:") or low_dir.startswith("asr_hints:"):
                hints_raw = directive.split(":", 1)[1].strip()
                hints = [h.strip() for h in re.split(r"[,，、;；|]+", hints_raw) if h.strip()]
                if hints:
                    meta["asr_hints"].extend(hints)
            continue

        cols = _parse_data_cols(line, prefer_csv=prefer_csv)
        if len(cols) < 2:
            continue
        src, dst = cols[0], cols[1]
        note = cols[2] if len(cols) >= 3 else ""
        if not src or not dst:
            continue
        if not entries and _is_header_pair(src, dst):
            continue

        dedup_key = (src.lower(), dst.lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        entry = {"src": src, "dst": dst, "note": note}
        if not prefer_csv:
            for field, value in zip(("zh_aliases", "en_aliases", "risk"), cols[3:6]):
                if value:
                    entry[field] = value
        entries.append(entry)

    return meta, entries


def load_glossary_file(path: Path | str) -> dict[str, Any]:
    """读取单个术语表文件并返回元数据、词条与 mtime。"""
    p = Path(path)
    if not p.is_file():
        return {
            "id": p.stem,
            "name": p.stem,
            "path": str(p),
            "mtime": 0.0,
            "asr_hints": [],
            "entries": [],
            "count": 0,
        }
    mtime = os.path.getmtime(p)
    raw_text = p.read_text(encoding="utf-8-sig", errors="replace")
    meta, entries = parse_glossary_text(raw_text, default_name=p.stem, prefer_csv=(p.suffix.lower() == ".csv"))
    name = str(meta.get("name") or p.stem)
    groups = {}
    if meta.get("categories"):
        groups = Counter(e["note"] for e in entries if e["note"])
    hints = list(dict.fromkeys(meta.get("asr_hints") or [e["src"] for e in entries[:16]]))
    return {
        "id": p.stem,
        "name": name,
        "categories": groups,
        "path": str(p),
        "mtime": mtime,
        "asr_hints": hints,
        "entries": IndexedTerms(entries, scene=p.stem if p.stem in SCENES else ""),
        "count": len(entries),
    }


def append_glossary_entry(path: Path | str, src: str, dst: str, note: str = "") -> None:
    """按目标文件格式（`.csv` 使用 `csv.writer`，其他按 TSV）追加一条术语，保留已有表头与末尾换行规范。"""
    for val in (src, dst, note):
        if any(ch in val for ch in ("\t", "\r", "\n")):
            raise ValueError("tab/newline characters are not allowed")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    is_csv = p.suffix.lower() == ".csv"
    needs_nl = False
    if p.exists() and p.stat().st_size > 0:
        with p.open("rb") as rf:
            rf.seek(-1, os.SEEK_END)
            needs_nl = rf.read(1) not in (b"\n", b"\r")

    if is_csv:
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        row = [src, dst, note] if note else [src, dst]
        writer.writerow(row)
        payload = ("\n" if needs_nl else "") + buf.getvalue()
    else:
        line = f"{src}\t{dst}\t{note}\n" if note else f"{src}\t{dst}\n"
        payload = ("\n" if needs_nl else "") + line

    with p.open("a", encoding="utf-8", newline="") as wf:
        wf.write(payload)


def remove_glossary_entry(path: Path | str, src: str, *, category: str = "") -> int:
    """按文件实际格式解析源词并删除匹配记录，保留其余记录、表头、注释与元数据。"""
    p = Path(path)
    target_src = (src or "").strip()
    if not target_src or not p.is_file():
        return 0

    raw_bytes = p.read_bytes()
    had_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    is_csv = p.suffix.lower() == ".csv"

    kept_lines: list[str] = []
    removed = 0
    seen_data = False
    for raw_line in text.splitlines(keepends=True):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            kept_lines.append(raw_line)
            continue
        cols = _parse_data_cols(stripped, prefer_csv=is_csv)
        if len(cols) >= 2 and not seen_data and _is_header_pair(cols[0], cols[1]):
            kept_lines.append(raw_line)
            continue
        if len(cols) >= 2 and cols[0] and cols[1]:
            seen_data = True
            if cols[0] == target_src and (not category or len(cols) > 2 and cols[2] == category):
                removed += 1
                continue
        elif not category and cols and cols[0] == target_src:
            removed += 1
            continue
        kept_lines.append(raw_line)

    if removed:
        out_bytes = "".join(kept_lines).encode("utf-8")
        if had_bom:
            out_bytes = b"\xef\xbb\xbf" + out_bytes
        p.write_bytes(out_bytes)
    return removed


def list_glossaries(
    glossaries_dir: Path | str,
    *,
    include_none: bool = True,
    extra_file: Path | str | None = None,
) -> list[dict[str, Any]]:
    """扫描术语表目录下的 `.txt`/`.csv` 文件；默认将 `铁道工程` 排在首位。"""
    gdir = Path(glossaries_dir)
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    if gdir.is_dir():
        candidates = sorted(
            (p for p in gdir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_GLOSSARY_EXTS),
            key=lambda p: (SCENES.index(p.stem) if p.stem in SCENES else len(SCENES) + (p.stem != "交通工程"), p.stem.lower()),
        )
        for p in candidates:
            info = load_glossary_file(p)
            if info["id"] in seen_ids:
                continue
            seen_ids.add(info["id"])
            items.append({
                "id": info["id"],
                "name": info["name"],
                "path": info["path"],
                "count": info["count"],
                "mtime": info["mtime"],
                "builtin": info["id"] in SCENES,
            })

    if extra_file:
        ep = Path(extra_file)
        if ep.is_file() and ep.stem not in seen_ids and ep.stem != NONE_GLOSSARY_ID:
            info = load_glossary_file(ep)
            seen_ids.add(info["id"])
            items.append({
                "id": info["id"],
                "name": info["name"],
                "path": info["path"],
                "count": info["count"],
                "mtime": info["mtime"],
                "builtin": False,
            })

    if include_none:
        items.append({
            "id": NONE_GLOSSARY_ID,
            "name": NONE_GLOSSARY_LABEL,
            "path": "",
            "count": 0,
            "mtime": 0.0,
            "builtin": False,
        })
    return items


def resolve_glossary_path(
    glossary_id: str | None,
    glossaries_dir: Path | str,
    *,
    legacy_file: Path | str | None = None,
) -> Path | None:
    """根据术语表 ID 解析实际文件路径；`none` 返回 None。"""
    gid = normalize_glossary_id(glossary_id, fallback=DEFAULT_GLOSSARY_ID)
    if gid == NONE_GLOSSARY_ID:
        return None

    gdir = Path(glossaries_dir)
    if gdir.is_dir():
        for ext in SUPPORTED_GLOSSARY_EXTS:
            candidate = gdir / f"{gid}{ext}"
            if candidate.is_file():
                return candidate
        # 支持按显示名称匹配 (# @name:)
        for p in sorted(gdir.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_GLOSSARY_EXTS:
                info = load_glossary_file(p)
                if info["name"] == gid or info["id"].lower() == gid.lower():
                    return p

    if legacy_file:
        lp = Path(legacy_file)
        if lp.is_file() and (
            not glossary_id
            or lp.stem == gid
            or str(lp) == str(glossary_id).strip()
        ):
            return lp
    return None


def _english_variants(dst: str) -> list[str]:
    """拆分英文译名中的分号备选词及括号缩写，用于 EN->ZH 匹配。"""
    variants: list[str] = []
    for part in re.split(r"[;；]+|\s+/\s+", dst):
        clean = part.strip()
        if not clean:
            continue
        variants.append(clean)
        no_paren = re.sub(r"\s*\([^)]*\)", "", clean).strip()
        if no_paren and no_paren != clean:
            variants.append(no_paren)
        for acro in _PAREN_ACRONYM_RE.findall(clean):
            variants.append(acro)
    return [v for v in variants if len(v) >= 2]


# Only extend a known bilingual pair. A custom dictionary can override its meaning.
_ALIASES = {
    ("接触网", "Overhead contact system (OCS)"): ("catenary", "overhead catenary system", "overhead contact line"),
    ("高速铁路", "High-speed railway (HSR)"): ("high speed rail", "high speed railroad"),
    ("轨枕", "Sleeper"): ("railway sleeper", "railroad tie", "cross tie", "crosstie"),
    ("无砟轨道", "Ballastless track"): ("slab track", "ballast less track"),
    ("道岔", "Turnout"): ("railway turnout", "railroad turnout"),
    ("轨距", "Track gauge"): ("rail gauge",),
}
_ASR_FORMS = {"无渣轨道": "无砟轨道", "无碴轨道": "无砟轨道", "有碴轨道": "有砟轨道",
              "隧道仰供": "隧道仰拱", "隧道仰弓": "隧道仰拱"}
_GAP = re.compile(r"[\s‐‑‒–—−-]+")
_SEPARATED = re.compile(r"(?<![A-Za-z0-9])(?:[A-Z][. ]+){1,5}[A-Z](?![A-Za-z0-9])")
_ACRONYM = re.compile(r"(?=.{2,16}$)[A-Z][A-Z0-9]*(?:[-/][A-Z0-9]+)*")
_AT_ELECTRICAL = re.compile(
    r"\s*(?:(?:traction power|power supply|feeder|substation|transformer|autotransformer|neutral section)\b"
    r"|供电|馈线|变电所|变压器|所址|牵引|中性点|自耦)", re.I)
_AT_PREPOSITION = re.compile(r"\b(?:look(?:ed|ing|s)?|meet(?:ing)?|arrive[ds]?|start(?:s|ed)?|aim(?:ed|ing)?) $", re.I)


def _surface(text):
    """Keep case and token boundaries until acronym disambiguation is complete."""
    text = unicodedata.normalize("NFKC", text)
    text = _GAP.sub(" ", text).strip()
    text = re.sub(r"\b(CRTS) (?=I{1,3}型)", r"\1", text, flags=re.I)
    return _SEPARATED.sub(lambda m: re.sub(r"[. ]", "", m[0]), text)


def _fold(surface):
    # U+0130 expands in lower(). Span coordinates must stay in the original surface.
    lower = surface.lower()
    return lower if len(lower) == len(surface) else "".join(c.lower()[0] for c in surface)


def _normalize(text):
    return _fold(_surface(text))


def _term_key(term):
    # Normalize separators on both sides but keep the case constraint on
    # structured abbreviations, e.g. IS-IS must never match the words “is is”.
    return _surface(term) if _ACRONYM.fullmatch(term) else _normalize(term)


@lru_cache(maxsize=4096)
def _forms(dst):
    variants = set(_english_variants(dst))
    forms = set()
    for raw in variants:
        key = _term_key(raw)
        forms.add(key)
        if raw.isupper() or not key[-1:].isalpha() or key.endswith(("ss", "ics")):
            continue
        if re.search(r"[^aeiou]y$", key):
            forms.add(key[:-1] + "ies")
        elif key.endswith(("ch", "sh", "x", "z")):
            forms.add(key + "es")
        elif not key.endswith("s"):
            forms.add(key + "s")
    return frozenset(forms)


def _aliases(entry, field):
    return (s for part in entry.get(field, "").split("|") if (s := part.strip()))


def _entry_forms(entry):
    yield from _forms(entry["dst"])
    yield from _entry_alias_forms(entry)


class IndexedTerms(tuple):
    """An immutable sequence per reload. The viewer, drafts and finals share one index."""

    def __new__(cls, entries=(), *, scene=""):
        obj = super().__new__(cls, entries)
        obj.scene = scene
        return obj

    @cached_property
    def lookup(self):
        # A reload replaces the sequence, never mutates the active index.
        return _TermIndex(self)


def _lookup(entries):
    if isinstance(entries, (IndexedTerms, ScopedTerms)):
        return entries.lookup
    return _TermIndex(entries)


# Only the copy sent to MT is corrected. Keep the transcript and journal intact.
_CONTEXT_REPAIRS = (
    (re.compile(r"道岔|钢轨|扣件|铁路|铺轨|轨道|道床|车站"), re.compile(r"鬼枕|轨诊|鬼诊"), "轨枕"),
    (re.compile(r"隧道|铺设|铁路|道床|板式|双块式|轨枕"), re.compile(r"无闸轨道|无扎轨道"), "无砟轨道"),
    (re.compile(r"设计速度|线路方案|列车|铁路工程"), re.compile(r"成绩铁路"), "城际铁路"),
)


def _weights(entries, surface):
    recent = getattr(entries, "recent", ())
    if not recent or term_senses.TOPIC_SHIFT.search(surface):
        return {}
    if entries.scene == DEFAULT_GLOSSARY_ID and OFF_TOPIC.search(surface):
        # Revenue can describe vehicle utilization. Keep only its explicit
        # referent; a finance/retail conflict still vetoes the word locally.
        if (re.search(r"\bstock\b.{0,48}\bin use\b", surface, re.I)
                and all(m[0].lower() == "revenue" for m in OFF_TOPIC.finditer(surface))):
            return {k: v for k, v in recent if k == "@机车车辆"}
        return {}
    return dict(recent)


def _domain(text, entries):
    rx = SCENE_CUES.get(getattr(entries, "scene", ""), _DOMAIN)
    return bool(rx.search(text))


def corrected_final(text, entries):
    """Additional evidence is consulted only by the independent MT final."""
    if not text or getattr(entries, "scene", "") not in SCENES or protected(text):
        return text
    return _lookup(entries).final_evidence.repair(text, _weights(entries, text), term_spans(text, entries))


def corrected_input(text, entries):
    """Only repair the copy passed to MT, never edit the transcript."""
    if not entries:
        return text
    if not re.search("[一-鿿]", text):
        if protected(re.sub(r"(?<=[a-zA-Z])’(?=[a-zA-Z])", "'", text)):
            return text
        if getattr(entries, "scene", "") not in SCENES or not re.search("[A-Za-z]{3}", text):
            return text
        return _lookup(entries).english.repair(text, _weights(entries, text), term_spans(text, entries))
    if protected(text):
        return text
    if getattr(entries, "scene", "") == DEFAULT_GLOSSARY_ID and (OFF_TOPIC.search(text) or _EVERYDAY.search(text)):
        return text
    index = _lookup(entries)
    enabled = index.sources
    if any(key in text for key in _ASR_FORMS):
        for heard, term in _ASR_FORMS.items():
            if term in enabled and heard not in enabled:
                text = text.replace(heard, term)
    for context, variants, correct in _CONTEXT_REPAIRS:
        if correct in enabled and variants.search(text) and context.search(text):
            text = variants.sub(lambda m: m[0] if m[0] in enabled else correct, text)
    if index.phonetic:
        recent = _weights(entries, text)
        text = index.phonetic.repair(text, tuple(term_spans(text, entries, chinese_only=True)),
                                     recent, _domain(text, entries))
    return text


def _ascii_word(s):
    return s.isascii() and s.isalnum()


def _positions(key, text, *, boundary):
    pos = text.find(key)
    while pos >= 0:
        end = pos + len(key)
        if not boundary or _boundary_ok(key, pos, end, text):
            yield pos
        pos = text.find(key, pos + 1)


_NON_RAIL_TURNOUT = re.compile(
    r"\b(?:voters?|electoral|elections?|voting|polls?|ballots?|attendance|"
    r"(?:record|low|high|great|excellent|good|huge|strong|poor) turnout|turnout (?:rate|at the polls))\b")
_NON_RAIL_SLEEPER = re.compile(r"\b(?:(?:light|heavy|deep|sound|poor) sleepers?|sleeper (?:hits?|agents?|sofas?|trains?|coaches|coach|cars?))\b")
_SUNROOF = re.compile(r"汽车|轿车|开车|车顶|全景天窗|电动天窗|天窗玻璃|关闭?天窗")


# These expressions also mask spurious cues before granting context to nearby terms.
_NON_ENGINEERING = re.compile(
    r"\b(?:bridge (?:the |a )?gap|(?:gained?|gains?|gaining|losing|lost|getting|gets?) (?:some |more )?traction|"
    r"concrete (?:example|information|answer|evidence|step|proposal|idea|plan|detail|result|action|suggestion)s?)\b"
    r"|(?:网络|数字|在线|电商|软件|交易|开发|服务|云)平台"
    r"|(?:上|下|首|这|第[一二三四五六七八九十])一?轮对(?:阵|决|话|手|比|抗)", re.I)

# A household, media or office sense should not activate a railway glossary
# simply because one of its nouns has a second, technical meaning.
_EVERYDAY = re.compile(
    r"\b(?:play(?:ing|ed)? bridge|bridge club|bridge tournament)\b|推拉门|推拉窗|衣柜|窗帘|抽屉|厨房|家具|玩具|赛车游戏|歌曲|球赛|足球|比分|游戏账号|"
    r"\b(?:balcon(?:y|ies)|staircase|handrails?|wardrobe|curtain|cupboard|song|singer|album|"
    r"jazz|guitar|tennis|basketball|soccer|video game|voters?|campaign trail)\b", re.I)
_RAIL_EVIDENCE = re.compile(
    r"铁路|钢轨|隧道|道岔|列车|地铁|动车|轨距|轨枕|道砟|信号机|"
    r"\b(?:railways?|railroads?|track gauge|turnouts?|trainsets?|subways?|sleepers?|pantographs?)\b", re.I)
_PRIOR_CUES = {key: re.compile(rx, re.I) for key, rx in {
    "辙叉": r"磨损|轮缘槽|翼轨",
    "尖轨": r"\b(?:wear|blade|stock rail|nose|switch|points)\b|磨损|密贴|基本轨",
    "股道": r"\b(?:occupied|arrival|departure|station|yard)\b|占用|停车|接发|调车",
    "站台": r"\b(?:passengers?|boarding|departure|train)\b|乘客|上下车|候车|停车",
    "转向架": r"\b(?:wheels?|axles?|frame|suspension)\b|轮对|车轴|轴箱|构架",
}.items()}


def railway_evidence(text):
    """Only unmasked rail evidence may seed a later sentence."""
    if OFF_TOPIC.search(text) or _EVERYDAY.search(text):
        return ""
    text = text.lower()
    for rx in (_NON_ENGINEERING, _NON_RAIL_TURNOUT, _NON_RAIL_SLEEPER):
        text = rx.sub(" ", text)
    return rail_terms.mask_rejected_topics(text)


def _boundary_ok(key, pos, end, text):
    if (_ascii_word(key[0]) and pos and _ascii_word(text[pos - 1])
            or _ascii_word(key[-1]) and end < len(text) and _ascii_word(text[end])):
        return False
    if key in ("turnout", "turnouts") and _NON_RAIL_TURNOUT.search(text):
        return False
    if key in ("sleeper", "sleepers") and _NON_RAIL_SLEEPER.search(text):
        return False
    if key == "天窗" and _SUNROOF.search(text):
        return False
    return True


def _at_ok(surface, pos):
    return not _AT_PREPOSITION.search(surface[:pos]) and _AT_ELECTRICAL.match(surface, pos + 2)


def _term_positions(key, surface, folded):
    text = surface if key.isupper() else folded
    for pos in _positions(key, text, boundary=True):
        if key != "AT" or _at_ok(surface, pos):
            yield pos


# Short words shared with office, software and finance conversations need
# independent evidence in the same utterance before they can steer the model.
_DOMAIN = re.compile(
    r"铁路|高铁|动车|车站|列车|机车|站台|站场|道岔|隧道|路基|轨道|钢轨|轨枕|"
    r"受电弓|接触网|接触线|桥梁|桥墩|桥台|桥面|斜拉桥|涵洞|地铁|公路|路面|高速公路|"
    r"联锁|信号机|调车|行车|闭塞|牵引|变电|供电|电气化|变压器|勘测|测绘|"
    r"基坑|围岩|桩基|地质|水文|边坡|断层|钻孔|混凝土|施工|衬砌|初期支护|工程量|"
    r"土工|碎石|摊铺|沥青|桥跨|主跨|合龙|梁端|预应力|承台|桩身|围堰|桥桩|基床|"
    r"泄漏电流|电缆|绝缘子|避雷器|转向架|轮对|牵引电机|车钩|制动机|制动缸|踏面|"
    r"轨距|轨面|轨腰|道钉|扣件|岔区|人行天桥|过街天桥|限速|股道|坡道|脱轨|水准测量|测量组|水准点|高程|基准点|桥跨|钢筋|道床|道砟|维修天窗|天窗作业|曲线半径|设计速度|里程桩|限界|绝缘接头|既有线|客运|货运|客流|通信机房|"
    r"\b(?:railways?|railroads?|rails?|turnouts?|sleepers?|ballast(?:less)?|metro|"
    r"subways?|viaducts?|bridges?|abutments?|piers?|tunnels?|culverts?|embankments?|"
    r"pantographs?|catenary|interlocking|trackside|traction|substations?|locomotives?|signalling|"
    r"geotechnical|geological|boreholes?|concrete|excavation|chainage|surveying|"
    r"bogies|bogie|wheelsets?|trainsets?|brake cylinders?|couplers?|axle loads?|rolling stock|"
    r"speed restrictions?|crossovers?|switch rails?|points machines?|track bed|surge arresters?|"
    r"pile caps?|prestressed|asphalt|girders?|caissons?|cofferdams?|"
    r"soil liquefaction|rock mass|rock bolts?|shotcrete|tunnel lining|survey crew|control points?|geogrids?|geotextiles?|wheel flanges?|fishplates?|mileposts?|"
    r"marshalling yard|freight yard|wagons?|passenger service|rail yard|track circuits?|design speed|contact wire|primary support|water inflow|passenger train|freight train|track gauge|rail gauge|"
    r"overhead contact system|railway station|train control|HSR|CTCS|ETCS|CRTS|OCS)\b", re.I)
_CONTEXT_EN = frozenset((
    "bearing clip cohesion crossing crossover crown deflection drilling dropper fastening gradient "
    "heading monitoring pile replacement segment stagger transformer "
    "alignment bank base block box branch bridge budget cable capacity carrier channel circuit "
    "class client code connection control cost cut cutting data design development device document "
    "draft drive earth equipment file flow grade ground group head hub input interface joint key "
    "level line link load loop loss maintenance material model module network node number operation "
    "output page path phase pipe pipeline plan platform point port power pressure process project "
    "range rate record reference release report request review route section service signal site "
    "source span speed standard station storage structure support switch system table target team "
    "terminal test track train training transfer transmission transport user version work window"
).split())
_CONTEXT_ZH = frozenset("天窗 平台 系统 数据 网络 接口 节点 管道 开关 站点 线路 信号 计划 设计 结构 施工单位 记录 维护 运输 成本 费用 容量 工程".split())
_DIRECT_EXCLUDE = frozenset(("api", "usb", "cpu", "gpu", "sdk", "it", "ip", "ai"))
# Standalone generic fragments of a technical phrase often have unrelated senses
# even when a railway is mentioned elsewhere in the sentence. Permit compounds.
_GENERIC_FRAGMENTS = frozenset((
    "call calls sign signs record records inspection inspections maintenance repair repairs "
    "testing test tests report reports check checks review reviews design designs work works "
    "operation operations access reference processing support supports construction "
    "system systems plan plans phase phases channel channels contact contacts gauge gauges "
    "记录 维护 测试 检查 检验 报告 施工 维修 设计 处理 调用 测量 运行 专业"
).split())
_PREFERRED = {
    "light rail": "轻轨", "ballast shoulder": "砟肩", "ballast shoulders": "砟肩",
    "pedestrian bridge": "人行天桥", "pedestrian bridges": "人行天桥",
    "railway station": "铁路车站", "railway stations": "铁路车站",
    "ATO": "列车自动运行", "ATP": "列车超速防护",
    "GNSS": "全球导航卫星系统", "global navigation satellite system": "全球导航卫星系统",
    "maintenance window": "天窗", "maintenance windows": "天窗",
    "water inflow": "涌水量", "water inflows": "涌水量",
    "tunnel invert": "隧道仰拱", "tunnel inverts": "隧道仰拱",
    "railway alignment": "线形", "railway alignments": "线形",
    "chinese train control system": "列控系统", "CTCS": "列控系统",
    "tunnel boring machine (tbm) method": "掘进机法",
}


def _preferred(key, context):
    if key in ("expansion joint", "expansion joints"):
        if re.search(r"\b(?:bridges?|viaducts?|decks?|concrete|slabs?)\b", context):
            return "伸缩缝"
        return ""
    if key in ("platform", "platforms"):
        if re.search(r"\b(?:railway|railroad|train|station|passenger|metro|subway)s?\b", context):
            return "站台"
        return ""
    if key in ("refuge", "refuges"):
        bridge = re.search(r"\bbridges?\b|桥", context)
        tunnel = re.search(r"\btunnels?\b|隧道", context)
        if bool(bridge) != bool(tunnel):
            return "避车台" if bridge else "避车洞"
        return ""
    return _PREFERRED.get(key, "")


def _needs_context(key, english):
    if not english:
        return key in _CONTEXT_ZH
    if key in ("maintenance window", "maintenance windows"):
        return True
    if key.isupper():
        # Two-letter initials routinely occur in project names and speech.
        # AT has a stricter electrical-context check at its own position.
        return (len(key) == 2 and key != "AT") or key.lower() in _DIRECT_EXCLUDE
    base = key.removesuffix("s")
    return (key in _CONTEXT_EN or base in _CONTEXT_EN or
            key.endswith("es") and key[:-2] in _CONTEXT_EN or
            key.endswith("ies") and key[:-3] + "y" in _CONTEXT_EN)


class _TermIndex:
    """Prefix and length buckets avoid an O(dictionary size) scan per audio update."""

    def __init__(self, entries):
        self.phonetic = PhoneticIndex(entries) if getattr(entries, "scene", "") else None
        self.sources = set()
        self.heard_targets = {}
        rail = getattr(entries, "scene", "") == DEFAULT_GLOSSARY_ID
        self.forms = {}
        lengths = {}
        for idx, entry in enumerate(entries):
            src, dst = entry["src"], entry["dst"]
            if not src or not dst:
                continue
            if rail and src in rail_terms.HEARD_TERMS:
                # Never guess between two live rows for the same source.
                self.heard_targets[src] = None if src in self.heard_targets else idx
            self.sources.add(src)
            for language, variants in (
                (0, (src,)), (1, _aliases(entry, "zh_aliases")),
                (2, _forms(dst)), (3, _entry_alias_forms(entry)),
            ):
                for value in variants:
                    key = _term_key(value) if language < 2 else value
                    if not key:
                        continue
                    folded = _fold(key)
                    self.forms.setdefault(folded, []).append((language, idx, key))
                    lengths.setdefault(folded[:2], set()).add(len(folded))
        self.lengths = {k: tuple(sorted(v, reverse=True)) for k, v in lengths.items()}
        self.single = any(len(k) == 1 for k in lengths)
        scene = getattr(entries, "scene", "")
        self.english = EnglishIndex(scene, self.forms, entries) if scene in SCENES else None
        self.final_evidence = FinalEvidence(scene, self.forms, entries)

    def scan(self, surface):
        text = _fold(surface)
        for pos, char in enumerate(text):
            if pos and _ascii_word(char) and _ascii_word(text[pos - 1]):
                continue
            lengths = self.lengths.get(text[pos:pos+2], ())
            if self.single and pos + 1 < len(text) and char in self.lengths:
                lengths += (1,)
            for size in lengths:
                end = pos + size
                if end > len(text):
                    continue
                word = text[pos:end]
                forms = self.forms.get(word)
                if forms and _boundary_ok(word, pos, end, text):
                    yield pos, end, forms


def _entry_alias_forms(entry):
    for alias in _ALIASES.get((entry["src"], entry["dst"]), ()):
        yield from _forms(alias)
    for name in _aliases(entry, "en_aliases"):
        yield from _forms(name)


def _raw_offsets(text, surface):
    """Map normalized match offsets back to raw text without a quadratic diff."""
    if text == surface:
        return range(len(text))
    # NFKC may expand a Roman numeral. _surface then only folds separators
    # and removes spaces or periods from acronyms.
    offsets = []
    for pos, char in enumerate(text):
        for unit in unicodedata.normalize("NFKC", char):
            if len(offsets) < len(surface) and _GAP.sub(" ", unit) == surface[len(offsets)]:
                offsets.append(pos)
    return offsets if len(offsets) == len(surface) else None


def term_spans(text, entries, *, chinese_only=False):
    """Return spans in original caption coordinates for both clause splitters."""
    if not entries:
        return
    surface = _surface(text)
    offsets = _raw_offsets(text, surface)
    if offsets is None:  # e.g. a composed combining accent
        surface, offsets = text, range(len(text))
    for pos, end, forms in _lookup(entries).scan(surface):
        if end - pos < 2:
            continue
        if any((not chinese_only or kind < 2) and (not key.isupper() or surface[pos:end] == key)
               for kind, _, key in forms):
            yield offsets[pos], offsets[end - 1] + 1


def _choose(forms, entries, surface, pos, end, to_zh, domain, *, isolated=False, recent=None):
    # A literal canonical form outranks an alias. Never break ties by file order.
    actual = surface[pos:end]
    scene = getattr(entries, "scene", "")
    preferred = term_senses.resolve(scene, surface, pos, end, recent or {}) if scene and actual.isascii() else None
    if preferred is None and scene == DEFAULT_GLOSSARY_ID:
        preferred = rail_terms.sense(surface, pos, end, recent or {})
    if preferred == "" or (isolated and preferred):
        return None
    options = {}
    for kind, idx, key in forms:
        english = kind >= 2
        if key.isupper() and key != actual:
            continue
        if key == "AT" and not _at_ok(surface, pos):
            continue
        if (isolated and not english) or (english and not to_zh and len(key) < 3):
            continue
        item = entries[idx]
        if preferred and item["src"] != preferred:
            continue
        risk = item.get("risk")
        if not preferred and risk and (key in _GENERIC_FRAGMENTS or key == "far end"):
            continue
        topic = item.get("note", "")
        prior = (recent or {}).get(topic, 0)
        supporting = _PRIOR_CUES.get(item["src"]) if prior >= 4 else None
        context = bool(preferred or domain or (supporting and supporting.search(surface)))
        if (getattr(entries, "scene", "") == DEFAULT_GLOSSARY_ID and not context
                and item["src"] in ("测试环境", "自动呼叫", "无线电台")):
            continue
        if (isolated or not context) and (
                risk == "guard" or (risk == "ambiguous" and (english or len(key) <= 2))
                or _needs_context(key, english)):
            continue
        rank = (english != to_zh, kind % 2, -prior)
        if idx not in options or rank < options[idx][0]:
            options[idx] = (rank, key, english)
    if not options:
        # The bare alias has one owner. A confirmed sibling may borrow it only
        # if that concept still has a unique canonical row in this dictionary.
        if (to_zh and preferred and recent and recent.get("@" + preferred, 0) >= 3
                and any(k >= 2 and term_senses.sibling(scene, entries[i]["src"], preferred)
                        for k, i, _ in forms)):
            named = [i for k, i, _ in entries.lookup.forms.get(preferred, ())
                     if k == 0 and entries[i]["src"] == preferred]
            if len(named) == 1:
                return False, named[0], actual.lower(), True
        return None
    rank = min(opt[0] for opt in options.values())
    best = [idx for idx, opt in options.items() if opt[0] == rank]
    if len(best) > 1:
        preferred = _preferred(options[best[0]][1], surface.lower())
        best = [idx for idx in best if entries[idx]["src"] == preferred]
        if len(best) != 1:
            return None
    idx = best[0]
    rank, key, english = options[idx]
    return rank[0], idx, key, english


def match_terms_for_text(source_text, entries, target_lang="英语", *, max_terms=12, correct=True):
    """Prefer the requested direction, then the longest non-overlapping matches."""
    if not source_text or not entries or max_terms <= 0:
        return []
    surface = _surface(corrected_input(source_text, entries) if correct else source_text)
    recent = _weights(entries, surface)
    to_zh = target_lang in _CLEAN_ZH_TGT
    index = _lookup(entries)
    # Preserve offsets and longer compounds while suppressing unrelated short senses.
    folded = _fold(surface)
    masked = [(m.start(), m.end()) for rx in (_NON_ENGINEERING, _NON_RAIL_TURNOUT, _NON_RAIL_SLEEPER)
              if getattr(entries, "scene", "") not in SCENE_CUES for m in rx.finditer(folded)]
    evidence = surface
    for lo, hi in masked:
        evidence = evidence[:lo] + " " * (hi - lo) + evidence[hi:]
    if (getattr(entries, "scene", "") == DEFAULT_GLOSSARY_ID and _EVERYDAY.search(evidence)
            and not _RAIL_EVIDENCE.search(evidence)):
        return []
    domain = _domain(evidence, entries)
    candidates = []
    tracing = term_diagnostics.active()
    for pos, end, forms in index.scan(surface):
        if masked and any(lo <= pos and end <= hi for lo, hi in masked):
            continue
        choice = _choose(forms, entries, surface, pos, end, to_zh, domain, recent=recent)
        if tracing:
            if choice:
                term_diagnostics.note("match", "candidate", entries[choice[1]]["src"])
            else:
                reason = "ambiguous" if len({i for _, i, _ in forms}) > 1 else "veto"
                for _, i, _ in forms:
                    term_diagnostics.note("match", reason, entries[i]["src"])
        if choice:
            secondary, idx, key, english = choice
            candidates.append((secondary, pos - end, pos, idx, key, english))
    # A high-confidence mishearing can contribute one hint at its exact
    # position. It cannot mask a registered name or change the ASR copy.
    heard = set()
    if index.heard_targets and not protected(surface) and not OFF_TOPIC.search(surface):
        for pos, end, term in rail_terms.heard_terms(surface, to_zh):
            idx = index.heard_targets.get(term)
            if idx is None or folded[pos:end] in index.forms:
                continue
            if any(start <= pos and start - length >= end for _, length, start, *_ in candidates):
                continue
            heard.add((idx, pos))
            candidates.append((False, pos - end, pos, idx, surface[pos:end], to_zh))
            break
    if to_zh and "转辙器" in index.sources:
        for m in re.finditer(r"\bswitch(?:es)?\b(?=\s*(?:,|and|or)\s*turnouts?\b)", surface, re.I):
            for kind, idx, _ in index.forms.get("railway switch", ()):
                if kind >= 2 and entries[idx]["src"] == "转辙器":
                    candidates.append((False, -len(m[0]), m.start(), idx, m[0], True))

    selected, occupied, seen = [], [], set()
    for _, neg_len, pos, idx, key, english in sorted(candidates):
        end = pos - neg_len
        if any(start < end and pos < stop for start, stop in occupied):
            continue
        occupied.append((pos, end))
        if idx in seen:
            continue
        seen.add(idx)
        entry = entries[idx]
        if (idx, pos) in heard:
            entry = dict(entry, hypothesis=True)
        if (not to_zh and entry["src"] == "扣件" and entry["dst"] == "Fastening"
                and getattr(entries, "scene", "") == DEFAULT_GLOSSARY_ID and rail_terms.fastening(surface)):
            entry = dict(entry, dst="rail fastening")
        if to_zh and english and _normalize(entry["dst"]) != key:
            entry = dict(entry, matched=key)
        elif not to_zh and not english and _term_key(entry["src"]) != key:
            entry = dict(entry, matched_zh=surface[pos:end])
        selected.append(entry)
        if not recent and len(selected) == max_terms:
            break
    if recent:
        def priority(entry):
            # A previous subject can break ties, but must not let a short
            # reference displace a complete phrase in this sentence.
            phrase = to_zh and " " in entry.get("matched", entry["dst"]).strip()
            return (not phrase, -recent.get(entry.get("note"), 0))
        selected.sort(key=priority)
    return selected[:max_terms]


def standalone_term(source, entries):
    """Only direct-translate a unique, unambiguous standalone English form."""
    if not entries:
        return ""
    surface = _surface(source.strip(" \t\n.。!?！？"))
    if not surface or not surface.isascii() or len(surface) > 80 or surface.lower() in _DIRECT_EXCLUDE:
        return ""
    forms = _lookup(entries).forms.get(surface.lower(), ())
    hit = _choose(forms, entries, surface, 0, len(surface), True, False, isolated=True)
    return entries[hit[1]]["src"] if hit else ""


def repair_translation(source, answer, target, entries):
    """Resolve a single untranslated literal in an otherwise translated final."""
    if not getattr(entries, "scene", "") or target not in (*_CLEAN_ZH_TGT, "英语"):
        return answer
    if not (re.search(r"[一-鿿]", answer) and re.search("[a-zA-Z]", answer)):
        return answer
    if re.search(r"[“”‘’「」\"<>@/]|https?:|译为|怎么说|means?|called", source + answer, re.I):
        return answer
    to_zh = target in _CLEAN_ZH_TGT
    candidates = []
    for e in match_terms_for_text(source, entries, target, correct=False):
        zh, en = e["src"], e["dst"]
        if (e.get("risk") or e.get("hypothesis") or len(zh) < 3 or not re.fullmatch("[一-鿿]+", zh)
                or not re.fullmatch("[a-zA-Z]+(?:[ -][a-zA-Z]+)+", en) or en.isupper()):
            continue
        if to_zh:
            if any(n in answer for n in (zh, *_aliases(e, "zh_aliases"))):
                continue
            pattern = re.compile(r"(?<![a-z0-9_-])" + re.escape(en) + r"(?![a-z0-9_-])", re.I)
            replacement = zh
        else:
            if any(next(_term_positions(k, _surface(answer), _normalize(answer)), None) is not None
                   for k in _entry_forms(e)):
                continue
            pattern = re.compile(r"(?<![一-鿿a-zA-Z0-9])" + re.escape(zh) + r"(?![一-鿿a-zA-Z0-9])")
            replacement = en
        if not (pattern.search(source) if to_zh else zh in source) or len(pattern.findall(answer)) != 1:
            continue
        forms = _lookup(entries).forms.get(_normalize(en if to_zh else zh), ())
        if len({idx for _, idx, _ in forms}) == 1:
            candidates.append(pattern.sub(replacement, answer, count=1))
    return candidates[0] if len(candidates) == 1 else answer


def missing_translation(source, translation, target, entries):
    """Check preferred terms and accepted variants, without rewriting the output."""
    to_zh = target in _CLEAN_ZH_TGT
    surface = _surface(translation)
    output = _fold(surface)
    corrected = corrected_input(source, entries)
    original = _normalize(corrected)
    for e in match_terms_for_text(corrected, entries, target, correct=False):
        src, dst = e["src"], e["dst"]
        names = (src, *_aliases(e, "zh_aliases"))
        if to_zh:
            if any(_normalize(n) in original or _normalize(n) in output for n in names):
                continue
            if src == "高速铁路" and "高铁" in translation:
                continue
            if src == "轨道" and "轨" in translation:
                continue
            return src
        if any(_normalize(n) in original for n in names) and not any(
                next(_term_positions(key, surface, output), None) is not None
                for key in _entry_forms(e)):
            return dst
    return ""


def format_terms_prompt(
    entries: Sequence[dict[str, str]],
    target_lang: str = "英语",
    *,
    max_chars: int | None = None,
) -> str:
    """Format whole hints only. Live requests have a budget, full exports do not."""
    if not entries:
        return ""
    to_zh = (target_lang or "").strip() in _CLEAN_ZH_TGT
    lines: list[str] = []
    header = "参考下面的翻译：\n"
    used = len(header)
    for entry in entries:
        src = entry.get("src", "").strip()
        dst = entry.get("dst", "").strip()
        if not src or not dst:
            continue
        line = (f"{entry.get('matched', dst)} 翻译成 {src}" if to_zh
                else f"{entry.get('matched_zh', src)} 翻译成 {dst}")
        if max_chars is not None and used + len(line) + 1 > max_chars:
            term_diagnostics.note("prompt", "budget", src)
            continue
        term_diagnostics.note("prompt", "prepared", src)
        lines.append(line)
        used += len(line) + 1
    return header + "\n".join(lines) + "\n" if lines else ""


def format_refine_glossary_hint(
    raw_text: str,
    entries: Sequence[dict[str, str]],
    asr_hints: Sequence[str] = (),
    glossary_name: str = "",
    *,
    max_terms: int = 24,
) -> str:
    """为 ASR 文本润色构造紧凑的专业词表提示，辅助纠偏同音错字。"""
    if not entries and not asr_hints:
        return ""
    vocab: list[str] = []
    seen: set[str] = set()

    matched = match_terms_for_text(raw_text, entries, "英语", max_terms=10)
    for item in matched:
        w = item.get("src", "").strip()
        if w and w not in seen:
            seen.add(w)
            vocab.append(w)

    for w in asr_hints:
        clean = str(w or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            vocab.append(clean)
            if len(vocab) >= max_terms:
                break

    if len(vocab) < max_terms:
        for item in entries:
            w = item.get("src", "").strip()
            if w and w not in seen:
                seen.add(w)
                vocab.append(w)
                if len(vocab) >= max_terms:
                    break

    if not vocab:
        return ""
    domain = f"（{glossary_name}）" if glossary_name else ""
    return f"参考专业词汇{domain}：{'、'.join(vocab)}。\n"
