"""内置术语表加载、按句双向匹配与 ASR/润色上下文提示生成。

仅使用 Python 标准库，供 `03_server.py` 与单元测试共同复用。
"""
from __future__ import annotations

import csv
import io
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

DEFAULT_GLOSSARY_ID = "交通工程"
NONE_GLOSSARY_ID = "none"
NONE_GLOSSARY_LABEL = "不使用术语表"
SUPPORTED_GLOSSARY_EXTS: tuple[str, ...] = (".txt", ".csv")

_ZH_HEADER_TOKENS = frozenset({"src", "source", "zh", "cn", "原文", "中文", "源词", "术语", "中文术语"})
_EN_HEADER_TOKENS = frozenset({"dst", "target", "en", "译文", "英文", "目标词", "译法", "英文译名"})
_ASCII_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\s\-./+()]*$")
_PAREN_ACRONYM_RE = re.compile(r"\(([A-Z][A-Z0-9\-]{1,10})\)")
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
        entries.append({"src": src, "dst": dst, "note": note})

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
    hints = list(dict.fromkeys(meta.get("asr_hints") or [e["src"] for e in entries[:16]]))
    return {
        "id": p.stem,
        "name": str(meta.get("name") or p.stem),
        "path": str(p),
        "mtime": mtime,
        "asr_hints": hints,
        "entries": entries,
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


def remove_glossary_entry(path: Path | str, src: str) -> int:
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
            if cols[0] == target_src:
                removed += 1
                continue
        elif cols and cols[0] == target_src:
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
    """扫描术语表目录下的 `.txt`/`.csv` 文件；默认将 `交通工程` 排在首位。"""
    gdir = Path(glossaries_dir)
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    if gdir.is_dir():
        candidates = sorted(
            (p for p in gdir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_GLOSSARY_EXTS),
            key=lambda p: (0 if p.stem == DEFAULT_GLOSSARY_ID else 1, p.stem.lower()),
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
                "builtin": info["id"] == DEFAULT_GLOSSARY_ID,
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
    for part in re.split(r"[;/]+", dst):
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
_ACRONYM = re.compile(r"[A-Z][A-Z0-9]{1,9}")
_AT_ELECTRICAL = re.compile(
    r"\s*(?:(?:traction power|power supply|feeder|substation|transformer|autotransformer|neutral section)\b"
    r"|供电|馈线|变电所|变压器|所址|牵引|中性点|自耦)", re.I)
_AT_PREPOSITION = re.compile(r"\b(?:look(?:ed|ing|s)?|meet(?:ing)?|arrive[ds]?|start(?:s|ed)?|aim(?:ed|ing)?) $", re.I)


def _surface(text):
    """Keep case and token boundaries until acronym disambiguation is complete."""
    text = _GAP.sub(" ", text).strip()
    return _SEPARATED.sub(lambda m: re.sub(r"[. ]", "", m[0]), text)


def _normalize(text):
    return _surface(text).lower()


def _term_key(term):
    return term if _ACRONYM.fullmatch(term) else _normalize(term)


@lru_cache(maxsize=2048)
def _forms(src, dst):
    variants = set(_english_variants(dst))
    variants.update(_ALIASES.get((src, dst), ()))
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


def corrected_input(text, entries):
    """Only repair allowlisted ASR variants in the translation copy."""
    if entries and any(key in text for key in _ASR_FORMS):
        enabled = {e["src"] for e in entries}
        for heard, term in _ASR_FORMS.items():
            if term in enabled and heard not in enabled:
                text = text.replace(heard, term)
    return text


def _positions(key, text, *, boundary):
    pos = text.find(key)
    while pos >= 0:
        end = pos + len(key)
        left, right = text[max(0,pos-1):pos], text[end:end+1]
        if not boundary or not any(c.isascii() and c.isalnum() for c in (left, right)):
            if key not in ("turnout", "turnouts") or not text[:pos].endswith(("voter ", "electoral ", "election ")):
                yield pos
        pos = text.find(key, pos + 1)


def _term_positions(key, surface, folded):
    text = surface if key.isupper() else folded
    for pos in _positions(key, text, boundary=True):
        if key == "AT":
            # Even a fully capitalized transcript may contain the preposition.
            if (_AT_PREPOSITION.search(surface[:pos])
                    or not _AT_ELECTRICAL.match(surface, pos + len(key))):
                continue
        yield pos


def match_terms_for_text(source_text, entries, target_lang="英语", *, max_terms=12):
    """Prefer the requested direction, then the longest non-overlapping matches."""
    if not source_text or not entries or max_terms <= 0:
        return []
    surface = _surface(corrected_input(source_text, entries))
    text = surface.lower()
    to_zh = target_lang in _CLEAN_ZH_TGT
    candidates = []
    for i, e in enumerate(entries):
        src, dst = e["src"], e["dst"]
        if not src or not dst:
            continue
        if to_zh and src == "转辙器" and dst == "Railway switch":
            # A switch alone could be an electrical or network device.
            for m in re.finditer(r"\bswitch(?:es)?\b(?=\s*(?:,|and|or)\s*turnouts?\b)", text):
                candidates.append((False, -len(m[0]), m.start(), i, m[0]))
        for key in _forms(src, dst):
            if key and (to_zh or len(key) >= 3) and key in (surface if key.isupper() else text):
                for pos in _term_positions(key, surface, text):
                    candidates.append((not to_zh, -len(key), pos, i, key))
        key = _term_key(src) if src.isascii() else src.lower()
        if key in (surface if key.isupper() else text):
            positions = (_term_positions(key, surface, text) if key.isascii()
                         else _positions(key, text, boundary=False))
            for pos in positions:
                candidates.append((to_zh, -len(key), pos, i, key))
    selected, occupied, seen = [], [], set()
    for secondary, neg_len, pos, idx, key in sorted(candidates):
        end = pos - neg_len
        if any(start < end and pos < stop for start, stop in occupied):
            continue
        occupied.append((pos, end))
        if idx in seen:
            continue
        seen.add(idx)
        entry = entries[idx]
        if to_zh and not secondary and _normalize(entry["dst"]) != key:
            entry = dict(entry, matched=key)
        selected.append(entry)
        if len(selected) >= max_terms:
            break
    return selected


def standalone_term(source, entries):
    """An isolated known railway term can bypass the general acronym filter."""
    surface = _surface(source.strip(" \t\n.。!?！？"))
    key = _term_key(surface)
    if not entries or not key or not key.isascii() or len(key) > 80 or key == "AT":
        return ""
    if key.lower() in ("api", "usb", "cpu", "gpu", "sdk", "it", "ip", "ai"):
        return ""
    # Fold a capitalized common word, but never promote a lowercase abbreviation.
    keys = {key, key.lower()}
    hits = {e["src"] for e in entries if not keys.isdisjoint(_forms(e["src"], e["dst"]))}
    return hits.pop() if len(hits) == 1 else ""


def missing_translation(source, translation, target, entries):
    """Check preferred terms locally without modifying the published translation."""
    to_zh = target in _CLEAN_ZH_TGT
    surface = _surface(translation)
    output = surface.lower()
    for e in match_terms_for_text(source, entries, target):
        src, dst = e["src"], e["dst"]
        if to_zh:
            if src in source or src in translation:
                continue
            if src == "高速铁路" and "高铁" in translation:
                continue
            if src == "轨道" and "轨" in translation:
                continue
            return src
        if src in corrected_input(source, entries) and not any(
                next(_term_positions(key, surface, output), None) is not None
                for key in _forms(src, dst)):
            return dst
    return ""


def format_terms_prompt(
    entries: Sequence[dict[str, str]],
    target_lang: str = "英语",
) -> str:
    """将匹配到的词条格式化为本地 MT 模型前置提示词。"""
    if not entries:
        return ""
    to_zh = (target_lang or "").strip() in _CLEAN_ZH_TGT
    lines: list[str] = []
    for entry in entries:
        src = entry.get("src", "").strip()
        dst = entry.get("dst", "").strip()
        if not src or not dst:
            continue
        if to_zh:
            lines.append(f"{entry.get('matched', dst)} 翻译成 {src}")
        else:
            lines.append(f"{src} 翻译成 {dst}")
    if not lines:
        return ""
    return "参考下面的翻译：\n" + "\n".join(lines) + "\n"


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
