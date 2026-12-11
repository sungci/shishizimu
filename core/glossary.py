"""内置术语表加载、按句双向匹配与 ASR/润色上下文提示生成。

仅使用 Python 标准库，供 `03_server.py` 与单元测试共同复用。
"""
from __future__ import annotations

import csv
import io
import os
import re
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


def parse_glossary_text(raw_text: str, default_name: str = "") -> tuple[dict[str, Any], list[dict[str, str]]]:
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

        if "\t" in line:
            cols = [c.strip() for c in line.split("\t")]
        elif "," in line:
            cols = [c.strip() for c in next(csv.reader(io.StringIO(line)))]
        else:
            continue

        if len(cols) < 2:
            continue
        src, dst = cols[0], cols[1]
        note = cols[2] if len(cols) >= 3 else ""
        if not src or not dst:
            continue
        if not entries and src.lower() in _ZH_HEADER_TOKENS and dst.lower() in _EN_HEADER_TOKENS:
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
    meta, entries = parse_glossary_text(raw_text, default_name=p.stem)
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


def _match_en_phrase(phrase: str, text_low: str) -> int:
    """在英文文本中精确边界匹配英文短语，返回命中位置或 -1。"""
    key = phrase.strip().lower()
    if len(key) < 2 or key not in text_low:
        return -1
    if _ASCII_RE.match(key):
        m = re.search(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])", text_low)
        return m.start() if m else -1
    return text_low.find(key)


def match_terms_for_text(
    source_text: str,
    entries: Sequence[dict[str, str]],
    target_lang: str = "英语",
    *,
    max_terms: int = 12,
) -> list[dict[str, str]]:
    """从术语表中筛选与当前句子相关的词条（最长匹配优先，控制上下文长度）。

    - 翻译为中文（`简体中文` / `中文`）时优先按英文 `dst` 匹配；若未命中也回退检查 `src`。
    - 翻译为外语（`英语` 等）时按源词 `src` 匹配，兼容混合中英文原句里的术语。
    """
    text = (source_text or "").strip()
    if not text or not entries or max_terms <= 0:
        return []

    text_low = text.lower()
    to_zh = (target_lang or "").strip() in _CLEAN_ZH_TGT
    candidates: list[tuple[int, int, int, int, dict[str, str]]] = []

    for idx, entry in enumerate(entries):
        src = entry.get("src", "").strip()
        dst = entry.get("dst", "").strip()
        if not src or not dst:
            continue

        best_span_len = 0
        best_pos = 10**9
        matched_side = 0  # 0 = primary direction, 1 = secondary fallback

        if to_zh:
            for variant in _english_variants(dst):
                pos = _match_en_phrase(variant, text_low)
                if pos >= 0 and len(variant) > best_span_len:
                    best_span_len = len(variant)
                    best_pos = pos
            if best_span_len == 0 and len(src) >= 2 and src.lower() in text_low:
                best_span_len = len(src)
                best_pos = text_low.find(src.lower())
                matched_side = 1
        else:
            if src in text:
                best_span_len = len(src)
                best_pos = text.find(src)
            elif _ASCII_RE.match(src):
                pos = _match_en_phrase(src, text_low)
                if pos >= 0:
                    best_span_len = len(src)
                    best_pos = pos
            if best_span_len == 0:
                for variant in _english_variants(dst):
                    if _ASCII_RE.match(variant) and len(variant) >= 3:
                        pos = _match_en_phrase(variant, text_low)
                        if pos >= 0 and len(variant) > best_span_len:
                            best_span_len = len(variant)
                            best_pos = pos
                            matched_side = 1

        if best_span_len > 0:
            candidates.append((matched_side, -best_span_len, best_pos, idx, entry))

    candidates.sort(key=lambda item: item[:4])
    selected: list[dict[str, str]] = []
    covered_spans: list[tuple[int, int]] = []

    for _side, neg_len, pos, _idx, entry in candidates:
        span_len = -neg_len
        span = (pos, pos + span_len)
        # 若该命中完全被已选更长术语覆盖，则跳过，把名额留给其他独立术语
        if any(c_start <= span[0] and span[1] <= c_end and (c_end - c_start) > span_len for c_start, c_end in covered_spans):
            continue
        selected.append(entry)
        covered_spans.append(span)
        if len(selected) >= max_terms:
            break

    return selected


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
            lines.append(f"{dst} 翻译成 {src}")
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
