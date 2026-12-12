"""会议记录导出工具（零外部依赖）：支持纯文本 (.txt)、Word 文档 (.docx)、Markdown (.md)。

功能：
  1. 默认文件名按会议「日期 + 小时」生成，例如：会议记录_2026-11-29_20时；
  2. 支持自定义保存目录，并在重名时自动追加序号避免覆盖同小时内既有存档；
  3. 支持跨平台打开保存目录与系统文件夹选择框。
"""
from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence
from xml.sax.saxutils import escape as xml_escape

from . import APP_DISPLAY_NAME
from .paths import APP_DIR, is_macos, is_windows

VALID_FORMATS = ("docx", "txt", "md")
_FORMAT_ALIASES = {
    "txt": "txt",
    "text": "txt",
    "docx": "docx",
    "doc": "docx",
    "word": "docx",
    "md": "md",
    "markdown": "md",
}
_ILLEGAL_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def default_export_dir() -> Path:
    """默认导出目录：尊重 EXPORT_DIR 环境变量，否则使用应用目录下 exports/。"""
    override = (os.environ.get("EXPORT_DIR") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return APP_DIR / "exports"


def default_filename(now: datetime | None = None) -> str:
    """默认文档名：按会议日期 + 小时存档（不含扩展名）。"""
    dt = now or datetime.now()
    return f"会议记录_{dt:%Y-%m-%d_%H}时"


def normalize_format(fmt: str | None) -> str:
    """标准化导出格式为 docx / txt / md。"""
    key = (fmt or "docx").strip().lower().lstrip(".")
    norm = _FORMAT_ALIASES.get(key)
    if not norm:
        raise ValueError(f"不支持的导出格式：{fmt!r}（可选：docx / txt / md）")
    return norm


def sanitize_filename(name: str | None, now: datetime | None = None) -> str:
    """清理文件名中的路径分隔符与 Windows 非法字符，保留纯文件名主干。"""
    raw = (name or "").strip()
    if raw:
        # 只取最后一段文件名，防止路径穿越
        raw = raw.replace("\\", "/").split("/")[-1]
        for ext in (".docx", ".txt", ".md"):
            if raw.lower().endswith(ext):
                raw = raw[: -len(ext)]
                break
        raw = _ILLEGAL_FILENAME_RE.sub("_", raw).strip(" .")
    if not raw or raw in (".", ".."):
        return default_filename(now)
    return raw[:120]


def resolve_export_path(
    directory: str | Path | None,
    filename: str | None,
    fmt: str,
    now: datetime | None = None,
) -> Path:
    """生成合法且不覆盖同小时旧档的保存路径，并确保目录存在。"""
    ext = normalize_format(fmt)
    target_dir = Path(str(directory).strip()).expanduser() if directory and str(directory).strip() else default_export_dir()
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = sanitize_filename(filename, now=now)
    candidate = target_dir / f"{stem}.{ext}"
    if not candidate.exists():
        return candidate
    idx = 2
    while True:
        alt = target_dir / f"{stem}_{idx}.{ext}"
        if not alt.exists():
            return alt
        idx += 1


def _normalize_records(records: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        src = str(item.get("src") or item.get("text") or "").strip()
        if not src:
            continue
        dst = str(item.get("dst") or item.get("translation") or "").strip()
        speaker = str(item.get("speaker") or "发言人 1").strip()
        time_range = str(item.get("time") or "").strip()
        if not time_range and (item.get("start") or item.get("end")):
            time_range = f"{item.get('start', '')} – {item.get('end', '')}".strip(" –")
        out.append({
            "speaker": speaker,
            "time": time_range,
            "src": src,
            "dst": dst,
        })
    return out


def render_txt(
    records: Sequence[dict[str, Any]],
    title: str = "会议记录",
    now: datetime | None = None,
) -> str:
    """生成纯文本会议记录。"""
    items = _normalize_records(records)
    dt = now or datetime.now()
    lines = [
        f"{APP_DISPLAY_NAME} · {title}",
        f"导出时间：{dt:%Y-%m-%d %H:%M:%S}    共 {len(items)} 条发言",
        "=" * 48,
        "",
    ]
    for i, rec in enumerate(items, 1):
        head = f"[{i}] {rec['speaker']}"
        if rec["time"]:
            head += f"  ({rec['time']})"
        lines.append(head)
        lines.append(f"原文：{rec['src']}")
        if rec["dst"]:
            lines.append(f"译文：{rec['dst']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_md(
    records: Sequence[dict[str, Any]],
    title: str = "会议记录",
    now: datetime | None = None,
) -> str:
    """生成 Markdown 会议记录文档。"""
    items = _normalize_records(records)
    dt = now or datetime.now()
    lines = [
        f"# {title}",
        "",
        f"> 导出时间：{dt:%Y-%m-%d %H:%M:%S} · 共 {len(items)} 条发言 · {APP_DISPLAY_NAME}",
        "",
    ]
    for i, rec in enumerate(items, 1):
        meta = f"**{i}. {rec['speaker']}**"
        if rec["time"]:
            meta += f" `{rec['time']}`"
        lines.append(meta)
        lines.append(f"- **原文**：{rec['src']}")
        if rec["dst"]:
            lines.append(f"- **译文**：{rec['dst']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _docx_p(text: str, *, bold: bool = False, size_half_pt: int = 22, color: str = "1E293B",
            space_before: int = 0, space_after: int = 80) -> str:
    rpr_parts = [
        '<w:rFonts w:ascii="Calibri" w:eastAsia="Microsoft YaHei" w:hAnsi="Calibri"/>',
        f'<w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/>',
        f'<w:color w:val="{color}"/>',
    ]
    if bold:
        rpr_parts.append("<w:b/>")
    ppr = f'<w:pPr><w:spacing w:before="{space_before}" w:after="{space_after}"/></w:pPr>'
    return (
        f"<w:p>{ppr}<w:r><w:rPr>{''.join(rpr_parts)}</w:rPr>"
        f'<w:t xml:space="preserve">{xml_escape(text)}</w:t></w:r></w:p>'
    )


def build_docx_bytes(
    records: Sequence[dict[str, Any]],
    title: str = "会议记录",
    now: datetime | None = None,
) -> bytes:
    """纯标准库生成合法的 Word (.docx) 文档字节流。"""
    items = _normalize_records(records)
    dt = now or datetime.now()
    paras = [
        _docx_p(title, bold=True, size_half_pt=32, color="0F172A", space_after=60),
        _docx_p(
            f"导出时间：{dt:%Y-%m-%d %H:%M:%S}    共 {len(items)} 条发言    {APP_DISPLAY_NAME}",
            size_half_pt=19, color="64748B", space_after=200,
        ),
    ]
    for i, rec in enumerate(items, 1):
        head = f"{i}. {rec['speaker']}"
        if rec["time"]:
            head += f"  ({rec['time']})"
        paras.append(_docx_p(head, bold=True, size_half_pt=20, color="2563EB", space_before=120, space_after=40))
        paras.append(_docx_p(f"原文：{rec['src']}", size_half_pt=22, color="334155", space_after=40))
        if rec["dst"]:
            paras.append(_docx_p(f"译文：{rec['dst']}", bold=True, size_half_pt=24, color="0F172A", space_after=120))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(paras)}"
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
        "</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types.encode("utf-8"))
        zf.writestr("_rels/.rels", rels.encode("utf-8"))
        zf.writestr("word/document.xml", document_xml.encode("utf-8"))
    return buf.getvalue()


def export_records(
    records: Sequence[dict[str, Any]],
    *,
    fmt: str = "docx",
    directory: str | Path | None = None,
    filename: str | None = None,
    now: datetime | None = None,
) -> Path:
    """将会议记录导出到指定位置，返回最终保存路径。"""
    norm_items = _normalize_records(records)
    if not norm_items:
        raise ValueError("当前没有可导出的会议字幕内容")

    ext = normalize_format(fmt)
    dt = now or datetime.now()
    out_path = resolve_export_path(directory, filename, ext, now=dt)
    title = out_path.stem

    if ext == "txt":
        out_path.write_text(render_txt(norm_items, title=title, now=dt), encoding="utf-8")
    elif ext == "md":
        out_path.write_text(render_md(norm_items, title=title, now=dt), encoding="utf-8")
    else:
        out_path.write_bytes(build_docx_bytes(norm_items, title=title, now=dt))
    return out_path


def open_directory(directory: str | Path | None = None) -> Path:
    """在系统文件管理器中打开保存目录（不存在时先创建）。"""
    target = (
        Path(str(directory).strip()).expanduser().resolve()
        if directory and str(directory).strip()
        else default_export_dir()
    )
    target.mkdir(parents=True, exist_ok=True)
    if is_windows():
        os.startfile(str(target))  # type: ignore[attr-defined]
    elif is_macos():
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])
    return target


def pick_directory(initial_dir: str | Path | None = None) -> str:
    """弹出系统文件夹选择框，返回所选路径；取消或不支持时返回空串。"""
    start_dir = (
        Path(str(initial_dir).strip()).expanduser().resolve()
        if initial_dir and str(initial_dir).strip()
        else default_export_dir()
    )
    start_dir.mkdir(parents=True, exist_ok=True)
    script = (
        "import sys, tkinter as tk, tkinter.filedialog as fd; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        "d = fd.askdirectory(initialdir=sys.argv[1], title='选择会议记录保存目录'); "
        "r.destroy(); print(d or '')"
    )
    flags = subprocess.CREATE_NO_WINDOW if is_windows() else 0  # type: ignore[attr-defined]
    try:
        out = subprocess.check_output(
            [sys.executable, "-c", script, str(start_dir)],
            text=True, encoding="utf-8", errors="replace",
            timeout=120, creationflags=flags,
        )
        return out.strip()
    except Exception:
        return ""
