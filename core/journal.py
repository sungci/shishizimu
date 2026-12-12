"""单一动态会议记录账本（防丢、防膨胀、支持完整导出）。

设计原则：
  1. 全程只维护唯一 1 个本地动态文件（default: exports/.live_session.jsonl），绝不生成多份碎片；
  2. 按会话和句序追加变更，同一键以最后一条为准，达到上限后合并旧版本；
  3. 仅在达到极宽裕字节上限（默认 8 MB，可容纳 20+ 小时连续会议）时裁剪最旧前序，避免磁盘无限膨胀；
  4. 点击「清屏」才显式清空账本并从头复用同一文件，点击「导出记录」时返回整场完整记录（含已被前端折叠的较早条目）。
"""
from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, BinaryIO

from .exporter import default_export_dir

DEFAULT_JOURNAL_MAX_BYTES = 8 * 1024 * 1024  # 8 MB


def default_journal_path() -> Path:
    """返回唯一的实时动态记录账本路径。"""
    override = (os.environ.get("LIVE_JOURNAL_FILE") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return default_export_dir() / ".live_session.jsonl"


def _format_time_range(line: dict[str, Any]) -> str:
    start = str(line.get("start") or "").strip()
    end = str(line.get("end") or "").strip()
    if start and end:
        return f"{start} – {end}"
    return start or end


class LiveSessionJournal:
    """线程安全的单文件实时字幕账本。"""

    def __init__(self, path: str | Path | None = None, *, max_bytes: int = DEFAULT_JOURNAL_MAX_BYTES) -> None:
        self.path = Path(path).expanduser().resolve() if path else default_journal_path()
        self.max_bytes = max(4096, int(max_bytes))
        self._lock = threading.Lock()
        self._epoch = 0
        self._records: OrderedDict[str, dict[str, str]] = OrderedDict()
        self._dirty = False
        self._writer: BinaryIO | None = None
        self._recordings = 0
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.path.is_file():
            return
        # 首次更新时重写已有记录，合并旧版本并修复意外退出留下的不完整尾行。
        self._dirty = True
        max_epoch = 0
        try:
            with self.path.open("r", encoding="utf-8", errors="replace") as f:
                for idx, raw in enumerate(f):
                    s = raw.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    key = str(obj.get("k") or f"0:{idx}")
                    try:
                        ep = int(key.split(":", 1)[0])
                        if ep > max_epoch:
                            max_epoch = ep
                    except ValueError:
                        pass
                    self._records[key] = {
                        "speaker": str(obj.get("speaker") or ""),
                        "time": str(obj.get("time") or ""),
                        "src": str(obj.get("src") or ""),
                        "dst": str(obj.get("dst") or ""),
                    }
        except OSError:
            return
        self._epoch = max_epoch

    def next_session_epoch(self) -> int:
        """为新开启的采集段分配递增会话纪元，避免重启收音覆盖同一场会议前的记录。"""
        with self._lock:
            self._epoch += 1
            return self._epoch

    def start_recording(self) -> int:
        """Keep the append handle open only while at least one capture is active."""
        with self._lock:
            self._recordings += 1
            self._epoch += 1
            return self._epoch

    def _close_writer_locked(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def end_recording(self) -> None:
        with self._lock:
            self._recordings -= 1
            if not self._recordings:
                self._close_writer_locked()

    def upsert_payload_lines(self, epoch: int, lines: list[dict[str, Any]], *, speech_offset: int = 0) -> None:
        """同步持久化发生变更的句子。偏移只计算语音行，不含静音。"""
        changed = []
        with self._lock:
            speech_idx = speech_offset
            for ln in lines:
                if ln.get("speaker") == -2:
                    continue
                src = str(ln.get("refined_text") or ln.get("text") or "").strip()
                if not src:
                    continue
                dst = "" if ln.get("same_lang") else str(ln.get("translation") or "").strip()
                spk_raw = ln.get("speaker")
                spk = f"发言人 {spk_raw}" if spk_raw not in (None, "") else ""
                rec = {
                    "speaker": spk,
                    "time": _format_time_range(ln),
                    "src": src,
                    "dst": dst,
                }
                key = f"{epoch}:{speech_idx}"
                if self._records.get(key) != rec:
                    self._records[key] = rec
                    changed.append(key)
                speech_idx += 1
            if not changed and not self._dirty:
                return
            compact = self._dirty
            self._dirty = True  # 写盘失败时，下次从内存中的完整记录恢复。
            if not compact:
                data = b"".join(self._encode(k) for k in changed)
                if self._writer is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    self._writer = self.path.open("ab")
                try:
                    compact = self._writer.tell() + len(data) > self.max_bytes
                    if not compact:
                        self._writer.write(data)
                        self._writer.flush()
                finally:
                    if not self._recordings:
                        self._close_writer_locked()
            if compact:
                self._close_writer_locked()
                self._flush_locked()
            self._dirty = False

    def _encode(self, key: str) -> bytes:
        return (json.dumps({"k": key, **self._records[key]}, ensure_ascii=False,
                           separators=(",", ":")) + "\n").encode("utf-8")

    def _flush_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [self._encode(k) for k in self._records]
        size = sum(map(len, lines))
        first = 0
        while size > self.max_bytes and len(lines) - first > 1:
            drop = max(1, (len(lines) - first) // 4)
            size -= sum(map(len, lines[first:first + drop]))
            first += drop
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_bytes(b"".join(lines[first:]))
        tmp.replace(self.path)
        for _ in range(first):
            self._records.popitem(last=False)

    def clear(self) -> None:
        """清空当前动态记录账本并原地重置唯一文件。"""
        with self._lock:
            self._close_writer_locked()
            if self.path.is_file():
                tmp = self.path.with_suffix(self.path.suffix + ".tmp")
                tmp.write_text("", encoding="utf-8")
                tmp.replace(self.path)
            self._records.clear()
            self._dirty = False

    def all_records(self) -> list[dict[str, str]]:
        """返回整场会议的完整有序记录列表。"""
        with self._lock:
            return [dict(v) for v in self._records.values()]

    def resolve_export_records(self, client_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """字幕推送前已记入账本，保留逐句记录及前端折叠的历史字幕。"""
        return self.all_records() or list(client_records)
