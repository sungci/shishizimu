"""当前会议按句增量保存。仅在用户确认分场后，归档到同目录下的独立 JSONL 文件。"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, BinaryIO

from .exporter import default_export_dir

_PART_ID = re.compile(r"([0-9]{8}-[0-9]{6}-[0-9]{6})-([1-9][0-9]{0,8})")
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

    def __init__(self, path: str | Path | None = None, *, max_bytes: int | None = None) -> None:
        self.path = Path(path).expanduser().resolve() if path else default_journal_path()
        # Bound duplicate versions, not the meeting. An explicit max_bytes
        # still selects a rolling log for callers that need a hard size limit.
        self.max_bytes = max(4096, int(max_bytes)) if max_bytes is not None else None
        self._compact_after = self.max_bytes or DEFAULT_JOURNAL_MAX_BYTES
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
            # A partial read must never be archived as a complete meeting.
            self._records.clear()
            self._dirty = False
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

    def upsert_payload_lines(
        self, epoch: int, lines: list[dict[str, Any]], *, speech_offset: int = 0,
        previous_count: int = 0,
    ) -> int:
        """Return the next speech index. Only a complete ASR suffix can retract old records."""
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
            if speech_idx < previous_count:
                # A correction can merge or retract sentences. Persist the removal
                # atomically without truncating other sessions or individual patches.
                for i in range(speech_idx, previous_count):
                    self._records.pop(f"{epoch}:{i}", None)
                self._dirty = True
            if not changed and not self._dirty:
                return speech_idx
            compact = self._dirty
            self._dirty = True  # 写盘失败时，下次从内存中的完整记录恢复。
            if not compact:
                data = b"".join(self._encode(k) for k in changed)
                if self._writer is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    self._writer = self.path.open("ab")
                try:
                    compact = self._writer.tell() + len(data) > self._compact_after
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
            return speech_idx

    def _encode(self, key: str) -> bytes:
        return (json.dumps({"k": key, **self._records[key]}, ensure_ascii=False,
                           separators=(",", ":")) + "\n").encode("utf-8")

    def _flush_locked(self, *, trim: bool = True) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [self._encode(k) for k in self._records]
        size = sum(map(len, lines))
        first = 0
        while trim and self.max_bytes is not None and size > self.max_bytes and len(lines) - first > 1:
            drop = max(1, (len(lines) - first) // 4)
            size -= sum(map(len, lines[first:first + drop]))
            first += drop
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_bytes(b"".join(lines[first:]))
        tmp.replace(self.path)
        self._compact_after = self.max_bytes or size + DEFAULT_JOURNAL_MAX_BYTES
        for _ in range(first):
            self._records.popitem(last=False)

    def _parts_dir(self) -> Path:
        directory = self.path.with_name(self.path.name + ".parts")
        if directory.resolve() != directory:
            raise OSError("无效分场目录")
        return directory

    @staticmethod
    def _part_info(part_id: str) -> dict[str, str]:
        match = _PART_ID.fullmatch(part_id)
        if not match:
            raise ValueError("无效场次")
        saved = datetime.strptime(match[1], "%Y%m%d-%H%M%S-%f")
        return {"id": part_id, "label": f"{saved:%Y-%m-%d %H:%M:%S} · {match[2]} 条"}

    def split(self) -> dict[str, str]:
        """同卷改名即为分场提交点，任何保存错误都不清空内存。"""
        with self._lock:
            if self._recordings:
                raise ValueError("仍在收音或处理末句，请停止收音后再分场。")
            if not self._records:
                raise ValueError("当前没有可保存的字幕，未分场。")
            directory = self._parts_dir()
            directory.mkdir(parents=True, exist_ok=True)
            self._close_writer_locked()
            if self._dirty or not self.path.is_file():
                self._flush_locked(trim=False)
            part = self._part_info(f"{datetime.now():%Y%m%d-%H%M%S-%f}-{len(self._records)}")
            destination = directory / (part["id"] + ".jsonl")
            if destination.exists() or destination.is_symlink():
                raise FileExistsError("场次已存在")
            self.path.rename(destination)
            self._reset_records()
            return part

    def list_parts(self) -> list[dict[str, str]]:
        """文件名已包含结束时间与句数，打开导出窗口无需重读历史字幕。"""
        directory = self._parts_dir()
        parts = []
        if directory.is_dir():
            for path in sorted(directory.glob("*.jsonl"), reverse=True):
                if path.is_symlink() or not path.is_file():
                    continue
                try:
                    parts.append(self._part_info(path.stem))
                except ValueError:
                    continue
        return parts

    def part_records(self, part_id: str) -> list[dict[str, str]]:
        self._part_info(part_id)
        path = self._parts_dir() / (part_id + ".jsonl")
        if not path.is_file() or path.resolve() != path:
            raise ValueError("找不到所选场次，请重新打开导出窗口。")
        records = LiveSessionJournal(path).all_records()
        if len(records) != int(part_id.rsplit("-", 1)[1]):
            raise OSError("分场记录读取不完整")
        return records

    def clear(self) -> None:
        """清空当前动态记录账本并原地重置唯一文件。"""
        with self._lock:
            self._close_writer_locked()
            if self.path.is_file():
                tmp = self.path.with_suffix(self.path.suffix + ".tmp")
                tmp.write_text("", encoding="utf-8")
                tmp.replace(self.path)
            self._reset_records()

    def _reset_records(self) -> None:
        self._records.clear()
        self._dirty = False
        self._compact_after = self.max_bytes or DEFAULT_JOURNAL_MAX_BYTES

    def has_records(self) -> bool:
        with self._lock:
            return bool(self._records)

    def all_records(self) -> list[dict[str, str]]:
        """返回整场会议的完整有序记录列表。"""
        with self._lock:
            return [dict(v) for v in self._records.values()]

    def resolve_export_records(self, client_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """字幕推送前已记入账本，保留逐句记录及前端折叠的历史字幕。"""
        return self.all_records() or list(client_records)
