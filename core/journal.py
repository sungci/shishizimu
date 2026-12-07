"""单一动态会议记录账本（防丢、防膨胀、支持完整导出）。

设计原则：
  1. 全程只维护唯一 1 个本地动态文件（default: exports/.live_session.jsonl），绝不生成多份碎片；
  2. 每次识别新句、润色修正或后台补译到位，均按全局会话序号就地更新账本，确保信息零丢失；
  3. 仅在达到极宽裕字节上限（默认 8 MB，可容纳 20+ 小时连续会议）时裁剪最旧前序，避免磁盘无限膨胀；
  4. 点击「清屏」才显式清空账本并从头复用同一文件，点击「导出记录」时返回整场完整记录（含已被前端折叠的较早条目）。
"""
from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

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
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.path.is_file():
            return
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

    def upsert_payload_lines(self, epoch: int, lines: list[dict[str, Any]]) -> None:
        """根据当前快照同步更新本纪元内所有说话段落，仅在内容变化时写入磁盘。"""
        if not lines:
            return
        changed = False
        with self._lock:
            speech_idx = 0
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
                    changed = True
                speech_idx += 1
            if changed:
                self._flush_locked()

    def _flush_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps({"k": k, **v}, ensure_ascii=False) + "\n"
            for k, v in self._records.items()
        ]
        # 若极端超长会议触及字节上限，循环裁剪最老的前 25% 直到严格低于 max_bytes
        encoded = "".join(lines).encode("utf-8")
        while len(encoded) > self.max_bytes and len(self._records) > 4:
            drop_n = max(1, len(self._records) // 4)
            keys_to_drop = list(self._records.keys())[:drop_n]
            for dk in keys_to_drop:
                self._records.pop(dk, None)
            lines = [
                json.dumps({"k": k, **v}, ensure_ascii=False) + "\n"
                for k, v in self._records.items()
            ]
            encoded = "".join(lines).encode("utf-8")
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text("".join(lines), encoding="utf-8")
        tmp.replace(self.path)

    def clear(self) -> None:
        """清空当前动态记录账本并原地重置唯一文件。"""
        with self._lock:
            self._records.clear()
            self._epoch = 0
            try:
                if self.path.exists():
                    self.path.write_text("", encoding="utf-8")
            except OSError:
                pass

    def all_records(self) -> list[dict[str, str]]:
        """返回整场会议的完整有序记录列表。"""
        with self._lock:
            return [dict(v) for v in self._records.values()]

    def resolve_export_records(self, client_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """合并完整账本与前端当前卡片：账本为主，确保被前端滑动清理的早期字幕同样完整导出。"""
        ledger = self.all_records()
        if not ledger:
            return list(client_records)
        if not client_records:
            return ledger
        # 若前端有最新尚未刷盘的尾句或更新译文，优先按 (time, src) 或末尾对齐覆盖/补充
        by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for rec in ledger:
            by_key[(rec.get("time", ""), rec.get("src", ""))] = rec
        for cre in client_records:
            ctime = str(cre.get("time") or "").strip()
            csrc = str(cre.get("src") or "").strip()
            cdst = str(cre.get("dst") or "").strip()
            if not csrc and not cdst:
                continue
            existing = by_key.get((ctime, csrc))
            if existing is not None:
                if cdst and not existing.get("dst"):
                    existing["dst"] = cdst
            elif csrc:
                # 仅在账本尚无该条目时追加（避免前端滑动窗口与账本错位重复）
                if not any(r.get("src") == csrc for r in ledger[-len(client_records):]):
                    ledger.append({
                        "speaker": str(cre.get("speaker") or ""),
                        "time": ctime,
                        "src": csrc,
                        "dst": cdst,
                    })
        return ledger
