"""X-ASR streaming input, stable-clause translation and incremental caption delivery."""
import time

_BOOT_TIME = time.monotonic_ns()

import asyncio
import hashlib
import inspect
import json
import logging
import math
import os
import re
import secrets
import sys
import threading
import unicodedata
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    import httpx
    import numpy as np
    import uvicorn
except ImportError as _e:
    sys.exit(
        f"[依赖缺失] {_e.name}。请先运行引导：python bootstrap.py "
        f"(Windows 可双击 01_setup.bat；macOS/Linux 用 bash bootstrap.sh)"
    )
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.websockets import WebSocketDisconnect as StarletteWebSocketDisconnect

from core import __version__
from core.asr_post import clean_asr_text
from core import asr_scheduling, latency, xasr, translation_route, term_diagnostics
from core.audio_prep import AudioPreprocessor, prepare_signal
from core.audio_diag import AudioDiagnostics
from core.env import load_env
from core.exporter import (
    VALID_FORMATS, default_export_dir, default_filename,
    export_records, open_directory, pick_directory,
)
from core.journal import LiveSessionJournal
from core.term_context import ClauseContexts, scope
from core.rail_terms import reset_preview
from core.term_senses import conflicts_with_extension
from core.phonetic import protected
from core.glossary import (
    repair_translation,
    DEFAULT_GLOSSARY_ID,
    NONE_GLOSSARY_ID,
    NONE_GLOSSARY_LABEL,
    GlossarySnapshot,
    append_glossary_entry,
    format_refine_glossary_hint,
    corrected_input, corrected_final, missing_translation, standalone_term,
    format_terms_prompt,
    list_glossaries,
    load_glossary_file,
    match_terms_for_text, term_spans,
    normalize_glossary_id,
    remove_glossary_entry,
    resolve_glossary_path,
)
from core.paths import default_glossaries_dir, default_terms_path, prepend_bin_to_path
from core.speaker import SpeakerDiarizer
from core.translation_check import conflicting_day, fact_warning
from core import online_asr
from core.wlk_compat import common_prefix_size
from core.zh_conv import to_simplified


def _startup(stage):
    if __name__ == "__main__":
        ms = (time.monotonic_ns() - _BOOT_TIME) // 1_000_000
        print("[startup] " + json.dumps({"stage": "server_" + stage, "elapsed_ms": ms}), flush=True)


_startup("imports")
load_env()
prepend_bin_to_path()
TranscriptionEngine = online_asr.load
AudioProcessor = online_asr.OnlineProcessor

# ---------------------------------------------------------------------------
# Config (environment overrides)
# ---------------------------------------------------------------------------
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
SOURCE_LANG_FULL = os.getenv("SOURCE_LANG", "中文")
TARGET_LANG_FULL = os.getenv("TARGET_LANG", "简体中文")
ASR_LANG = "auto"
ASR_MODEL = os.getenv("ASR_MODEL", xasr.DEFAULT)
if ASR_MODEL not in xasr.MODELS:
    ASR_MODEL = xasr.DEFAULT
FAST_LIVE = os.getenv("FAST_LIVE", "1") == "1"
AUDIO_DENOISE = os.getenv("AUDIO_DENOISE", "1") not in ("0", "false", "False")
AUDIO_AGC = os.getenv("AUDIO_AGC", "1") not in ("0", "false", "False")
SIMPLIFY_ZH = os.getenv("SIMPLIFY_ZH", "1") not in ("0", "false", "False")
SKIP_SAME_LANG = os.getenv("SKIP_SAME_LANG", "1") not in ("0", "false", "False")
ASR_REFINE = False
REFINE_URL = ""
REFINE_TIER = ""
REFINE_MODEL = os.getenv("REFINE_MODEL", "qwen2.5-1.5b")
REFINE_NGL = int(os.getenv("REFINE_NGL", "-1"))
REFINE_TIMEOUT = float(os.getenv("REFINE_TIMEOUT", "4.0"))
MT_URL = os.getenv("MT_URL", "http://127.0.0.1:8080/v1/chat/completions")
MT_MODEL = os.getenv("MT_MODEL", "hy-mt3")
MT_MAX_TOKENS = int(os.getenv("MT_MAX_TOKENS", "320"))
MT_TIMEOUT = float(os.getenv("MT_TIMEOUT", "15.0"))
MT_RETRIES = int(os.getenv("MT_RETRIES", "1"))
MT_STREAM = True
MT_STREAMREVISE = os.getenv("MT_STREAMREVISE", "0") == "1"
MT_MAX_CONCURRENCY = int(os.getenv("MT_MAX_CONCURRENCY", "2"))
MT_DEBOUNCE = float(os.getenv("MT_DEBOUNCE", "0.18"))
_TAIL_MAX_WAIT = 0.6
_TAIL_SETTLE = 1.8  # A long line should outlast a normal ASR update before a full pass.
CIRCUIT_THRESHOLD = int(os.getenv("CIRCUIT_THRESHOLD", "5"))
CIRCUIT_COOLDOWN = float(os.getenv("CIRCUIT_COOLDOWN", "20"))
ASR_SPLIT_SOFT_CHARS = int(os.getenv("ASR_SPLIT_SOFT_CHARS", "90"))
ASR_SPLIT_HARD_CHARS = int(os.getenv("ASR_SPLIT_HARD_CHARS", "180"))
SPEAKER_DIARIZATION = os.getenv("SPEAKER_DIARIZATION", "1") not in ("0", "false", "False")
ACCESS_TOKEN = os.getenv("ACCESS_TOKEN", "")
LOCAL_SESSION_COOKIE = f"subtitle_session_{PORT}"
_local_session_key = secrets.token_urlsafe(32)
_DEFAULT_TERMS_FILE = default_terms_path()
GLOSSARIES_DIR = os.getenv("GLOSSARIES_DIR", default_glossaries_dir())
TERMS_FILE = os.getenv("TERMS_FILE", _DEFAULT_TERMS_FILE)
ACTIVE_GLOSSARY = normalize_glossary_id(
    os.getenv("GLOSSARY") or (Path(TERMS_FILE).stem if os.getenv("TERMS_FILE") else DEFAULT_GLOSSARY_ID),
    fallback=DEFAULT_GLOSSARY_ID,
)
CACHE_MAX = max(1, int(os.getenv("CACHE_MAX", "300")))
FINALIZED_CACHE_MAX = max(1, int(os.getenv("FINALIZED_CACHE_MAX", "20000")))
GLOSSARY_WATCH_INTERVAL = float(os.getenv("GLOSSARY_WATCH_INTERVAL", "2.0"))
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "2"))
DESKTOP_TIMEOUT = 12.0  # A quiet desktop still sends PCM every 32 ms.
WATCH_SEND_TIMEOUT = 1.0
_diag = AudioDiagnostics("engine")
FRAME_THRESHOLD = int(os.getenv("FRAME_THRESHOLD", "18"))
PAUSE_SEG = float(os.getenv("PAUSE_SEGMENTATION_SECONDS", "1.2"))
BUFFER_TRIMMING_SEC = float(os.getenv("BUFFER_TRIMMING_SEC", "11.0"))
ASR_BEAM_SIZE = int(os.getenv("ASR_BEAM_SIZE", "2" if FAST_LIVE else "4"))
ASR_MIN_CHUNK_SEC = float(os.getenv("ASR_MIN_CHUNK_SEC", "1.0"))
ASR_MERGE_GAP_SEC = float(os.getenv("ASR_MERGE_GAP_SEC", "1.2"))
ASR_MERGE_MAX_CHARS = int(os.getenv("ASR_MERGE_MAX_CHARS", "160"))
VAC_THRESHOLD = float(os.getenv("VAC_THRESHOLD", "0.35"))
VAC_MIN_SILENCE_MS = int(os.getenv("VAC_MIN_SILENCE_MS", "480"))
VAC_SPEECH_PAD_MS = int(os.getenv("VAC_SPEECH_PAD_MS", "250"))
VAC_PREROLL_MS = int(os.getenv("VAC_PREROLL_MS", "320"))

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(message)s")
# 抑制第三方库的 INFO 噪音日志（HTTP 请求刷屏、未认证提示、symlinks 警告等），
# 仅抬高这些 logger 的级别；WARNING/ERROR 与业务 logger「hy-mt3-subtitle」的 INFO
# 均保留，真正的错误不会被屏蔽。
for _noisy_logger in ("httpx", "httpcore", "httpx2", "huggingface_hub", "huggingface_hub.utils._http"):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)
log = logging.getLogger("hy-mt3-subtitle")

_mt_client: httpx.AsyncClient | None = None
engine = None
ASR_AUTO = os.getenv("ASR_AUTO", "0") == "1"
CHANNEL_MODE = os.getenv("CHANNEL_MODE", "auto")
if CHANNEL_MODE not in ("auto", "dual", "mix"):
    CHANNEL_MODE = "auto"
_asr_rtf = 1.0
_early_hits = 0


def _dual_enabled():
    return CHANNEL_MODE == "dual" or (CHANNEL_MODE == "auto" and online_asr.dual_fits(_asr_rtf))


def _load_profile(profile):
    recognizer = TranscriptionEngine(profile)
    return recognizer, online_asr.measure(recognizer, profile)

_engine_lock = asyncio.Lock()
_asr_policy = "streaming"
_asr_backend = "x-asr"
_scheduler = asr_scheduling.Scheduler()
log.info("X-ASR %s · 中英流式 · CPU", ASR_MODEL)


# ---------------------------------------------------------------------------
# Glossary (immutable memory snapshot + background/write-triggered reload)
# ---------------------------------------------------------------------------
_terms_mtime = 0.0
_terms_prompt = ""
_terms_entries: list[dict[str, str]] = []
_terms_asr_hints: list[str] = []
_terms_name = DEFAULT_GLOSSARY_ID
_terms_source_key: tuple[str, bool, str, str] | None = None
_glossary_override = False
_glossary_rev_seq = 0
_terms_lock = threading.RLock()


def _make_empty_snapshot(
    glossary_id: str,
    name: str,
    *,
    path: str = "",
    revision: int = 0,
    cache_version: str | None = None,
) -> GlossarySnapshot:
    ver = cache_version or (NONE_GLOSSARY_ID if glossary_id == NONE_GLOSSARY_ID else f"{glossary_id}:empty")
    return GlossarySnapshot(
        glossary_id=glossary_id,
        name=name,
        path=path,
        mtime=0.0,
        revision=revision,
        cache_version=ver,
        entries=(),
        asr_hints=(),
        full_prompt="",
    )


_glossary_snapshot: GlossarySnapshot = _make_empty_snapshot(DEFAULT_GLOSSARY_ID, DEFAULT_GLOSSARY_ID)
_cached_glossaries_list: list[dict[str, Any]] = []


def _get_glossary_snapshot() -> GlossarySnapshot:
    """字幕回填与调度路径专用的纯内存只读快照入口（零文件/元数据查询）。"""
    return _glossary_snapshot


def _current_glossary_path() -> Path | None:
    if ACTIVE_GLOSSARY == NONE_GLOSSARY_ID:
        return None
    if not _glossary_override and TERMS_FILE != _DEFAULT_TERMS_FILE:
        return Path(TERMS_FILE)
    return resolve_glossary_path(ACTIVE_GLOSSARY, GLOSSARIES_DIR, legacy_file=TERMS_FILE)


def _available_glossaries() -> list[dict[str, Any]]:
    extra = TERMS_FILE if TERMS_FILE != _DEFAULT_TERMS_FILE else None
    return list_glossaries(GLOSSARIES_DIR, include_none=True, extra_file=extra)


def _refresh_glossaries_cache_unlocked() -> list[dict[str, Any]]:
    global _cached_glossaries_list
    _cached_glossaries_list = _available_glossaries()
    return list(_cached_glossaries_list)


def _compute_file_cache_version(gid: str, path: Path, mtime: float) -> str:
    try:
        digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
    except OSError:
        digest = f"{mtime:.6f}"
    prefix = f"custom:{path.name}" if (not _glossary_override and TERMS_FILE != _DEFAULT_TERMS_FILE) else gid
    return f"{prefix}:{digest}"


def _reload_glossary_if_needed(*, force: bool = False) -> GlossarySnapshot:
    """检测激活词表选择或磁盘文件变更并原子替换不可变内存快照。"""
    global _terms_mtime, _terms_prompt, _terms_entries, _terms_asr_hints, _terms_name
    global _terms_source_key, _glossary_snapshot, _glossary_rev_seq

    with _terms_lock:
        src_key = (ACTIVE_GLOSSARY, _glossary_override, TERMS_FILE, GLOSSARIES_DIR)
        if ACTIVE_GLOSSARY == NONE_GLOSSARY_ID:
            if force or _terms_source_key != src_key or _glossary_snapshot.glossary_id != NONE_GLOSSARY_ID:
                _glossary_rev_seq += 1
                _terms_mtime = 0.0
                _terms_prompt = ""
                _terms_entries = []
                _terms_asr_hints = []
                _terms_name = NONE_GLOSSARY_LABEL
                _terms_source_key = src_key
                _glossary_snapshot = _make_empty_snapshot(
                    NONE_GLOSSARY_ID,
                    NONE_GLOSSARY_LABEL,
                    revision=_glossary_rev_seq,
                    cache_version=NONE_GLOSSARY_ID,
                )
                _refresh_glossaries_cache_unlocked()
            return _glossary_snapshot

        path = _current_glossary_path()
        if path is None or not path.is_file():
            if force or _terms_source_key != src_key or _terms_entries or _glossary_snapshot.path:
                _glossary_rev_seq += 1
                _terms_mtime = 0.0
                _terms_prompt = ""
                _terms_entries = []
                _terms_asr_hints = []
                _terms_name = ACTIVE_GLOSSARY
                _terms_source_key = src_key
                _glossary_snapshot = _make_empty_snapshot(
                    ACTIVE_GLOSSARY,
                    ACTIVE_GLOSSARY,
                    path=str(path or ""),
                    revision=_glossary_rev_seq,
                )
                _refresh_glossaries_cache_unlocked()
            return _glossary_snapshot

        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return _glossary_snapshot

        same_file = (_glossary_snapshot.path == str(path))
        if (
            not force
            and _terms_source_key == src_key
            and same_file
            and mtime == _terms_mtime
            and _terms_mtime != 0.0
        ):
            return _glossary_snapshot

        info = load_glossary_file(path)
        entries = info["entries"]
        asr_hints = tuple(str(h) for h in info["asr_hints"])
        name = str(info["name"])
        full_prompt = format_terms_prompt(entries, "英语")
        cache_ver = _compute_file_cache_version(ACTIVE_GLOSSARY, path, mtime)

        _glossary_rev_seq += 1
        _terms_entries = list(entries)
        _terms_asr_hints = list(asr_hints)
        _terms_name = name
        _terms_prompt = full_prompt
        _terms_mtime = mtime
        _terms_source_key = src_key
        _glossary_snapshot = GlossarySnapshot(
            glossary_id=ACTIVE_GLOSSARY,
            name=name,
            path=str(path),
            mtime=mtime,
            revision=_glossary_rev_seq,
            cache_version=cache_ver,
            entries=entries,
            asr_hints=asr_hints,
            full_prompt=full_prompt,
        )
        _refresh_glossaries_cache_unlocked()
        log.info("Glossary reloaded (%s): %d entries", name, len(entries))
        return _glossary_snapshot


def _apply_glossary_switch_sync(req_glossary: str) -> tuple[bool, GlossarySnapshot]:
    with _terms_lock:
        return _switch_table(req_glossary)


def _switch_table(req_glossary: str) -> tuple[bool, GlossarySnapshot]:
    global ACTIVE_GLOSSARY, _glossary_override, _terms_source_key, _terms_mtime
    prev_ver = _get_glossary_snapshot().cache_version
    if req_glossary == ACTIVE_GLOSSARY and (_glossary_override or TERMS_FILE == _DEFAULT_TERMS_FILE):
        snap = _reload_glossary_if_needed()
        return snap.cache_version != prev_ver, snap
    with _terms_lock:
        if req_glossary == NONE_GLOSSARY_ID:
            ACTIVE_GLOSSARY = NONE_GLOSSARY_ID
            _glossary_override = True
            _terms_source_key = None
            _terms_mtime = 0.0
        else:
            extra = TERMS_FILE if TERMS_FILE != _DEFAULT_TERMS_FILE else None
            resolved = resolve_glossary_path(req_glossary, GLOSSARIES_DIR, legacy_file=extra)
            if resolved is None:
                return False, _glossary_snapshot
            ACTIVE_GLOSSARY = resolved.stem
            _glossary_override = True
            _terms_source_key = None
            _terms_mtime = 0.0
    snap = _reload_glossary_if_needed(force=True)
    return snap.cache_version != prev_ver, snap


def _append_term_and_reload_sync(src: str, dst: str, note: str) -> tuple[str, GlossarySnapshot]:
    with _terms_lock:
        target_path = str(_current_glossary_path() or TERMS_FILE)
        append_glossary_entry(target_path, src, dst, note)
        global _terms_mtime, _terms_source_key
        _terms_mtime = 0.0
        _terms_source_key = None
    snap = _reload_glossary_if_needed(force=True)
    return target_path, snap


def _remove_term_and_reload_sync(src: str) -> tuple[int, GlossarySnapshot]:
    with _terms_lock:
        target_path = str(_current_glossary_path() or TERMS_FILE)
        removed = remove_glossary_entry(target_path, src)
        if removed:
            global _terms_mtime, _terms_source_key
            _terms_mtime = 0.0
            _terms_source_key = None
    snap = _reload_glossary_if_needed(force=bool(removed))
    return removed, snap


def _get_terms_snapshot_payload() -> dict[str, Any]:
    snap = _reload_glossary_if_needed()
    target_path = snap.path or str(_current_glossary_path() or TERMS_FILE)
    return {
        "file": target_path,
        "glossary": snap.glossary_id,
        "prompt_prefix": snap.full_prompt,
        "entries": [dict(e) for e in snap.entries],
    }


def _notify_active_sessions() -> None:
    for st in list(_active_sessions.values()):
        st.dirty.set()


async def _glossary_watch_loop(stop_event: asyncio.Event) -> None:
    """后台低频检查外部术语表文件修改，在工作线程解析后原子更新内存快照。"""
    interval = max(0.05, float(GLOSSARY_WATCH_INTERVAL))
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
            return
        except asyncio.TimeoutError:
            pass
        prev_ver = _get_glossary_snapshot().cache_version
        try:
            snap = await asyncio.to_thread(_reload_glossary_if_needed)
        except Exception as exc:
            log.debug("Background glossary check skipped: %s", exc)
            continue
        if snap.cache_version != prev_ver:
            _notify_active_sessions()


def get_terms_prompt(
    source_text: str | None = None,
    target_lang: str | None = None,
    *,
    snapshot: GlossarySnapshot | None = None,
    correct: bool = True,
) -> str:
    """Return full glossary prompt or dynamic per-sentence matched terms prompt."""
    if snapshot is not None:
        snap = snapshot
    elif source_text is None:
        snap = _reload_glossary_if_needed()
    else:
        snap = _get_glossary_snapshot()
    if not snap.entries:
        return ""
    if source_text is None:
        return snap.full_prompt
    tgt = target_lang or TARGET_LANG_FULL
    matched = match_terms_for_text(source_text, snap.entries, tgt, max_terms=12, correct=correct)
    prompt = format_terms_prompt(matched, tgt, max_chars=220)
    if not correct and getattr(snap.entries, "recent", ()) and term_diagnostics.active():
        with term_diagnostics.local_comparison() as compare:
            if compare:
                local = match_terms_for_text(source_text, snap.entries.base, tgt, max_terms=12, correct=False)
                format_terms_prompt(local, tgt, max_chars=220)
    return prompt


_reload_glossary_if_needed(force=True)
_startup("glossary")


# ---------------------------------------------------------------------------
# MT state: circuit breaker + metrics
# ---------------------------------------------------------------------------
@dataclass
class MTState:
    consecutive_failures: int = 0
    degraded_until: float = 0.0
    requests: int = 0
    ok: int = 0
    failed: int = 0
    retries: int = 0
    term_misses: int = 0
    preview_failures: int = 0
    preview_pause_until: float = 0.0
    refine_ok: int = 0
    refine_failed: int = 0
    latencies: deque = field(default_factory=lambda: deque(maxlen=200))

    @property
    def degraded(self) -> bool:
        return time.monotonic() < self.degraded_until

    def pct(self, q: float) -> float:
        if not self.latencies:
            return 0.0
        vals = sorted(self.latencies)
        idx = min(len(vals) - 1, int(len(vals) * q))
        return round(vals[idx] * 1000, 1)

    def is_compute_congested(self, inflight_count: int) -> bool:
        """Detect live GPU/MT backlog without deadlocking idle backfill."""
        if inflight_count <= 0:
            return False
        if inflight_count >= max(2, MT_MAX_CONCURRENCY):
            return True
        if len(self.latencies) >= 2 and self.latencies[-1] > 3.5:
            return True
        return False


mt_state = MTState()
mt_sem = asyncio.Semaphore(MT_MAX_CONCURRENCY)
journal = LiveSessionJournal()
_startup("journal")


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_SIMPLIFIED_ZH_PROMPT = "以下是简体中文与英文会议记录，请使用简体中文和规范标点。"


def _is_zh_target(target_lang: str) -> bool:
    return any(k in target_lang for k in ("中文", "汉语", "简体", "Chinese"))


def resolve_target_lang(source_text: str, configured: str | None = None) -> str:
    """Resolve effective target language; supports '双语互译' and '不翻译'."""
    target = (configured if configured is not None else TARGET_LANG_FULL).strip()
    if target in ("不翻译", "none", "None"):
        return "不翻译"
    if target in ("双语互译", "auto", "互译"):
        cjk = len(_CJK_RE.findall(source_text))
        latin = len(_LATIN_RE.findall(source_text))
        return "英语" if cjk >= max(1, latin // 4) else "简体中文"
    return target


def _already_in_target_language(source_text: str, target_lang: str) -> bool:
    if target_lang in ("不翻译", "none", "None"):
        return True
    if not SKIP_SAME_LANG:
        return False
    cjk = len(_CJK_RE.findall(source_text))
    latin = len(_LATIN_RE.findall(source_text))
    if target_lang in ("英语", "English"):
        return cjk == 0 and latin >= 3
    if _is_zh_target(target_lang):
        # 1 个汉字信息量约相当于 3~4 个英文字母；输入以中文为主时（含英文缩写/专有名词）
        # 不消耗算力翻译，集中给识别与润色
        return cjk >= 2 and cjk * 3 >= latin
    return False


_DAY_PERIOD = re.compile(r"(昨天|今天|明天)(早上|上午|下午|晚上)")
_RELATIVE_DAY = re.compile(r"[昨今明前后]天")


def _day_period_hint(text: str, target: str, terms: str) -> str:
    """Bind the day to its time of day without changing source, result or glossary."""
    if target not in ("英语", "English") or "天" not in text:
        return terms
    match = _DAY_PERIOD.search(text)
    if not match or match[0] in terms or len(_RELATIVE_DAY.findall(text)) != 1:
        return terms
    day = {"昨天": "yesterday", "今天": "this", "明天": "tomorrow"}[match[1]]
    period = {"早上": "morning", "上午": "morning", "下午": "afternoon", "晚上": "evening"}[match[2]]
    return (terms or "参考下面的翻译：\n") + f"{match[0]} 翻译成 {day} {period}\n"


def build_prompt(
    source_text: str,
    target_lang: str | None = None,
    *,
    snapshot: GlossarySnapshot | None = None,
    previous: str | None = None,
    streamrevise: bool = False,
) -> str:
    tgt = target_lang or TARGET_LANG_FULL
    if tgt in ("简体中文", "中文"):
        tgt_desc = "简体中文"
    else:
        tgt_desc = tgt
    try:
        prefix = get_terms_prompt(source_text, tgt, snapshot=snapshot, correct=not streamrevise)
    except TypeError:
        try:
            prefix = get_terms_prompt(source_text, tgt)
        except TypeError:
            prefix = get_terms_prompt()
    prefix = _day_period_hint(source_text, tgt, prefix)
    if streamrevise:
        parts = ["〖背景信息〗\n这是实时语音字幕翻译：结合上下文与上一版译文，尽量沿用仍然正确的前缀；"
                 "进行中可输出半句且不猜后文，本句结束时补全结尾。"]
        if prefix:
            parts.append(prefix.strip())
        if previous:
            parts.append("上一版译文：\n" + previous)
        # None selects an independent final, "" is the first preview of a row.
        status = "本句结束" if previous is None else "进行中"
        language = "中文" if _is_zh_target(tgt) else tgt_desc
        parts.extend((f"状态：{status}",
                      f"请结合背景信息将以下文本翻译为{language}，注意只需要输出翻译后的结果，不要额外解释。",
                      "〖待翻译文本〗\n" + source_text))
        return "\n\n".join(parts)
    return (f"{prefix}"
            f"将以下文本翻译为{tgt_desc}，注意只需要输出翻译后的结果，不要额外解释：\n"
            f"{source_text}")


_REFINE_CACHE_MAX = 200
_refine_cache: OrderedDict[str, str] = OrderedDict()
_HAS_WORD_RE = re.compile(r"[\w\u4e00-\u9fff]")


def should_skip_llm_refine(
    text: str,
    *,
    refine_ngl: int | None = None,
    target_lang: str | None = None,
) -> bool:
    """方案一智能分流：纯拉丁外语或翻译时被迫跑在 CPU(-ngl 0) 的长句跳过前置润色，避免堵死实时翻译。"""
    raw = text.strip()
    if len(raw) <= 3 or not _HAS_WORD_RE.search(raw):
        return True
    cjk = len(_CJK_RE.findall(raw))
    latin = len(_LATIN_RE.findall(raw))
    # 1. 纯外语（无汉字，主要为英文/拉丁字母）：Whisper 准确率已高，跳过润色防专有名词漂移并降延迟
    if cjk == 0 and latin >= 2:
        return True
    # 2. 翻译启用中且润色被降级在纯 CPU(-ngl 0) 运行时：长句跳过以免串行卡死翻译队列
    eff_ngl = REFINE_NGL if refine_ngl is None else refine_ngl
    eff_target = (target_lang if target_lang is not None else TARGET_LANG_FULL).strip()
    if eff_ngl == 0 and eff_target not in ("不翻译", "none", "None") and len(raw) > 25:
        return True
    return False


def _safe_polish(raw: str, revised: str) -> bool:
    """A punctuation pass may correct a few characters, but cannot invent missing clauses."""
    def facts(text):
        text = unicodedata.normalize("NFKC", text)
        return (re.findall(r"\d+(?:[.,:/-]\d+)*|[〇零一二两三四五六七八九十百千万亿]+|星期[日天]|周[日天]", text),
                bool(_PREVIEW_NEGATION.search(text)))

    if facts(raw) != facts(revised):
        return False
    before, after = (re.sub(r"[^\w]", "", s.casefold()) for s in (raw, revised))
    return before == after or (abs(len(before) - len(after)) <= 2
                               and SequenceMatcher(None, before, after, autojunk=False).ratio() >= .86)


async def refine_asr_text(text: str, *, snapshot: GlossarySnapshot | None = None) -> str:
    """Optional built-in LLM sentence refinement before MT when ASR_REFINE=1 and REFINE_URL is set."""
    if not (ASR_REFINE and REFINE_URL and _mt_client is not None):
        return text
    raw = text.strip()
    if should_skip_llm_refine(raw):
        return text
    snap = snapshot or _get_glossary_snapshot()
    cache_key = f"{snap.cache_version}|{raw}"
    cached = _refine_cache.get(cache_key)
    if cached is not None:
        _refine_cache.move_to_end(cache_key)
        return cached
    glossary_hint = ""
    if snap.glossary_id != NONE_GLOSSARY_ID and snap.entries:
        glossary_hint = format_refine_glossary_hint(
            raw, snap.entries, snap.asr_hints, snap.name, max_terms=24
        )
    try:
        payload = {
            "model": REFINE_MODEL,
            "messages": [{
                "role": "user",
                "content": (
                    "你是实时语音识别后处理助手。请在不改变原意、不翻译成其他语言的前提下，"
                    "仅修正下方口语文本中的明显同音错别字、专业术语误识别、粘连与断句标点（中文使用简体中文，英文保留原英文）。\n"
                    f"{glossary_hint}"
                    "只输出修正后的文本本身，不要添加任何解释或引号：\n"
                    f"{raw}"
                ),
            }],
            "temperature": 0.2,
            "max_tokens": MT_MAX_TOKENS,
            "stream": False,
        }
        r = await _mt_client.post(REFINE_URL, json=payload, timeout=min(MT_TIMEOUT, REFINE_TIMEOUT))
        r.raise_for_status()
        refined = r.json()["choices"][0]["message"]["content"].strip()
        if len(refined) >= 2 and ((refined[0] == refined[-1] and refined[0] in ('"', "'", "“", "‘")) or (refined[0] == "“" and refined[-1] == "”")):
            if raw[0] not in ('"', "'", "“", "‘"):
                refined = refined[1:-1].strip()
        if refined and len(refined) <= len(raw) * 2 + 20:
            out = to_simplified(refined) if SIMPLIFY_ZH else refined
            if not _safe_polish(raw, out):
                out = raw
            _refine_cache[cache_key] = out
            if len(_refine_cache) > _REFINE_CACHE_MAX:
                _refine_cache.popitem(last=False)
            mt_state.refine_ok += 1
            return out
    except Exception as exc:
        mt_state.refine_failed += 1
        log.debug("ASR refine skipped: %s", exc)
    return text


async def _mt_completion(payload: dict, on_partial) -> str:
    """Read a complete OpenAI chat reply. Only previews may observe unfinished tokens."""
    if payload["stream"]:
        trace = latency.current()
        requested = time.perf_counter()
        async with _mt_client.stream("POST", MT_URL, json=payload, timeout=MT_TIMEOUT) as response:
            trace.observe("mt_headers", (time.perf_counter() - requested) * 1000)
            if response.status_code not in (400, 415, 422, 501):
                response.raise_for_status()
                if "application/json" in response.headers.get("content-type", ""):
                    await response.aread()
                    return _completed_message(response)
                pieces = []
                ended = False
                last = -math.inf
                first_text = last_text = None
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = line[5:].strip()
                    if event == "[DONE]":
                        ended = True
                        break
                    obj = json.loads(event)
                    if "error" in obj:
                        raise ValueError("translation stream error")
                    if not obj.get("choices"):
                        continue  # usage record
                    choice = obj["choices"][0]
                    reason = choice.get("finish_reason")
                    if reason and reason != "stop":
                        raise ValueError("incomplete translation")
                    fragment = (choice.get("delta") or {}).get("content")
                    if fragment:
                        if trace:
                            arrived = time.perf_counter()
                            if first_text is None:
                                first_text = arrived
                                trace.observe("mt_first_text", (arrived - requested) * 1000)
                            else:
                                trace.observe("mt_fragment_gap", (arrived - last_text) * 1000)
                            last_text = arrived
                        pieces.append(fragment)
                        now = time.monotonic()
                        if on_partial and not reason and MT_STREAM and now - last >= 0.10:
                            partial = "".join(pieces).strip()
                            if len(partial) >= 2:
                                on_partial(partial)
                                last = now
                    if reason == "stop":
                        ended = True
                        break
                if not ended:
                    raise ValueError("translation stream interrupted")
                if first_text is not None:
                    trace.observe("mt_output", (time.perf_counter() - first_text) * 1000)
                return "".join(pieces).strip()
        # A compatible server may only accept the original, non-streaming request.
        payload = {**payload, "stream": False}
    response = await _mt_client.post(MT_URL, json=payload, timeout=MT_TIMEOUT)
    response.raise_for_status()
    return _completed_message(response)


def _completed_message(response) -> str:
    choice = response.json()["choices"][0]
    if choice.get("finish_reason") not in (None, "stop"):
        raise ValueError("incomplete translation")
    return choice["message"]["content"].strip()


async def translate_one(
    text: str,
    target_lang: str | None = None,
    *,
    snapshot: GlossarySnapshot | None = None,
    on_partial=None,
    stream=False,
    previous: str | None = None,
) -> str:
    """Translate a complete input or one stable revision of an unfinished row."""
    global _mt_client
    if not text or not text.strip():
        return ""
    effective_target = resolve_target_lang(text, target_lang)
    if _already_in_target_language(text, effective_target):
        return text.strip()
    if _mt_client is None or mt_state.degraded:
        return ""
    snap = snapshot or _get_glossary_snapshot()
    mt_state.requests += 1
    t0 = time.monotonic()
    correction = ""
    prior_result = ""
    draft = MT_STREAMREVISE and previous is not None
    retries = 0 if draft else MT_RETRIES
    for attempt in range(retries + 1):
        try:
            payload = {
                "model": MT_MODEL,
                "messages": [{"role": "user", "content": correction + build_prompt(
                    text, effective_target, snapshot=snap, previous=previous, streamrevise=MT_STREAMREVISE)}],
                "temperature": 0.7,
                "top_p": 0.6,
                "max_tokens": MT_MAX_TOKENS,
                "stream": MT_STREAM and (stream or on_partial is not None) and not attempt,
            }
            if MT_STREAMREVISE:
                payload.update(temperature=0, top_k=1, top_p=1, repeat_penalty=1.0,
                               seed=42, cache_prompt=True, max_tokens=min(160, MT_MAX_TOKENS))
            trace = latency.current()
            waiting = time.perf_counter()
            async with mt_sem:
                trace.observe("mt_wait", (time.perf_counter() - waiting) * 1000)
                # X-ASR streams both phases. Only a revision includes a previous draft.
                with trace.span("mt_preview" if draft or on_partial is not None else "mt_final"):
                    term_diagnostics.note("translation", "request")
                    result = await _mt_completion(payload, on_partial)
            if not result:
                raise ValueError("empty translation")
            if SIMPLIFY_ZH and _is_zh_target(effective_target):
                result = to_simplified(result)
            conflict = conflicting_day(text, result, effective_target)
            if conflict and attempt < retries and not correction:
                prior_result = result
                correction = f"请保留原文的相对日期，{conflict[0]} 对应 {conflict[1]}。\n"
                mt_state.retries += 1
                continue
            mt_state.latencies.append(time.monotonic() - t0)
            mt_state.ok += 1
            if not draft:
                mt_state.consecutive_failures = 0
            return result
        except Exception as exc:
            if attempt < retries:
                mt_state.retries += 1
                await asyncio.sleep(0.2)
                continue
            log.warning("MT request failed (%s)", type(exc).__name__)
            if prior_result:
                # Keep the first response visibly flagged if retranslation fails.
                return prior_result
    mt_state.failed += 1
    if draft:
        # Preview failures must not trip the circuit breaker for final sentences.
        mt_state.preview_failures += 1
        mt_state.preview_pause_until = time.monotonic() + 2
        return ""
    mt_state.consecutive_failures += 1
    if mt_state.consecutive_failures >= CIRCUIT_THRESHOLD:
        mt_state.degraded_until = time.monotonic() + CIRCUIT_COOLDOWN
        log.error("MT circuit OPEN for %.0fs (%d consecutive failures)",
                  CIRCUIT_COOLDOWN, mt_state.consecutive_failures)
    return ""


# ---------------------------------------------------------------------------
# Per-session state
# ---------------------------------------------------------------------------
_SENTENCE_END_CHARS = ("。", "！", "？", ".", "!", "?", "…")
_recent_context_tail: str = ""


def _parse_ts_seconds(raw: object) -> float | None:
    """将 '0:00:05' / '00:01:02.5' / '12.3' 解析为秒数，无法解析返回 None。"""
    try:
        fields = str(raw).split(":")
        if len(fields) > 3:
            return None
        seconds = float(fields[-1])
        for i, field in enumerate(reversed(fields[:-1]), 1):
            seconds += int(field) * 60 ** i
        return seconds if math.isfinite(seconds) else None
    except (ValueError, OverflowError):
        return None


def _join_fragments(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    if left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
        return f"{left} {right}"
    return f"{left}{right}"


def merge_incomplete_lines(
    lines: list[dict],
    *,
    max_gap_sec: float | None = None,
    max_chars: int | None = None,
) -> list[dict]:
    """合并同一说话人未完句的短间隔碎片，减少半句话被提前切碎翻译。"""
    gap_limit = ASR_MERGE_GAP_SEC if max_gap_sec is None else max_gap_sec
    char_limit = ASR_MERGE_MAX_CHARS if max_chars is None else max_chars
    if not lines or gap_limit <= 0:
        return lines

    merged: list[dict] = []
    for raw_line in lines:
        line = dict(raw_line)
        if not merged or line.get("speaker") == -2:
            merged.append(line)
            continue
        prev = merged[-1]
        if prev.get("speaker") == -2 or prev.get("speaker") != line.get("speaker"):
            merged.append(line)
            continue

        prev_text = (prev.get("text") or "").strip()
        cur_text = (line.get("text") or "").strip()
        if not prev_text or not cur_text or prev_text.endswith(_SENTENCE_END_CHARS):
            merged.append(line)
            continue

        prev_end = _parse_ts_seconds(prev.get("end"))
        cur_start = _parse_ts_seconds(line.get("start"))
        if prev_end is None or cur_start is None:
            merged.append(line)
            continue

        gap = cur_start - prev_end
        combined_len = _weighted_text_len(prev_text) + _weighted_text_len(cur_text)
        if 0.0 <= gap <= gap_limit and combined_len <= char_limit:
            prev["text"] = _join_fragments(prev_text, cur_text)
            if "_raw_end" in line:
                prev["_raw_end"] = line["_raw_end"]
            if line.get("end"):
                prev["end"] = line["end"]
        else:
            merged.append(line)
    return merged


def _format_ts_seconds(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h}:{m:02d}:{s:02d}"


def _weighted_text_len(text: str) -> float:
    """Estimate visual/semantic length (CJK=1.0, Latin/digit=0.5)."""
    cjk = len(_CJK_RE.findall(text))
    other = max(0, len(text) - cjk)
    return cjk + other * 0.5


# Whisper can insert a full stop after only a few words. Let very short
# fragments grow, and prefer a clause boundary to a cut in the middle of a word.
_ZH_SOFT = 16
_ZH_FALLBACK = 38
_ZH_TURN = re.compile(r"然后|接下来|同时|最后|另外|此外|因此|所以|但是|不过|并且|随后|"
                      r"还需要|我们会|请大家|请各位|请把|请将|再请|还要|接着|以便|首先|其次|再次|如果|左边|右边|第[一二三四五六七八九十]天|这次")
_ZH_LITERAL = re.compile(
    r"[A-Za-z]+(?:[-./][A-Za-z0-9]+)*|"
    r"(?:人民币|美元|[¥￥$])?[\d〇零一二两三四五六七八九十百千万亿]+"
    r"(?:[.．,，:：/／年月日号点时分秒－-][\d〇零一二两三四五六七八九十百千万亿]+)*"
    r"(?:(?:平方|立方)?(?:公里|千米|厘米|毫米|米)(?:[/／每](?:秒|分钟?|小时|[hs]))?|"
    r"°[CF]|℃|[年月份日号时分秒点%％元吨]|美元|公斤|千克|[a-zA-Z]+[²³]?)?"
)


def _live_zh_pieces(text: str) -> list[str]:
    """Prefer complete clauses and use a bounded fallback when speech has no punctuation."""
    if (len(text) <= _ZH_FALLBACK and not _ZH_TURN.search(text, _ZH_SOFT)
            and not re.search(r"[，,；;。！？!?….]", text[_ZH_SOFT - 1:-1])):
        return [text]
    protected = set()
    for match in _ZH_LITERAL.finditer(text):
        protected.update(range(match.start() + 1, match.end()))
    for start, end in term_spans(text, _get_glossary_snapshot().entries, chinese_only=True):
        protected.update(range(start + 1, end))

    pieces = []
    start = 0
    # Look to the right only for a new clause. Pick the first safe break in
    # stream order, even when replaying a complete paragraph all at once.
    best = None
    for end in range(1, len(text)):
        size = end - start
        if size < _ZH_SOFT:
            continue
        left, right = text[end - 1], text[end]
        cut = None
        if end not in protected:
            if (left in "，,；;。！？!?…" or (left == "." and not right.isdigit())) and right not in "的了着过吗吧啊呢":
                cut = end
            elif left not in "与和及把将的" and _ZH_TURN.match(text, end):
                cut = end
            elif (size >= 20 and left not in "的把被将与和及在从正已还为对向不没未无非否今明昨如何让给请并"
                  and right not in "的了，,。！？；;、%％元年月日点时分秒" and not left.isdigit()
                  and not right.isdigit() and not right.isspace()):
                # Prefer a complete phrase over a cut through a place, time or unit.
                next_clause = text.startswith(("我们", "大家", "现在", "这个", "需要", "主要", "可以", "希望", "已经"), end)
                rank = 0 if next_clause else 1 if left in "了后时" or left.isspace() else 2
                candidate = (rank, abs(size - 29), end)
                if best is None or candidate < best:
                    best = candidate
        # Allow a nearby connector to close this longer sentence without
        # undoing already visible words just before the end of the window.
        if not cut and size >= _ZH_FALLBACK + 3 and best and right not in "，,；;。！？!?…":
            # Do not accept a later break that would move back to 'best'
            # once we have enough context to recognize the next clause.
            if len(text) - end < 3:
                break
            cut = best[2]
        if cut:
            pieces.append(text[start:cut].strip())
            start = cut
            best = None
    pieces.append(text[start:].strip())
    return pieces


def _long_pieces(text: str, soft: int, hard: int) -> list[str]:
    clause_breaks = _SENTENCE_END_CHARS
    comma_breaks = ("，", "；", ",", ";", "、")
    pieces: list[str] = []
    begin = 0
    w = 0.0
    n = len(text)
    space_limit = max(hard * 1.45, hard + 60)
    for i, ch in enumerate(text):
        w += 1.0 if _CJK_RE.match(ch) else 0.5
        rem = n - i - 1
        if rem <= 4:
            continue
        if w >= soft and ch in clause_breaks:
            # 避免把数字小数点如 3.14 拆开
            if ch == "." and i > 0 and text[i - 1].isdigit() and text[i + 1].isdigit():
                continue
        elif not ((w >= hard and ch in comma_breaks) or (w >= space_limit and ch == " ")):
            continue
        pieces.append(text[begin:i + 1].strip())
        begin = i + 1
        w = 0.0
    if text[begin:].strip():
        pieces.append(text[begin:].strip())
    return pieces


def split_long_lines(
    lines: list[dict],
    *,
    soft_chars: int | None = None,
    hard_chars: int | None = None,
) -> list[dict]:
    """将单人超长连续发言按句末标点与长度自然分段，避免跨分钟巨型卡片和截断。"""
    soft = ASR_SPLIT_SOFT_CHARS if soft_chars is None else max(20, soft_chars)
    hard = ASR_SPLIT_HARD_CHARS if hard_chars is None else max(soft, hard_chars)
    if not lines:
        return lines

    quick = FAST_LIVE and soft_chars is None and hard_chars is None
    out: list[dict] = []

    for line in lines:
        # Native streaming rows already own their sentence boundary.
        if "confirmed" in line or line.get("speaker") == -2:
            out.append(line)
            continue
        text = (line.get("text") or "").strip()
        # Count a bounded leading window so a date/identifier can precede
        # the Chinese speech, and a later English suffix cannot undo the cuts.
        if quick and len(text) > _ZH_SOFT and len(_CJK_RE.findall(text[:_ZH_FALLBACK])) >= 6:
            pieces = _live_zh_pieces(text)
        elif _weighted_text_len(text) > soft:
            pieces = _long_pieces(text, soft, hard)
        else:
            out.append(line)
            continue

        if len(pieces) <= 1:
            out.append(line)
            continue

        t0 = _parse_ts_seconds(line.get("start"))
        t1 = _parse_ts_seconds(line.get("end"))
        span = t1 - t0 if t0 is not None and t1 is not None else -1
        total_chars = max(1, sum(len(p) for p in pieces))
        offset_chars = 0
        for p in pieces:
            part = dict(line)
            part["text"] = p
            if 0 <= span < math.inf:
                p_start = t0 + span * (offset_chars / total_chars)
                offset_chars += len(p)
                p_end = t0 + span * (offset_chars / total_chars)
                part["start"] = _format_ts_seconds(p_start)
                part["end"] = _format_ts_seconds(p_end)
            out.append(part)
    return out


@dataclass(frozen=True)
class TranslationTaskContext:
    """固定单个异步翻译/润色任务全生命周期的词表快照、目标语言与缓存键。"""

    snapshot: GlossarySnapshot
    target_lang: str
    text_key: tuple[str, str, str]
    source: str
    speech_idx: int
    speaker: int | None
    revision: int
    stable_key: tuple[str, str]
    is_committed: bool = False


@dataclass
class PendingTail:
    ctx: TranslationTaskContext
    deadline: float
    settle_at: float
    timer: asyncio.TimerHandle | None = None
    followup_at: float = 0.0


@dataclass(frozen=True)
class TailPreview:
    """One source prefix with its own draft translation, never a journal entry."""
    ctx: TranslationTaskContext
    text: str
    translation: str
    refined: str = ""


@dataclass
class TailWork:
    task: asyncio.Task
    ctx: TranslationTaskContext
    prefix: str = ""  # Empty for a whole-sentence pass.


@dataclass
class RevisionLane:
    """At most one active call, one newer prefix and one visible draft per track."""
    identity: tuple
    current: str = ""
    requested: str = ""
    pending: str = ""
    source: str = ""
    mt_source: str = ""
    translation: str = ""
    worker: asyncio.Task | None = None
    track: str = "system"


@dataclass
class SessionState:
    text_translations: OrderedDict[tuple, tuple[str, str]] = field(default_factory=OrderedDict)
    finalized_results: OrderedDict = field(default_factory=OrderedDict)
    scheduled: set = field(default_factory=set)
    inflight: set = field(default_factory=set)
    early_task: asyncio.Task | None = None
    early_key: tuple | None = None
    early_last: float = 0.
    term_context: ClauseContexts = field(default_factory=ClauseContexts)
    revisions: dict[str, RevisionLane] = field(default_factory=dict)
    revision_tasks: set[asyncio.Task] = field(default_factory=set)
    draft_cache: OrderedDict = field(default_factory=OrderedDict)
    congested: bool = False
    completed: int = 0
    latest_payload: dict = field(default_factory=dict)
    # 合并、切分和静音会使原始行、展示行和语音句序不同。只在安全的分段边界回退。
    fixed_raw: list[dict] = field(default_factory=list)
    fixed_lines: list[dict] = field(default_factory=list)
    fixed_speech: int = 0
    fixed_speaker: int | None = None
    # Raw end, display end, speech count, speaker, and raw extent needed to
    # reproduce this boundary (a merge can depend on the following segment).
    boundaries: list[tuple[int, int, int, int | None, int]] = field(default_factory=list)
    pending_lines: dict[int, int] = field(default_factory=dict)  # 展示行 -> 语音句序
    ready_sources: set[str] = field(default_factory=set)
    journal_count: int = 0
    tail_raw: list[dict] = field(default_factory=list)
    raw_ends: list[int] = field(default_factory=list)
    frame_config: tuple = ()
    last_sent_sig: tuple | None = None
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    dirty: asyncio.Event = field(default_factory=asyncio.Event)
    epoch: int = 0
    desktop_source: str = ""
    last_audio: float = 0.0
    last_signal: float = 0.0
    input_ended: bool = False
    raw_line_count: int = 0
    cleared_line_count: int = 0
    cleared_buffer: str = ""
    pending_tail: PendingTail | None = None
    fast_tail_index: int | None = None
    tail_work: TailWork | None = None
    interim_work: TailWork | None = None
    streams: dict[asyncio.Task, TailPreview] = field(default_factory=dict)
    interim: TailPreview | None = None
    preview: TailPreview | None = None
    preview_base: TailPreview | None = None  # Last complete clause, excluding a tentative ending.
    diarizer: Any = None

    def remember(self, key: tuple[str, str, str], translation: str, refined: str = "") -> None:
        # The empty translation is a completed same-language result. Keeping
        # refinement with its translation makes eviction and invalidation atomic.
        self.text_translations[key] = (translation, refined)
        while len(self.text_translations) > CACHE_MAX:
            self.text_translations.popitem(last=False)
        if self.pending_lines:
            self.ready_sources.add(key[2])

    def remember_clause(self, key, translation, snapshot):
        """Check confirmed translations once, without adding terms to subtitle frames."""
        language, _, source = key[:3]
        target = resolve_target_lang(source, language)
        if _is_zh_target(target):
            source = " ".join(_clause_spans(source, target, snapshot))
        if missing_translation(source, translation, target, snapshot.entries):
            mt_state.term_misses += 1
        self.remember(key, translation)

    def reset_prefix(self) -> None:
        self.term_context = ClauseContexts()
        self.draft_cache.clear()
        self.boundaries.clear()
        self.pending_lines.clear()
        self.ready_sources.clear()
        self.fixed_raw.clear()
        self.fixed_lines.clear()
        self.fixed_speech = 0
        self.fixed_speaker = None
        self.tail_raw = []
        self.raw_ends = []
        self.last_sent_sig = None

    def rewind_prefix(self, unchanged: int) -> None:
        while self.boundaries and self.boundaries[-1][-1] > unchanged:
            self.boundaries.pop()
        if not self.boundaries:
            self.reset_prefix()
            return
        raw_end, line_end, self.fixed_speech, self.fixed_speaker, _ = self.boundaries[-1]
        del self.fixed_raw[raw_end:]
        del self.fixed_lines[line_end:]
        self.pending_lines = {i: idx for i, idx in self.pending_lines.items() if i < line_end}
        self.term_context.pending = {i: profile for i, profile in self.term_context.pending.items()
                                     if i < self.fixed_speech}
        self.last_sent_sig = None

    def active_frame(self) -> dict:
        return {**self.latest_payload, "lines": self.latest_payload.get("lines", [])[len(self.fixed_lines):]}


def _stable_line_id(line: dict, speech_idx: int) -> str:
    start = line.get("start")
    if start not in (None, ""):
        return f"{line['track']}:s:{start}" if line.get("track") else f"s:{start}"
    return f"i:{speech_idx}"


def _text_cache_key(
    src: str,
    *,
    target_lang: str | None = None,
    version: str | None = None,
) -> tuple[str, str, str]:
    tgt = TARGET_LANG_FULL if target_lang is None else target_lang
    ver = _get_glossary_snapshot().cache_version if version is None else version
    return tgt, ver, src


def _build_task_context(
    line: dict,
    speech_idx: int,
    src: str,
    snapshot: GlossarySnapshot,
    target_lang: str,
    *,
    is_committed: bool,
) -> TranslationTaskContext:
    ver = snapshot.cache_version
    return TranslationTaskContext(
        snapshot=snapshot,
        target_lang=target_lang,
        text_key=_topic_key(_text_cache_key(src, target_lang=target_lang, version=ver),
                            getattr(snapshot.entries, "recent", ())),
        source=src,
        speech_idx=speech_idx,
        speaker=line.get("speaker"),
        revision=_journal_revision,
        stable_key=(target_lang, _stable_line_id(line, speech_idx)),
        is_committed=is_committed,
    )


def _lookup_finalized(state: SessionState, stable_key: tuple[str, str], src: str) -> dict[str, Any] | None:
    saved = state.finalized_results.get(stable_key)
    if saved is not None and saved.get("src") == src:
        return saved
    return None


def _store_finalized(
    state: SessionState,
    stable_key: tuple[str, str],
    *,
    src: str,
    translation: str,
    same_lang: bool,
    refined_text: str = "",
) -> None:
    if state.pending_lines:
        state.ready_sources.add(src)
    state.finalized_results[stable_key] = {
        "src": src,
        "translation": translation,
        "same_lang": bool(same_lang),
        "refined_text": refined_text,
    }
    while len(state.finalized_results) > FINALIZED_CACHE_MAX:
        state.finalized_results.popitem(last=False)


def _apply_result_to_line(line: dict, rec: dict[str, Any]) -> None:
    refined = rec.get("refined_text") or ""
    if refined:
        line["refined_text"] = refined
    else:
        line.pop("refined_text", None)
    if rec.get("same_lang"):
        line["translation"] = ""
        line["same_lang"] = True
    else:
        line.pop("same_lang", None)
        line["translation"] = rec.get("translation") or ""


def _payload_signature(payload: dict) -> tuple:
    """生成前端可见内容签名；过滤掉无渲染意义的估算时间戳抖动与重复帧。"""
    items = []
    for ln in payload.get("lines") or []:
        if ln.get("speaker") == -2:
            items.append(None)  # Silence still occupies a position in delta and patch frames.
            continue
        items.append((
            ln.get("speaker"),
            ln.get("text") or "",
            ln.get("refined_text") or "",
            ln.get("translation") or "",
            bool(ln.get("same_lang")),
            bool(ln.get("date_warning")), ln.get("fact_warning"),
            ln.get("confirmed"), str(ln.get("preview") or ""),
        ))
    return (tuple(items), payload.get("buffer_transcription") or "", payload.get("buffer_translation") or "",
            payload.get("buffer_translation_source"), bool(payload.get("buffer_streaming")), payload.get("terms_version"),
            bool(payload.get("mt_degraded")), payload.get("target_lang") or "",
            payload.get("asr_lang") or "")


def postprocess_payload(payload: dict, *, diarizer: Any = None) -> None:
    """Clean ASR output: speaker assignment, fragment merging & natural sentence splitting."""
    global _recent_context_tail
    cleaned_lines = []
    for line in payload.get("lines") or []:
        if line.get("speaker") == -2:
            cleaned_lines.append(line)
            continue
        cleaned = clean_asr_text(line.get("text") or "", simplify_zh=SIMPLIFY_ZH)
        if not cleaned:
            continue
        line["text"] = cleaned
        cleaned_lines.append(line)
    if not any("confirmed" in line for line in cleaned_lines):
        if diarizer is not None:
            with latency.current().span("speaker_assign"):
                diarizer.assign_speakers(cleaned_lines)
        cleaned_lines = merge_incomplete_lines(cleaned_lines)
    cleaned_lines = split_long_lines(cleaned_lines)
    if diarizer is not None and cleaned_lines:
        remote = [line for line in cleaned_lines if line.get("track") != "mic"]
        if remote:
            with latency.current().span("speaker_assign"):
                diarizer.assign_speakers(remote, recheck_splits=True)
    payload["lines"] = cleaned_lines
    for line in reversed(cleaned_lines):
        if line.get("speaker") != -2:
            _recent_context_tail = line["text"].strip()[-25:]
            break
    buf = payload.get("buffer_transcription") or ""
    if buf:
        payload["buffer_transcription"] = clean_asr_text(buf, simplify_zh=SIMPLIFY_ZH)


_PREVIEW_NEGATION = re.compile(
    r"[不没否]|未(?!来)|非(?!常|洲)|撤回|取消|纠正|更正|改为|改成|有误|错了|应为|应该是|而是|实际[上是]|"
    r"\b(?:no|not|never|neither|nor|without|wrong|incorrect|instead|correction|actually|rather than|should be)\b|n['’]t\b", re.I
)
_ZH_NUMBERS = "零〇一二两三四五六七八九十百千万亿"
_NUMBER_EXTENSION = re.compile(
    rf"\s*(?:[\d{_ZH_NUMBERS}%％年月日号点时分秒元块角圆]|[.,:/-]\s*[\d{_ZH_NUMBERS}]"
    r"|(?:hundred|thousand|million|billion|percent)\b)", re.I
)
_PREVIEW_TOKEN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z]+(?:['’-][A-Za-z]+)*|\d+(?:[.,:/-]\d+)*")
_PREVIEW_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_CLAUSE_BREAKS = ("，", ",", "；", ";", "：", ":", *_SENTENCE_END_CHARS)
_CLAUSE_START = re.compile(
    r"然后|接下来|同时|随后|最后|另外|此外|因此|所以|但是|不过|并且|其中|以便|我们|他们|"
    r"(?:and|then|while|before|after|when|because|which|although|however|so|we|they)\b", re.I
)
_UNFINISHED = re.compile(
    r"[的把被将与和及在从正已还为对向不没未无非否]$|"
    r"\b(?:the|a|an|and|or|with|for|of|at|in|to|on|is|are|was|were|will|can|not|no|never|"
    r"before|after|while|then|because|when|which|that|who|if|until|but|although)\b$", re.I
)


def _same_utterance(ctx: TranslationTaskContext, stable_key: tuple[str, str],
                    speech_idx: int, speaker: int | None, version: str) -> bool:
    if (ctx.revision != _journal_revision or ctx.target_lang != stable_key[0]
            or ctx.snapshot.cache_version != version or ctx.speech_idx != speech_idx or ctx.speaker != speaker):
        return False
    if ctx.stable_key == stable_key:
        return True
    # Split timestamps are rounded to seconds and can shift as the span grows.
    old = _parse_ts_seconds(ctx.stable_key[1].removeprefix("s:"))
    new = _parse_ts_seconds(stable_key[1].removeprefix("s:"))
    return old is not None and new is not None and abs(old - new) <= 1


def _matches_tail(old: TranslationTaskContext, new: TranslationTaskContext) -> bool:
    return _same_utterance(old, new.stable_key, new.speech_idx, new.speaker, new.snapshot.cache_version)


def _safe_extension(prefix: str, src: str) -> bool:
    if not prefix or not src.startswith(prefix):
        return False
    suffix = unicodedata.normalize("NFKC", src[len(prefix):])
    if not suffix:
        return True
    if (prefix[-1].isascii() and prefix[-1].isalnum()
            and ((suffix[0].isascii() and suffix[0].isalnum()) or suffix[0] in "'’-")):
        return False
    numeric = prefix[-1].isdigit() or prefix[-1] in _ZH_NUMBERS
    if (numeric or prefix[-1] in "年月日号点时分") and _NUMBER_EXTENSION.match(suffix):
        return False
    if re.search(r"\d[.,:/-]$", unicodedata.normalize("NFKC", prefix[-2:])) and re.match(r"\s*\d", suffix):
        return False
    if prefix[-1] in "今明昨前后" and suffix.startswith("天"):
        return False
    return not _PREVIEW_NEGATION.search(suffix)


def _save_preview(state: SessionState, pair: TailPreview, *, reusable: bool) -> None:
    live = state.pending_tail or state.tail_work
    if live and (not _matches_tail(pair.ctx, live.ctx) or not live.ctx.source.startswith(pair.text)):
        return
    prior = state.preview
    if (prior and _matches_tail(prior.ctx, pair.ctx) and prior.text.startswith(pair.text)
            and len(prior.text) > len(pair.text)):
        # A natural boundary can be just before an already displayed provisional ending.
        if reusable and (not state.preview_base or len(state.preview_base.text) < len(pair.text)):
            state.preview_base = pair
        return
    state.preview = pair
    if reusable:
        state.preview_base = pair


def _mark_conflicts(pair: dict, source: str, target: str) -> None:
    """Display hints belong to this exact pair only, never to translation caches or exports."""
    pair.pop("fact_warning", None)
    pair.pop("date_warning", None)
    translated = pair.get("translation")
    if not translated:
        return
    if conflicting_day(source, translated, target):
        pair["date_warning"] = True
    elif reason := fact_warning(source, translated, target):
        pair["fact_warning"] = reason


def _tail_preview(state: SessionState, line: dict, speech_idx: int,
                  stable_key: tuple[str, str], version: str) -> dict | None:
    """Expose an earlier *pair* only while this same utterance is still growing."""
    if state.input_ended or mt_state.degraded:
        return None
    src = line["text"].strip()
    if src.endswith(_SENTENCE_END_CHARS):
        return None
    draft = next((p for p in (state.preview, state.preview_base) if p
                  and _same_utterance(p.ctx, stable_key, speech_idx, line.get("speaker"), version)
                  and _safe_extension(p.text, src)), None)
    if not draft:
        return None
    effective = draft.refined or draft.text
    target = resolve_target_lang(effective, draft.ctx.target_lang)
    if target != resolve_target_lang(src, draft.ctx.target_lang) or _already_in_target_language(src, target):
        return None
    pair = {"text": draft.text, "translation": draft.translation}
    if draft.refined:
        pair["refined_text"] = draft.refined
    _mark_conflicts(pair, effective, target)
    return pair


def _speech_lines(payload: dict) -> list[dict]:
    return [line for line in payload.get("lines") or []
            if line.get("speaker") != -2 and (line.get("text") or "").strip()]


def _prepare_topics(state, lines, offset, snap, target):
    if MT_STREAMREVISE:
        state.term_context.prepare(lines, offset, (_journal_revision, snap.cache_version, target), snap.entries)


def _with_topics(state, idx, snap):
    recent = state.term_context.lookup(idx)
    if not recent or not getattr(snap.entries, "scene", ""):
        return snap
    return replace(snap, entries=scope(snap.entries, recent=recent))


def _conflicting_extension(snap, target, previous, current):
    return (_is_zh_target(target)
            and ((snap.glossary_id == DEFAULT_GLOSSARY_ID and reset_preview(previous, current))
                 or conflicts_with_extension(snap.glossary_id, previous, current)))


def _mt_input(span, source, snapshot, *, final=False):
    # The language router may have removed a surrounding pair of quotation marks.
    if span != source and protected(source):
        return span
    mt_source = corrected_input(span, snapshot.entries)
    if final and mt_source == span and span.isascii():
        mt_source = corrected_final(span, snapshot.entries)
    if span != mt_source:
        term_diagnostics.note("translation", "changed")
    return mt_source


def _valid_preview(lane, src, state, idx, snap):
    if _conflicting_extension(snap, lane.identity[-1], lane.source, src):
        return False
    if src == lane.source or not lane.mt_source:
        return True
    snapshot = _with_topics(state, idx, snap)
    spans = _clause_spans(src, lane.identity[-1], snapshot)
    return len(spans) == 1 and _safe_extension(lane.mt_source, _mt_input(spans[0], src, snapshot))


def _topic_key(key, recent):
    # Always preserve the target, glossary version and source in the first three slots.
    return key + (recent,) if recent else key


def fill_translations(payload: dict, state: SessionState, *, speech_offset: int = 0,
                      committed_only: bool = False) -> None:
    """Fill translation from memory (finalized history first, then active snapshot cache)."""
    snap = _get_glossary_snapshot()
    tgt = TARGET_LANG_FULL
    ver = snap.cache_version
    speech_lines = _speech_lines(payload)
    last_idx = len(speech_lines) - 1
    if not committed_only and any("confirmed" in line for line in speech_lines):
        _prepare_topics(state, speech_lines, speech_offset, snap, tgt)

    for speech_idx, line in enumerate(speech_lines):
        line.pop("preview", None)
        src = (line.get("text") or "").strip()
        is_committed = committed_only or speech_idx < last_idx
        stable_key = (tgt, _stable_line_id(line, speech_offset + speech_idx))

        if line.get("confirmed") is False:
            # Stop signals can arrive while the decoder queue still holds audio.
            # Only the decoder can seal a clause, even during the final drain.
            line.pop("translation", None)
            line.pop("same_lang", None)
            lane = state.revisions.get(line.get("track", "system"))
            if (lane and MT_STREAMREVISE and not state.input_ended and not mt_state.degraded
                    and lane.identity == _revision_id(line, speech_offset + speech_idx, src, tgt, ver,
                                                    state.term_context.lookup(speech_offset + speech_idx))
                    and _safe_extension(lane.source, src) and lane.translation
                    and _valid_preview(lane, src, state, speech_offset + speech_idx, snap)):
                line["preview"] = {"text": lane.source, "translation": lane.translation}
            continue

        fin = _lookup_finalized(state, stable_key, src)
        if fin is not None:
            _apply_result_to_line(line, fin)
            continue

        if "confirmed" in line and not _clause_spans(src, resolve_target_lang(src, tgt), snap):
            line["same_lang"] = True
            line["translation"] = ""
            continue
        tkey = _text_cache_key(src, target_lang=tgt, version=ver)
        if "confirmed" in line:
            tkey = _topic_key(tkey, state.term_context.lookup(speech_offset + speech_idx))
        if (not MT_STREAMREVISE and line.get("confirmed") and state.early_task and state.early_task.done()
                and state.early_key == _prediction_key(src, tgt, snap)):
            global _early_hits
            answer = state.early_task.result()
            state.early_task = state.early_key = None
            if answer:
                state.remember_clause(tkey, answer, snap)
                _early_hits += 1
        cached, refined = state.text_translations.get(tkey, (None, ""))
        if refined:
            line["refined_text"] = refined
        else:
            line.pop("refined_text", None)
        line.pop("same_lang", None)
        if cached is not None:
            line["translation"] = cached
            if not cached:
                line["same_lang"] = True
            if is_committed:
                _store_finalized(state, stable_key, src=src, translation=cached,
                                 same_lang=not cached, refined_text=refined)
            continue
        # A prefix can change meaning (including polarity) when the speaker
        # finishes the sentence. Only exact source matches are safe to export.
        line.pop("translation", None)
        if not is_committed:
            pair = _tail_preview(state, line, speech_offset + speech_idx, stable_key, ver)
            if pair:
                line["preview"] = pair
    for line in speech_lines:
        if line.get("translation"):
            src = line.get("refined_text") or line["text"]
            target = resolve_target_lang(src, tgt)
            if line.get("confirmed") and _is_zh_target(target):
                src = " ".join(_clause_spans(src, target, snap))
            _mark_conflicts(line, src, target)
        else:
            line.pop("date_warning", None)
            line.pop("fact_warning", None)
    payload["buffer_translation"] = ""
    payload["buffer_translation_source"] = ""
    payload["buffer_streaming"] = False
    payload["terms_version"] = ver
    if (not committed_only and not state.input_ended and not mt_state.degraded
            and not any("confirmed" in ln for ln in speech_lines)):
        idx = speech_offset + last_idx
        current = _interim_context(payload, speech_lines, speech_offset, snap)
        if speech_lines:
            line = speech_lines[-1]
            ctx = _build_task_context(line, idx, line["text"].strip(), snap, tgt, is_committed=False)
            if not line.get("translation") and not line.get("same_lang") and not line.get("preview"):
                for work, chunk in state.streams.items():
                    if (MT_STREAM and not work.cancelling() and _matches_tail(chunk.ctx, ctx)
                            and _safe_extension(chunk.text, ctx.source)):
                        line["preview"] = {"text": chunk.text, "translation": chunk.translation, "streaming": True}
                        break
        if FAST_LIVE:
            pair = state.interim
            work = state.interim_work
            partial = state.streams.get(work.task) if work and MT_STREAM and not work.task.cancelling() else None
            for item in (pair, partial):
                if not item or not current or len(current.source) > 100 or not _interim_matches(item.ctx, current):
                    continue
                if item.ctx.speech_idx > idx or len(item.text) > len(speech_lines[-1]["text"].strip()):
                    payload["buffer_translation"] = item.translation
                    payload["buffer_translation_source"] = item.text
                    payload["buffer_streaming"] = item is partial
                    break
            if speech_lines and pair and pair.ctx.speech_idx == idx:
                if (not line.get("translation") and not line.get("same_lang") and _interim_matches(pair.ctx, ctx)
                        and (not current or current.speech_idx != idx or _interim_matches(pair.ctx, current))
                        and (len(pair.text) > len((line.get("preview") or {}).get("text", ""))
                             or (line.get("preview") or {}).get("streaming"))):
                    line["preview"] = {"text": pair.text, "translation": pair.translation}
    payload["mt_degraded"] = mt_state.degraded
    payload["target_lang"] = tgt
    payload["asr_lang"] = ASR_LANG


def _launch_translation(
    src: str,
    state: SessionState,
    *,
    ctx: TranslationTaskContext,
    allow_refine: bool = True,
) -> asyncio.Task | None:
    if ctx.text_key in state.scheduled or ctx.text_key in state.text_translations:
        return
    # Identical text shares the result across timestamp jitter and repeated rows.
    state.scheduled.add(ctx.text_key)
    task = asyncio.create_task(_translate_task(src, state, ctx=ctx, allow_refine=allow_refine))
    state.inflight.add(task)
    task.add_done_callback(state.inflight.discard)
    # A superseded task may be cancelled before entering its coroutine's finally block.
    task.add_done_callback(lambda done: state.scheduled.discard(ctx.text_key) if done.cancelled() else None)
    return task


def _cancel_debounce(state: SessionState) -> None:
    if state.pending_tail and state.pending_tail.timer:
        state.pending_tail.timer.cancel()
    state.pending_tail = None


def _phrase_limit() -> int:
    return 40 if FAST_LIVE else 32


def _phrase_weight(text: str) -> int:
    # Keep connected clauses in the same request without delaying the first draft.
    weight = 0
    for match in _PREVIEW_TOKEN.finditer(text):
        weight += 1 if _CJK_RE.match(match[0]) else 2
        if weight > _phrase_limit():
            break
    return weight


def _phrase_end(text: str, ctx: TranslationTaskContext, target: str) -> int:
    """Choose a draft boundary only. Never change ASR rows, offsets or export units."""
    tokens = list(_PREVIEW_TOKEN.finditer(text))
    candidates = []
    weight = 0
    for i, token in enumerate(tokens):
        weight += 1 if _CJK_RE.match(token[0]) else 2
        if weight > _phrase_limit():
            break
        if i + 1 == len(tokens):
            # The last, unfinished piece will be replaced on growth, not appended to.
            if any(rank < 2 and _phrase_weight(text[end:]) >= 6 for rank, _, end in candidates):
                break
            return len(text) if weight >= 8 else 0
        if weight < 12:
            continue
        right = text[tokens[i + 1].start():]
        left = text[:tokens[i + 1].start()].rstrip()
        if left.endswith(_CLAUSE_BREAKS) and not (left[-2:-1].isdigit() and right[0].isdigit()):
            rank = 0
        elif (weight < 15 or _UNFINISHED.search(left) or _PREVIEW_NEGATION.match(right)
              or left[-1].isdigit() or right[0].isdigit()
              or left[-1] in "今昨明前后" + _ZH_NUMBERS or right[0] in "年月日号点时分秒"):
            continue
        elif _CLAUSE_START.match(right):
            rank = 1
        elif left.endswith(("了", "后", "时", "中", "上", "下")) or text[len(left):].startswith(" "):
            rank = 2
        else:
            rank = 3
        candidates.append((rank, abs(weight - 26), len(left)))
    if not candidates:
        return 0
    # Keep matched multi-word terms intact in both translation directions.
    spans = tuple(term_spans(text, ctx.snapshot.entries))
    return next((end for _, _, end in sorted(candidates)
                 if not any(start < end < stop for start, stop in spans)), 0)


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY_NAMES = dict(zip("一二三四五六日天", (*_WEEKDAYS, "sunday")))
_ZH_WEEKDAY = re.compile(r"(?:星期|礼拜|周)([一二三四五六日天])")
_EN_WEEKDAY = re.compile(r"\b(?:" + "|".join(_WEEKDAYS) + r")\b", re.I)


# Quantifiers and yes/no questions need not contain a negative word in English.
# Do not exempt lower bounds (不少于), 所有没有…, or a separate negation.
_ZH_NON_NEGATIVE = re.compile(r"不少(?!于|过)(?=[\u4e00-\u9fff])|(?<!所)有没有|是否(?!决)")


def _draft_facts_match(src: str, result: str, target: str) -> bool:
    def numbers(text):
        return _PREVIEW_NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text))

    if conflicting_day(src, result, target) or numbers(src) != numbers(result):
        return False
    if target in ("英语", "English") or _is_zh_target(target):
        chinese, english = (result, src) if _is_zh_target(target) else (src, result)
        days = _ZH_WEEKDAY.findall(chinese)
        if days:
            named = _EN_WEEKDAY.findall(english.lower())
            if len(days) == len(named) == 1 and _WEEKDAY_NAMES[days[0]] != named[0]:
                return False
        polarity = _ZH_NON_NEGATIVE.sub(" ", chinese)
        return bool(_PREVIEW_NEGATION.search(polarity)) == bool(_PREVIEW_NEGATION.search(english))
    return True


async def _translate_phrase(state: SessionState, pending: PendingTail,
                            base: TailPreview | None, prefix: str, target: str) -> None:
    """Accumulate one verified pair without touching either whole-sentence cache."""
    ctx = pending.ctx
    started = time.monotonic()
    start = len(base.text) if base else 0
    piece = prefix[start:].strip()

    def current():
        active = state.pending_tail
        return (active and not state.input_ended and _matches_tail(ctx, active.ctx)
                and state.tail_work and state.tail_work.task is asyncio.current_task()
                and active.ctx.source.startswith(prefix) and TARGET_LANG_FULL == ctx.target_lang
                and _get_glossary_snapshot().cache_version == ctx.snapshot.cache_version
                and resolve_target_lang(active.ctx.source, ctx.target_lang) == target)

    if not current():
        return
    # Fast previews skip polishing. Only settled rows use the normal caches.
    refined = piece if FAST_LIVE else await refine_asr_text(piece, snapshot=ctx.snapshot)
    if not current():
        return
    if not _draft_facts_match(piece, refined, target):
        refined = piece
    if prefix == ctx.source and not base:
        result = await _translate_live(state, ctx, refined, target)
    else:
        result = await translate_one(refined, target, snapshot=ctx.snapshot)
    if not current() or not result or not _draft_facts_match(piece, result, target):
        if mt_state.degraded:
            state.dirty.set()
        return
    if base:
        gap = prefix[start:len(prefix) - len(piece)]
        refined = (base.refined or base.text) + gap + refined
        result = base.translation + ("" if _is_zh_target(target) else " ") + result
    more = len(prefix) < len(ctx.source)
    pair = TailPreview(ctx, prefix, result, refined if refined != prefix else "")
    _save_preview(state, pair, reusable=more or prefix.endswith(_CLAUSE_BREAKS))
    state.dirty.set()
    # Catch up one clause at a time, yielding to finalized rows and later revisions.
    if more and state.pending_tail is pending and pending.timer:
        pending.timer.cancel()
        # Count inference time towards the minimum spacing between preview starts.
        # Slow engines can continue immediately. Fast ones leave room for ASR edits.
        due = min(max(started + MT_DEBOUNCE, pending.followup_at), pending.settle_at)
        delay = max(0, due - time.monotonic())
        pending.timer = asyncio.get_running_loop().call_later(delay, flush_pending_debounce, state)


def _preview_next(state: SessionState, pending: PendingTail, target: str, now: float) -> None:
    ctx = pending.ctx
    # Even if the draft fails or there is no safe boundary, schedule a whole-line pass.
    pending.deadline = pending.settle_at
    pending.timer = asyncio.get_running_loop().call_later(pending.settle_at - now, flush_pending_debounce, state)
    state.pending_tail = pending
    if state.preview and state.preview.text == ctx.source and _matches_tail(state.preview.ctx, ctx):
        return
    # A matching provisional result already covers this prefix. Its whole-row
    # timer above still runs, including when speech stops mid-sentence.
    ahead = state.interim_work
    if ahead and (not ahead.task.done() or state.interim) and ahead.ctx.speech_idx == ctx.speech_idx:
        if (ahead.ctx.source.startswith(ctx.source) and ahead.ctx.text_key[:2] == ctx.text_key[:2]
                and ahead.ctx.revision == ctx.revision and ahead.ctx.speaker in (None, ctx.speaker)):
            return
    base = state.preview_base
    if base and (not _matches_tail(base.ctx, ctx) or not ctx.source.startswith(base.text)
                 or resolve_target_lang(base.text, ctx.target_lang) != target):
        base = None
    if base and not _safe_extension(base.text, ctx.source):
        return
    start = len(base.text) if base else 0
    piece = ctx.source[start:]
    length = len(piece) if FAST_LIVE and _phrase_weight(piece) <= _phrase_limit() else _phrase_end(piece, ctx, target)
    if not length:
        return
    prefix = ctx.source[:start + length]
    if resolve_target_lang(prefix, ctx.target_lang) != target:
        # A mixed-language opening could repeatedly choose the opposite MT direction.
        return
    task = asyncio.create_task(_translate_phrase(state, pending, base, prefix, target))
    state.tail_work = TailWork(task, ctx, prefix)
    state.inflight.add(task)
    task.add_done_callback(state.inflight.discard)


def _sync_tail(state: SessionState, ctx: TranslationTaskContext | None) -> None:
    """Drop revised drafts and retire obsolete inference without cancelling committed work."""
    for attr in ("preview", "preview_base"):
        pair = getattr(state, attr)
        if pair and (not ctx or not _matches_tail(pair.ctx, ctx) or not ctx.source.startswith(pair.text)):
            setattr(state, attr, None)
    work = state.tail_work
    if not work or work.task.done():
        return
    if work.prefix:
        obsolete = (not ctx or state.input_ended or not _matches_tail(work.ctx, ctx)
                    or not ctx.source.startswith(work.prefix) or ctx.source.endswith(_SENTENCE_END_CHARS))
    elif not ctx or work.ctx.speech_idx != ctx.speech_idx:
        # An exact previous tail may have become committed. Leave it in the normal queue.
        state.tail_work = None
        return
    else:
        obsolete = (not _matches_tail(work.ctx, ctx) or (work.ctx.source != ctx.source and
                    (_phrase_weight(work.ctx.source) > _phrase_limit() or not _safe_extension(work.ctx.source, ctx.source))))
    if obsolete:
        work.task.cancel()
        state.tail_work = None


def flush_pending_debounce(state: SessionState) -> None:
    """Run the latest source once there is capacity, or leave it due for the flusher."""
    pending = state.pending_tail
    if not pending:
        return
    _cancel_debounce(state)
    ctx = pending.ctx
    if ctx.revision != _journal_revision:
        return
    snapshot = _get_glossary_snapshot()
    if ctx.target_lang != TARGET_LANG_FULL or ctx.snapshot.cache_version != snapshot.cache_version:
        if not state.input_ended:
            return
        # At stop there may be no further frame to requeue the last utterance.
        # Keep its speaker and position, but translate and cache under the active glossary.
        key = _text_cache_key(ctx.source, target_lang=TARGET_LANG_FULL, version=snapshot.cache_version)
        ctx = pending.ctx = replace(ctx, snapshot=snapshot, target_lang=TARGET_LANG_FULL,
                                    text_key=key, stable_key=(TARGET_LANG_FULL, ctx.stable_key[1]))
    speculative = not state.input_ended and not ctx.source.endswith(_SENTENCE_END_CHARS)
    if (mt_state.degraded or mt_state.is_compute_congested(len(state.inflight))
            or (speculative and state.tail_work and not state.tail_work.task.done())):
        pending.timer = None
        state.pending_tail = pending
        return
    now = time.monotonic()
    if speculative and now < pending.settle_at and (FAST_LIVE or _phrase_weight(ctx.source) > _phrase_limit()):
        target = resolve_target_lang(ctx.source, ctx.target_lang)
        if not _already_in_target_language(ctx.source, target):
            _preview_next(state, pending, target, now)
            return
    task = _launch_translation(ctx.source, state, ctx=ctx)
    if speculative and task:
        state.tail_work = TailWork(task, ctx)


def _schedule_tail(state: SessionState, ctx: TranslationTaskContext) -> None:
    """Debounce short pauses without extending the deadline on every ASR revision."""
    now = time.monotonic()
    pending = state.pending_tail
    deadline = now + max(_TAIL_MAX_WAIT, MT_DEBOUNCE)
    if pending and pending.ctx.speech_idx == ctx.speech_idx:
        # The same speech row may receive adjusted start/end timestamps on every frame.
        if pending.ctx.text_key == ctx.text_key:
            pending.ctx = ctx
            if pending.timer is None or state.input_ended or now >= pending.deadline:
                flush_pending_debounce(state)
            return
        deadline = min(deadline, pending.deadline)
    _cancel_debounce(state)
    state.pending_tail = PendingTail(ctx, deadline, now + _TAIL_SETTLE)
    delay = min(MT_DEBOUNCE, deadline - now)
    prior = state.preview
    # Start one substantial first phrase sooner on an idle engine. Revisions
    # and backlogged sessions still coalesce at the configured interval.
    first_delay = 0.0 if FAST_LIVE else 0.06
    if (delay > first_delay and not pending and not prior and not state.inflight
            and state.fast_tail_index != ctx.speech_idx and _phrase_weight(ctx.source) >= (2 if FAST_LIVE else 12)
            and MT_DEBOUNCE <= 0.18):
        # Keep the second preview on its original schedule. Starting both
        # early can translate a fragment right before the next ASR correction.
        state.pending_tail.followup_at = now + 2 * MT_DEBOUNCE
        delay = first_delay
        state.fast_tail_index = ctx.speech_idx
    if (delay > 0 and prior and not ctx.source.endswith(_CLAUSE_BREAKS)
            and _safe_extension(prior.text, ctx.source)
            and _phrase_weight(ctx.source[len(prior.text):]) < 6):
        # Don't retranslate a growing clause for each new word. Keep the original deadline.
        delay = deadline - now
    if delay <= 0 or state.input_ended or ctx.source.endswith(_SENTENCE_END_CHARS):
        flush_pending_debounce(state)
    else:
        state.pending_tail.timer = asyncio.get_running_loop().call_later(delay, flush_pending_debounce, state)


def _translation_candidates(state: SessionState, lines: list[dict], offset: int, *, include_tail: bool):
    """Yield unresolved history first, then the live suffix, with absolute speech indices."""
    for row, idx in state.pending_lines.items():
        if idx < offset:
            yield idx, state.fixed_lines[row]
    for i in range(len(lines) if include_tail else len(lines) - 1):
        yield offset + i, lines[i]


def _has_unscheduled_work(payload: dict, state: SessionState, *, include_tail: bool, speech_offset: int = 0) -> bool:
    snap = _get_glossary_snapshot()
    tgt = TARGET_LANG_FULL
    ver = snap.cache_version
    speech_lines = _speech_lines(payload)
    last_idx = speech_offset + len(speech_lines) - 1
    for speech_idx, ln in _translation_candidates(state, speech_lines, speech_offset, include_tail=include_tail):
        if ln.get("same_lang") or ln.get("confirmed") is False:
            continue
        src = (ln.get("text") or "").strip()
        if speech_idx < last_idx and _lookup_finalized(state, (tgt, _stable_line_id(ln, speech_idx)), src) is not None:
            continue
        tk = _text_cache_key(src, target_lang=tgt, version=ver)
        if "confirmed" in ln:
            tk = _topic_key(tk, state.term_context.lookup(speech_idx))
        if (
            tk not in state.text_translations
            and tk not in state.scheduled
            and not (state.pending_tail and state.pending_tail.timer and state.pending_tail.ctx.text_key == tk)
        ):
            return True
    return False


def _interim_context(payload, lines, offset, snap):
    """Use the same sentence boundary as the reader. Detached text has no speaker yet."""
    buf = (payload.get("buffer_transcription") or "").strip()
    if not buf:
        return None
    idx = offset + len(lines)
    line = {}
    src = buf
    if lines and payload["lines"][-1].get("speaker") != -2:
        raw = lines[-1]["text"].strip()
        if not raw.endswith(_SENTENCE_END_CHARS):
            idx -= 1
            line = lines[-1]
            gap = " " if raw[-1:].isascii() and raw[-1:].isalnum() and buf[0].isascii() and buf[0].isalnum() else ""
            src = raw + gap + buf
    return _build_task_context(line, idx, src, snap, TARGET_LANG_FULL, is_committed=False)


def _interim_matches(old, current):
    if not current or old.revision != _journal_revision or old.speech_idx != current.speech_idx:
        return False
    if old.target_lang != current.target_lang or old.snapshot.cache_version != current.snapshot.cache_version:
        return False
    if old.speaker is not None and not _matches_tail(old, current):
        return False
    return (_safe_extension(old.source, current.source)
            and resolve_target_lang(old.source, old.target_lang) == resolve_target_lang(current.source, current.target_lang))


def _drop_interim(state):
    work = state.interim_work
    if work and not work.task.done():
        work.task.cancel()
    state.interim_work = state.interim = None


async def _translate_live(state: SessionState, ctx: TranslationTaskContext, source: str,
                          target: str) -> str:
    """Only the active line can stream. Recheck identity when attaching each display frame."""
    task = asyncio.current_task()

    def progress(text):
        if (state.input_ended or task.cancelling() or ctx.revision != _journal_revision
                or TARGET_LANG_FULL != ctx.target_lang or len(text) < 2):
            return
        if SIMPLIFY_ZH and _is_zh_target(target):
            text = to_simplified(text)
        if not _draft_facts_match(source, text, target):
            return
        state.streams[task] = TailPreview(ctx, ctx.source, text)
        state.dirty.set()

    try:
        # History uses the regular completion path. Unfinished tokens are never cache entries.
        return await translate_one(source, target, snapshot=ctx.snapshot, on_partial=progress)
    finally:
        if state.streams.pop(task, None):
            state.dirty.set()


async def _translate_interim(state, ctx, target):
    # This result is display-only. It never populates the exact or finalized caches.
    # Do not let a stalled speculative request occupy an MT slot for
    # the full timeout and retry budget of an exportable sentence.
    deadline = asyncio.get_running_loop().call_later(2.5, asyncio.current_task().cancel)
    try:
        result = await _translate_live(state, ctx, ctx.source, target)
    finally:
        deadline.cancel()
    work = state.interim_work
    if (not work or work.task is not asyncio.current_task() or work.task.cancelling() or state.input_ended
            or ctx.revision != _journal_revision or ctx.target_lang != TARGET_LANG_FULL
            or ctx.snapshot.cache_version != _get_glossary_snapshot().cache_version):
        return
    if result and _draft_facts_match(ctx.source, result, target):
        state.interim = TailPreview(ctx, ctx.source, result)
        state.dirty.set()


def _schedule_interim(state, payload, lines, offset, snap):
    if not FAST_LIVE or state.input_ended or mt_state.degraded:
        _drop_interim(state)
        return
    ctx = _interim_context(payload, lines, offset, snap)
    if not ctx:
        # A partial may just have graduated to the confirmed tail.
        if lines and (state.interim_work or state.interim):
            confirmed = _build_task_context(lines[-1], offset + len(lines) - 1,
                                            lines[-1]["text"].strip(), snap, TARGET_LANG_FULL, is_committed=False)
            if _interim_matches((state.interim_work or state.interim).ctx, confirmed):
                return
        _drop_interim(state)
        return
    if state.interim and not _interim_matches(state.interim.ctx, ctx):
        state.interim = None
    work = state.interim_work
    if work and not _interim_matches(work.ctx, ctx):
        work.task.cancel()
        state.interim_work = work = None
    if (work and not work.task.done()) or len(state.inflight) >= MT_MAX_CONCURRENCY or mt_sem.locked():
        return
    # Do not race to complete an unfinished number or repeat a fragment on each packet.
    src = ctx.source.rstrip("。！？.!?…，,﹐：: ")
    # 星期五 is complete. Trimming 五 would ask the model to invent a weekday.
    if not _ZH_WEEKDAY.search(src[-3:]):
        src = re.sub(rf"[\d{_ZH_NUMBERS}.,:/-]+$", "", src).strip()
    if src.endswith(("星期", "礼拜")):
        return
    if len(src) > 100:
        return
    if _phrase_weight(src) > _phrase_limit():
        # A burst of queued words need not wait for a full sentence to
        # settle. Use the same term-aware boundary as the confirmed tail.
        length = _phrase_end(src, ctx, resolve_target_lang(src, ctx.target_lang))
        src = src[:length].rstrip()
    if (_phrase_weight(src) < 2 or _UNFINISHED.search(src) or not _safe_extension(src, ctx.source)):
        return
    if work and src.startswith(work.ctx.source) and _phrase_weight(src[len(work.ctx.source):]) < 4:
        return
    target = resolve_target_lang(src, ctx.target_lang)
    if target != resolve_target_lang(ctx.source, ctx.target_lang) or _already_in_target_language(src, target):
        return
    if lines and ctx.speech_idx == offset + len(lines) - 1 and lines[-1]["text"].strip().startswith(src):
        return
    ctx = replace(ctx, source=src, text_key=_text_cache_key(src, target_lang=ctx.target_lang, version=snap.cache_version))
    task = asyncio.create_task(_translate_interim(state, ctx, target))
    state.interim_work = TailWork(task, ctx, src)
    state.inflight.add(task)
    task.add_done_callback(state.inflight.discard)


def _schedule_latest(lines: list[dict], state: SessionState, speech_offset: int,
                     snap: GlossarySnapshot, tgt: str) -> bool:
    """Return whether the newest full line already occupies a translation slot."""
    # Always replace stale pending text, even if the GPU is currently busy.
    if not lines:
        _sync_tail(state, None)
        _cancel_debounce(state)
        return False

    last_idx = len(lines) - 1
    tail_line = lines[last_idx]
    tail_src = (tail_line.get("text") or "").strip()
    tail_ctx = _build_task_context(tail_line, speech_offset + last_idx, tail_src, snap, tgt, is_committed=False)
    _sync_tail(state, tail_ctx)
    if tail_ctx.text_key in state.text_translations or tail_ctx.text_key in state.scheduled:
        _cancel_debounce(state)
    else:
        _schedule_tail(state, tail_ctx)
    return tail_ctx.text_key in state.scheduled


def _revision_id(line, idx, src, language, version, recent=None):
    return (_journal_revision, language, version, idx, _stable_line_id(line, idx), recent or (),
            resolve_target_lang(src, language))


def _retire_revision(state, track):
    lane = state.revisions.pop(track)
    if lane.worker and not lane.worker.done():
        lane.worker.cancel()


def _clear_revisions(state):
    for track in list(state.revisions):
        _retire_revision(state, track)


async def _revise_track(state, lane, snapshot):
    # Previews never enter text_translations, finalized_results or the journal.
    target = lane.identity[-1]
    while lane.pending and not state.input_ended:
        src, lane.pending = lane.pending, ""
        if state.congested or mt_state.degraded or state.pending_lines:
            lane.requested = lane.source
            return
        if not _safe_extension(src, lane.current):
            continue
        spans = _clause_spans(src, target, snapshot)
        if len(spans) != 1:
            continue
        with term_diagnostics.decision(latency.current().terms, "preview", lane.identity[3],
                                       lane.track, snapshot, lane.identity[0]):
            mt_source = _mt_input(spans[0], src, snapshot)
            prior = lane.translation if (_safe_extension(lane.source, src)
                                         and _safe_extension(lane.mt_source, mt_source)) else ""
            if prior and _conflicting_extension(snapshot, target, lane.source, src):
                prior = ""
            # Never share a partial response, or a revision from a different
            # track, glossary, source, prior translation or recent meaning.
            cache = state.draft_cache
            key = (state.epoch, lane.identity[:3], lane.track, snapshot.glossary_id,
                   snapshot.cache_version, getattr(snapshot.entries, "recent", ()),
                   target, src, mt_source, prior)
            answer = cache.get(key)
            if not answer:
                answer = await translate_one(mt_source, target,
                                             snapshot=snapshot, stream=True, previous=prior)
            else:
                term_diagnostics.note("translation", "cached")
        if (answer and not state.input_ended and _safe_extension(src, lane.current)
                and not _conflicting_extension(snapshot, target, src, lane.current)):
            if max(map(len, (src, mt_source, prior, answer))) <= 384:
                cache[key] = answer
                cache.move_to_end(key)
                while len(cache) > 512:
                    cache.popitem(last=False)
            lane.source, lane.mt_source, lane.translation = src, mt_source, answer
            state.dirty.set()


def _revision_done(state, task):
    state.revision_tasks.discard(task)
    if not task.cancelled() and task.exception():
        log.warning("译文预览失败，句末将独立翻译", exc_info=task.exception())


def _schedule_revisions(state, lines, offset, snapshot, target):
    if state.input_ended or mt_state.degraded or not FAST_LIVE:
        _clear_revisions(state)
        return
    # A long opposite-track utterance can keep multiple sealed rows in this suffix.
    live = {line.get("track", "system"): (idx, line)
            for idx, line in enumerate(lines, offset) if line.get("confirmed") is False}
    for track in state.revisions.keys() - live.keys():
        _retire_revision(state, track)
    for track, (idx, line) in live.items():
        src = line["text"].strip()
        identity = _revision_id(line, idx, src, target, snapshot.cache_version, state.term_context.lookup(idx))
        lane = state.revisions.get(track)
        if lane and (lane.identity != identity or not _safe_extension(lane.requested, src)):
            _retire_revision(state, track)
            lane = None
        if lane:
            lane.current = src
        if (not line.get("stable") or state.congested or state.pending_lines
                or time.monotonic() < mt_state.preview_pause_until
                or len(state.inflight) >= MT_MAX_CONCURRENCY
                or (mt_state.latencies and mt_state.latencies[-1] > 3.5)
                or (lane and lane.requested == src)
                or _already_in_target_language(src, identity[-1])):
            continue
        if len(re.findall(r"[A-Za-z]+", src)) < 3 and len(re.findall(r"[一-鿿]", src)) < 6:
            continue
        if not lane:
            lane = state.revisions[track] = RevisionLane(identity, current=src, track=track)
        lane.requested = lane.pending = src
        if not lane.worker or lane.worker.done():
            lane.worker = asyncio.create_task(_revise_track(state, lane, _with_topics(state, idx, snapshot)))
            state.revision_tasks.add(lane.worker)
            lane.worker.add_done_callback(lambda task: _revision_done(state, task))


def _prediction_key(src, target, snapshot):
    # Only a final declarative stop may differ. Keep decimals, case and questions.
    return (_journal_revision, target, snapshot.cache_version, re.sub(r"(?<![.。])[.。]$", "", src))


def _clause_spans(source, target, snapshot):
    if _is_zh_target(target) and standalone_term(source, snapshot.entries):
        return (source,)
    return translation_route.plan(source, target)


async def _render_clause(source, language, snapshot):
    target = resolve_target_lang(source, language)
    parts = []
    if _is_zh_target(target):
        term = standalone_term(source, snapshot.entries)
        if term:
            term_diagnostics.note("translation", "direct", term)
            return term
    for span in translation_route.plan(source, target):
        span = _mt_input(span, source, snapshot, final=True)
        answer = await translate_one(span, target, snapshot=snapshot, stream=True)
        if not answer:
            return ""
        parts.append(repair_translation(span, answer.strip(), target, snapshot.entries))
    return " ".join(parts)


async def _predict(source, target, snapshot):
    try:
        return await _render_clause(source, target, snapshot)
    except Exception:
        log.warning("提前翻译失败，等断句后重试", exc_info=True)
        return ""


def _prefetch(state, lines, snapshot, language):
    task = state.early_task
    if task:
        if any(_prediction_key(line["text"].strip(), language, snapshot) == state.early_key
               for line in lines):
            return
        task.cancel()
        state.early_task = state.early_key = None
    if (state.input_ended or state.congested or state.inflight or state.pending_lines
            or mt_sem.locked() or (mt_state.latencies and mt_state.latencies[-1] > 3.5)
            or time.monotonic() - state.early_last < .6):
        return
    for line in reversed(lines):
        if not line.get("stable") or line.get("confirmed"):
            continue
        src = line["text"].strip()
        if len(re.findall(r"[A-Za-z]+", src)) < 3 and len(re.findall(r"[一-鿿]", src)) < 6:
            continue
        if not _clause_spans(src, resolve_target_lang(src, language), snapshot):
            continue
        state.early_last = time.monotonic()
        state.early_key = _prediction_key(src, language, snapshot)
        state.early_task = asyncio.create_task(_predict(src, language, snapshot))
        break


async def _translate_clause(state, ctx, prediction=None):
    """Keep unfinished tokens local to this task. Publish a single exact result."""
    key = ctx.text_key
    try:
        result = await prediction if prediction is not None else ""
        if result:
            global _early_hits
            _early_hits += 1
        else:
            track = ctx.stable_key[1].partition(":")[0]
            with term_diagnostics.decision(latency.current().terms, "final", ctx.speech_idx,
                                           track, ctx.snapshot, ctx.revision):
                result = await _render_clause(ctx.source, ctx.target_lang, ctx.snapshot)
        if (not result or ctx.revision != _journal_revision or ctx.target_lang != TARGET_LANG_FULL
                or ctx.snapshot.cache_version != _get_glossary_snapshot().cache_version):
            return
        state.remember_clause(key, result, ctx.snapshot)
        state.completed += 1
        state.dirty.set()
    finally:
        state.scheduled.discard(key)
        if mt_state.degraded:
            state.dirty.set()


def _schedule_clauses(state, lines, offset, snap, target):
    """Give the latest sealed clause and oldest gap fair access to the model."""
    def queue(idx, line):
        if line.get("same_lang") or line.get("translation") or not line.get("confirmed"):
            return
        ctx = _build_task_context(line, idx, line["text"].strip(), _with_topics(state, idx, snap),
                                  target, is_committed=True)
        if ctx.text_key in state.scheduled or ctx.text_key in state.text_translations:
            return
        state.scheduled.add(ctx.text_key)
        prediction = None
        if not MT_STREAMREVISE and state.early_task and state.early_key == _prediction_key(ctx.source, target, snap):
            prediction = state.early_task
            state.early_task = state.early_key = None
        task = asyncio.create_task(_translate_clause(state, ctx, prediction))
        state.inflight.add(task)
        task.add_done_callback(state.inflight.discard)

    if mt_state.degraded:
        return
    capacity = max(2, MT_MAX_CONCURRENCY)
    if lines and len(state.inflight) < capacity:
        queue(offset + len(lines) - 1, lines[-1])
    for i, line in _translation_candidates(state, lines, offset, include_tail=False):
        if len(state.inflight) >= capacity:
            break
        queue(i, line)
    if not MT_STREAMREVISE:
        _prefetch(state, lines, snap, target)


def schedule_translations(payload: dict, state: SessionState, *, speech_offset: int = 0) -> None:
    """Share a busy engine between the newest speech and the oldest missing translation."""
    snap = _get_glossary_snapshot()
    tgt = TARGET_LANG_FULL
    lines = _speech_lines(payload)
    if any("confirmed" in line for line in lines):
        _prepare_topics(state, lines, speech_offset, snap, tgt)
        _schedule_clauses(state, lines, speech_offset, snap, tgt)
        if MT_STREAMREVISE:
            _schedule_revisions(state, lines, speech_offset, snap, tgt)
        return
    _schedule_interim(state, payload, lines, speech_offset, snap)
    live = FAST_LIVE and not state.input_ended and len(state.pending_lines) + len(lines) > 2
    if live:
        scheduled_latest = _schedule_latest(lines, state, speech_offset, snap, tgt)
        # Leave room for the debounce timer. The inference semaphore still
        # enforces the actual hardware limit, including a single worker.
        capacity = max(2, MT_MAX_CONCURRENCY)
        # A slow history pass must never take both slots before new audio arrives.
        active_live = any(w and not w.task.done() for w in (state.tail_work, state.interim_work))
        # A punctuated tail goes straight to scheduled, bypassing tail_work.
        if not (scheduled_latest or active_live):
            capacity -= 1
    else:
        capacity = max(MT_MAX_CONCURRENCY * 2, 4)

    for idx, line in _translation_candidates(state, lines, speech_offset, include_tail=False):
        if mt_state.degraded or len(state.inflight) >= capacity:
            break
        src = line["text"].strip()
        if _lookup_finalized(state, (tgt, _stable_line_id(line, idx)), src) is None:
            ctx = _build_task_context(line, idx, src, snap, tgt, is_committed=True)
            _launch_translation(src, state, ctx=ctx)
    if not live:
        _schedule_latest(lines, state, speech_offset, snap, tgt)


async def _translate_task(
    src: str,
    state: SessionState,
    *,
    ctx: TranslationTaskContext,
    allow_refine: bool = True,
) -> None:
    tkey = ctx.text_key
    snap = ctx.snapshot
    tgt = ctx.target_lang
    try:
        if not allow_refine:
            effective_src = src
        else:
            try:
                effective_src = await refine_asr_text(src, snapshot=snap)
            except TypeError:
                effective_src = await refine_asr_text(src)
        refined_val = effective_src if (effective_src and effective_src != src) else ""
        if ctx.revision != _journal_revision or asyncio.current_task().cancelling():
            return
        effective_target = resolve_target_lang(effective_src, tgt)
        same = _already_in_target_language(effective_src, effective_target)
        if same:
            result = ""
        elif not ctx.is_committed and not state.input_ended:
            result = await _translate_live(state, ctx, effective_src, effective_target)
        else:
            result = await translate_one(effective_src, tgt, snapshot=snap)
        if ctx.revision != _journal_revision or asyncio.current_task().cancelling():
            return
        if not same and not result:
            if mt_state.degraded:
                state.dirty.set()
            return

        state.completed += 1
        state.remember(tkey, result, refined_val)
        if ctx.is_committed:
            if _get_glossary_snapshot().cache_version == snap.cache_version and TARGET_LANG_FULL == tgt:
                _store_finalized(state, ctx.stable_key, src=src, translation=result,
                                 same_lang=same, refined_text=refined_val)
        elif result and not state.input_ended and not src.endswith(_SENTENCE_END_CHARS):
            _save_preview(state, TailPreview(ctx, src, result, refined_val),
                          reusable=src.endswith(_CLAUSE_BREAKS) and _draft_facts_match(src, result, effective_target))
        state.dirty.set()
    finally:
        state.scheduled.discard(tkey)


def _build_dynamic_initial_prompt(lang: str | None) -> str:
    """构造动态上下文提示词：保留简化字规范 + 术语表高频词 + 上一句末尾语境（纯内存读取）。"""
    parts: list[str] = []
    if lang in (None, "zh"):
        parts.append(_SIMPLIFIED_ZH_PROMPT)
    snap = _get_glossary_snapshot()
    if snap.glossary_id != NONE_GLOSSARY_ID and snap.entries:
        if lang == "en":
            en_words = [item["dst"].split(";")[0].strip() for item in snap.entries[:10] if item.get("dst")]
            if en_words:
                parts.append("Key terms: " + ", ".join(en_words) + ".")
        else:
            term_words = list(snap.asr_hints or [item["src"] for item in snap.entries])[:16]
            if term_words:
                parts.append("常用专业词汇：" + "、".join(term_words) + "。")
    if _recent_context_tail and sessions <= 1:
        parts.append(_recent_context_tail)
    return " ".join(parts).strip()


def _tune_asr_engine(eng) -> None:
    """Apply onset-safe VAD coordination, anti-hallucination params, and dynamic context prompt."""
    asr = getattr(eng, "asr", None)
    if asr is None:
        return
    use_outer_vac = True
    if hasattr(asr, "transcribe_kargs") and isinstance(asr.transcribe_kargs, dict):
        # WLK 外层 vac=True 时已做前置静音切割；内部再开 vad_filter=True 与
        # hallucination_silence_threshold 会双重削切句子开头，故外层开启时关闭内层 VAD。
        asr.transcribe_kargs["vad_filter"] = not use_outer_vac
        asr.transcribe_kargs.setdefault(
            "vad_parameters", {"min_silence_duration_ms": 600, "speech_pad_ms": 380}
        )
        asr.transcribe_kargs.pop("hallucination_silence_threshold", None)
        asr.transcribe_kargs.setdefault("no_speech_threshold", 0.85)
        asr.transcribe_kargs.setdefault("log_prob_threshold", -1.0)
        asr.transcribe_kargs.setdefault("compression_ratio_threshold", 2.2)
        asr.transcribe_kargs.setdefault("repetition_penalty", 1.08)

    model = getattr(asr, "model", None)
    if model is not None and hasattr(model, "transcribe") and not getattr(model, "_hy_tuned", False):
        orig_model_transcribe = model.transcribe
        # A multilingual decoder can detect the language of each segment on its
        # own encoder output. Older faster-whisper releases need the two passes.
        detect_in_decode = False
        if (FAST_LIVE and _asr_backend == "faster-whisper"
                and getattr(getattr(model, "model", None), "is_multilingual", False)):
            try:
                detect_in_decode = "multilingual" in inspect.signature(orig_model_transcribe).parameters
            except (TypeError, ValueError):
                pass

        def _tuned_model_transcribe(*args, **kwargs):
            kwargs["condition_on_previous_text"] = False
            kwargs["beam_size"] = ASR_BEAM_SIZE
            kwargs["best_of"] = 1
            if FAST_LIVE and _asr_backend == "faster-whisper":
                # Revisit a tentative word with the next audio chunk instead of
                # retrying the very same fragment at six sampling temperatures.
                kwargs["temperature"] = 0.0
                # On small windows, an acoustic loop (e.g. dozens of identical
                # words on 2 s of audio) can otherwise monopolize the decoder.
                if args and isinstance(args[0], np.ndarray) and args[0].size <= 12 * 16000:
                    # Cover the catch-up window too. Retain all unconfirmed audio
                    # for the next pass even when this decode reaches its limit.
                    kwargs.setdefault("max_new_tokens", 16 + args[0].size // 1250)
                # WLK passes older confirmed text as a prompt on every
                # overlapping decode. Only shorten prior context, not the
                # glossary prompt or any confirmed source in the journal.
                history = kwargs.get("initial_prompt")
                if isinstance(history, str) and _CJK_RE.search(history[-12:]):
                    history = history[-36:]
                    # Repeated spans in the prompt can make Whisper echo the
                    # overlap for seconds. Limit the hint, never the transcript.
                    if re.search(r"([\u4e00-\u9fff]{3}).*\1", history):
                        history = history[-12:]
                        kwargs.setdefault("no_repeat_ngram_size", 10)
                    kwargs["initial_prompt"] = history
                    # Keep two hypotheses for onset and English. When an
                    # established Chinese prefix is available the next window
                    # will already revisit its tail. Honor an explicit beam.
                    if ASR_BEAM_SIZE == 2 and not os.getenv("ASR_BEAM_SIZE"):
                        kwargs["beam_size"] = 1
            if not kwargs.get("initial_prompt"):
                dyn = _build_dynamic_initial_prompt(kwargs.get("language"))
                if dyn:
                    kwargs["initial_prompt"] = dyn
            if detect_in_decode and not kwargs.get("language") and len(args) <= 1:
                # This only initializes the tokenizer. Each segment replaces its
                # language token before decoding, including mid-session switches.
                kwargs["language"] = "zh"
                kwargs["multilingual"] = True
            return orig_model_transcribe(*args, **kwargs)

        model.transcribe = _tuned_model_transcribe
        model._hy_tuned = True


def install_vac_preroll(
    processor,
    *,
    preroll_ms: int = VAC_PREROLL_MS,
    threshold: float = VAC_THRESHOLD,
    min_silence_ms: int = VAC_MIN_SILENCE_MS,
    speech_pad_ms: int = VAC_SPEECH_PAD_MS,
) -> None:
    """Tune outer Silero VAC sensitivity and prepend a pre-roll audio ring buffer on speech onset."""
    vac = getattr(processor, "vac", None)
    if vac is None or not hasattr(processor, "_end_silence") or not hasattr(processor, "_enqueue_active_audio"):
        return
    sr = int(getattr(processor, "sample_rate", 16000) or 16000)
    if hasattr(vac, "threshold"):
        vac.threshold = float(threshold)
    if hasattr(vac, "min_silence_samples"):
        vac.min_silence_samples = sr * int(min_silence_ms) / 1000.0
    if hasattr(vac, "speech_pad_samples"):
        vac.speech_pad_samples = sr * int(speech_pad_ms) / 1000.0

    max_samples = max(1, int(sr * max(0, int(preroll_ms)) / 1000))
    preroll_chunks: deque[np.ndarray] = deque()
    preroll_len = 0
    pending_preroll: list[np.ndarray] = []

    orig_vac_call = vac
    orig_end_silence = processor._end_silence
    orig_enqueue = processor._enqueue_active_audio

    def _push_preroll(chunk: np.ndarray) -> None:
        nonlocal preroll_len
        if chunk is None or chunk.size == 0:
            return
        preroll_chunks.append(chunk.copy())
        preroll_len += int(chunk.size)
        while preroll_len > max_samples and preroll_chunks:
            excess = preroll_len - max_samples
            head = preroll_chunks[0]
            if head.size <= excess:
                preroll_chunks.popleft()
                preroll_len -= int(head.size)
            else:
                preroll_chunks[0] = head[excess:]
                preroll_len -= excess
                break

    def _take_preroll() -> np.ndarray | None:
        nonlocal preroll_len
        if not preroll_chunks:
            return None
        combined = np.concatenate(list(preroll_chunks))
        preroll_chunks.clear()
        preroll_len = 0
        return combined

    def _vac_with_preroll(pcm_chunk: np.ndarray, *args, **kwargs):
        res = orig_vac_call(pcm_chunk, *args, **kwargs)
        if getattr(processor, "current_silence", None) is not None:
            if res is not None and "start" in res:
                taken = _take_preroll()
                pending_preroll.clear()
                if taken is not None and taken.size > 0:
                    pending_preroll.append(taken)
            else:
                _push_preroll(pcm_chunk)
        return res

    async def _end_silence_with_preroll(at_sample: int | None = None) -> None:
        silence_obj = getattr(processor, "current_silence", None)
        pre = pending_preroll.pop(0) if pending_preroll else None
        if pre is None and silence_obj is not None:
            taken = _take_preroll()
            if taken is not None and taken.size > 0 and getattr(processor, "is_stopping", False):
                pre = taken
        if pre is not None and pre.size > 0 and silence_obj is not None:
            cur_total = int(getattr(processor, "total_pcm_samples", 0) or 0)
            sil_start_sample = max(0, int(round(float(getattr(silence_obj, "start", 0.0) or 0.0) * sr)))
            available = max(0, cur_total - sil_start_sample)
            if pre.size > available:
                pre = pre[-available:] if available > 0 else np.array([], dtype=np.float32)
            adjusted_at = cur_total - int(pre.size)
            await orig_end_silence(at_sample=adjusted_at)
            if pre.size > 0:
                await orig_enqueue(pre)
            return
        await orig_end_silence(at_sample=at_sample)

    processor.vac = _vac_with_preroll
    processor._end_silence = _end_silence_with_preroll


def install_live_window(processor) -> None:
    """Keep WLK's agreement and silence rules, but avoid decoding old speech on every tick."""
    trans = getattr(processor, "transcription", None)
    if not FAST_LIVE or _asr_backend != "faster-whisper" or not all(
        hasattr(trans, name) for name in ("process_iter", "start_silence", "finish", "committed",
            "chunk_at", "get_audio_buffer_end_time", "buffer_time_offset", "audio_buffer", "SAMPLING_RATE")
    ):
        return
    decode, silence, finish = trans.process_iter, trans.start_silence, trans.finish
    waiting = closing = False

    def step():
        nonlocal waiting
        end = trans.get_audio_buffer_end_time()
        duration = end - trans.buffer_time_offset
        # At onset the first block is often almost entirely pre-roll. Running a
        # decoder there can echo its prompt and queue real speech behind it.
        waiting = (not trans.committed and duration < 1.12 and not closing
                   and not getattr(processor, "is_stopping", False))
        if waiting:
            return [], end
        if trans.committed and duration > 3.2:
            # Keep acoustic overlap at both boundaries. Never shorten the WLK
            # no-progress timeout or discard disputed words to reduce lag.
            # Chinese accumulates far more decoder tokens per second. Keep a
            # wider overlap for English and other word-separated speech.
            chinese = bool(_CJK_RE.search(trans.committed[-1].text))
            if not chinese and duration <= 4.4:
                return decode()
            limit = min(end - (1.65 if chinese else 2.2),
                        trans.committed[-1].end - (0.4 if chinese else 0.65))
            cut = next((word.end for word in reversed(trans.committed) if word.end <= limit), None)
            if cut is not None and cut > trans.buffer_time_offset + 0.6:
                trans.chunk_at(cut)
        return decode()

    def flush_pause():
        nonlocal closing
        closing = True
        try:
            return silence()
        finally:
            closing = False

    def flush_stop():
        nonlocal waiting
        if not waiting:
            return finish()
        waiting = False
        committed, _ = decode()
        tail, end = finish()
        return committed + tail, end

    trans.process_iter, trans.start_silence, trans.finish = step, flush_pause, flush_stop


def install_tail_flush(processor) -> None:
    """Rescue uncommitted trailing tokens before WLK >=5s silence reset clears the hypothesis buffer."""
    trans = getattr(processor, "transcription", None)
    if trans is None or not hasattr(trans, "end_silence") or not hasattr(trans, "transcript_buffer"):
        return
    orig_end_silence = trans.end_silence

    def _end_silence_with_tail_flush(silence_duration: float | None, offset: float):
        if silence_duration and silence_duration >= 5.0:
            tbuf = getattr(trans, "transcript_buffer", None)
            buf_tokens = [t for t in (getattr(tbuf, "buffer", []) or []) if getattr(t, "text", "").strip()]
            if buf_tokens:
                pstate = getattr(processor, "state", None)
                if pstate is not None:
                    if hasattr(pstate, "tokens") and isinstance(pstate.tokens, list):
                        pstate.tokens.extend(buf_tokens)
                    if hasattr(pstate, "new_tokens") and isinstance(pstate.new_tokens, list):
                        pstate.new_tokens.extend(buf_tokens)
                if hasattr(tbuf, "buffer") and isinstance(tbuf.buffer, list):
                    tbuf.buffer.clear()
        return orig_end_silence(silence_duration, offset)

    trans.end_silence = _end_silence_with_tail_flush


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


@asynccontextmanager
async def lifespan(app: FastAPI):
    with _scheduler:
        async with _engine_lifespan(app):
            yield


@asynccontextmanager
async def _engine_lifespan(app: FastAPI):
    global engine, _mt_client, ASR_MODEL, _asr_rtf
    _startup("lifespan")

    async def prepare(label, function, *args):
        result = await asyncio.to_thread(function, *args)
        _startup(label)
        return result

    # Keep DSP import off the event loop and off the first audio frame.
    profile, _ = await asyncio.gather(
        prepare("asr", _load_profile, ASR_MODEL), prepare("audio", prepare_signal),
    )
    engine, _asr_rtf = profile
    if ASR_AUTO and ASR_MODEL == xasr.DEFAULT:
        preferred, _ = online_asr.recommend(
            _asr_rtf, online_asr.available(xasr.ECO), two_inputs=os.getenv("ASR_TWO_INPUTS") == "1",
        )
        if preferred != ASR_MODEL:
            engine = None
            try:
                engine, _asr_rtf = await asyncio.to_thread(_load_profile, preferred)
                ASR_MODEL = preferred
            except (ImportError, OSError, RuntimeError, ValueError):
                log.exception("低功耗档不可用，恢复 160 ms")
                engine, _asr_rtf = await asyncio.to_thread(_load_profile, ASR_MODEL)
    # 关键：本地环回端口强制禁用系统/环境变量代理，防止断网或代理失效时拦截 127.0.0.1:8080 翻译请求
    _mt_client = httpx.AsyncClient(
        timeout=httpx.Timeout(MT_TIMEOUT + 2),
        trust_env=not _is_loopback_url(MT_URL),
    )
    log.info("Engine ready: %s/%s policy=%s lang=%s denoise=%s agc=%s",
             _asr_backend, ASR_MODEL, _asr_policy, ASR_LANG,
             AUDIO_DENOISE, AUDIO_AGC)
    log.info("MT endpoint: %s target=%s token_auth=%s", MT_URL, TARGET_LANG_FULL, bool(ACCESS_TOKEN))
    await asyncio.to_thread(_reload_glossary_if_needed)
    _startup("ready")
    watch_stop = asyncio.Event()
    watch_task = asyncio.create_task(_glossary_watch_loop(watch_stop)) if GLOSSARY_WATCH_INTERVAL > 0 else None
    try:
        yield
    finally:
        watch_stop.set()
        if watch_task is not None:
            watch_task.cancel()
            await asyncio.gather(watch_task, return_exceptions=True)
        if _mt_client is not None:
            await _mt_client.aclose()


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[f"http://{HOST}:{PORT}", f"http://localhost:{PORT}",
                   f"http://127.0.0.1:{PORT}"],
    allow_credentials=False, allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"],
)

sessions = 0
_active_sessions: dict[int, SessionState] = {}
_journal_revision = 0
_watchers: set[WebSocket] = set()
_latest_broadcast: dict = {}
_latest_desktop: dict = {}


def _public_frame(payload):
    """Expose only aligned, track-specific StreamRevise drafts to live viewers."""
    out = {k: v for k, v in payload.items() if k not in ("buffer_translation", "buffer_translation_source", "buffer_streaming")}
    # StreamRevise attaches aligned drafts only to open ASR rows. Other engines
    # keep their speculative translations private, including during replay.
    for i in range(len(out["lines"]) - 1, -1, -1):
        row = out["lines"][i]
        if row.get("speaker") != -2:
            if "preview" in row and not (MT_STREAMREVISE and row.get("confirmed") is False):
                out["lines"] = out["lines"].copy()
                out["lines"][i] = {k: v for k, v in row.items() if k != "preview"}
            break
    return out


def _wire_frame(websocket: WebSocket, payload: dict, offset: int, *,
                edits: list | None = None, tail_from: int = 0) -> dict:
    payload = _public_frame(payload)
    if websocket.query_params.get("delta") != "1":
        return payload
    if edits and websocket.query_params.get("patches") == "1":
        return {**payload, "line_edits": edits, "lines_from": tail_from,
                "lines": payload["lines"][tail_from:]}
    if offset:
        return {**payload, "lines_from": offset, "lines": payload["lines"][offset:]}
    return payload


async def _broadcast_watchers(payload: dict, offset: int = 0, *,
                              edits: list | None = None, tail_from: int = 0) -> None:
    global _latest_broadcast, _latest_desktop
    revision = payload.get("journal_revision")
    if revision != _journal_revision:
        return
    if payload.get("session_epoch") != _latest_broadcast.get("session_epoch"):
        offset = 0
        edits = None
    payload = _public_frame(payload)
    _latest_broadcast = payload
    source = _active_sessions.get(payload.get("session_epoch"))
    # A journal reset must reach every viewer, regardless of source.
    desktop = "session_epoch" not in payload or bool(source and source.desktop_source)
    if desktop:
        _latest_desktop = payload
    if not _watchers:
        return
    dead: list[WebSocket] = []
    for ws in list(_watchers):
        if revision != _journal_revision:
            break
        if not desktop and ws.query_params.get("desktop") == "1":
            continue
        try:
            frame = _wire_frame(ws, payload, offset, edits=edits, tail_from=tail_from)
            await asyncio.wait_for(ws.send_json(frame), WATCH_SEND_TIMEOUT)
        except asyncio.TimeoutError:
            _diag("watcher_timeout", session=payload.get("session_epoch"))
            dead.append(ws)
            try:
                await asyncio.wait_for(ws.close(code=1013), .25)
            except (RuntimeError, OSError, asyncio.TimeoutError, WebSocketDisconnect, StarletteWebSocketDisconnect):
                pass
        except Exception:
            dead.append(ws)
    for ws in dead:
        _watchers.discard(ws)


async def _withdraw_previews(epoch):
    """A reconnecting viewer must not see an unfinished translation after an error."""
    global _latest_desktop
    for payload in (_latest_broadcast, _latest_desktop):
        if payload.get("session_epoch") != epoch:
            continue
        lines = payload.get("lines", ())
        if not any("preview" in line for line in lines):
            continue
        clean = {**payload, "lines": [
            {k: v for k, v in line.items() if k != "preview"} if "preview" in line else line
            for line in lines
        ]}
        if payload is _latest_desktop:
            _latest_desktop = clean
        if payload is _latest_broadcast:
            await _broadcast_watchers(clean)


def token_ok(request: Request | WebSocket) -> bool:
    if not ACCESS_TOKEN:
        return True
    # The managed web window opens a direct socket to this local service.
    # Its session is scoped to that origin and never grants HTTP write access.
    if isinstance(request, WebSocket) and request.client and request.client.host in ("127.0.0.1", "::1"):
        origin = os.getenv("SHISHIZIMU_WEB_ORIGIN")
        session = os.getenv("SHISHIZIMU_WEB_SESSION")
        if origin and session and request.headers.get("origin") == origin:
            try:
                port = urlparse(origin).port
            except ValueError:
                port = None
            if port and secrets.compare_digest(request.cookies.get(f"ssz_web_{port}", "").encode(), session.encode()):
                return True
    token = request.query_params.get("token") or ""
    if not token:
        auth = request.headers.get("authorization") or ""
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
    return bool(token) and secrets.compare_digest(token.encode(), ACCESS_TOKEN.encode())


def write_request_ok(request: Request) -> bool:
    """Require a same-origin browser session or the explicitly configured API token."""
    origin = request.headers.get("origin")
    expected_origin = f"{request.url.scheme}://{request.url.netloc}"
    if origin is not None and origin != expected_origin:
        return False
    if request.headers.get("sec-fetch-site") not in (None, "same-origin", "none"):
        return False
    if ACCESS_TOKEN:
        return token_ok(request)
    key = request.cookies.get(LOCAL_SESSION_COOKIE, "")
    return _is_loopback_url(str(request.url)) and secrets.compare_digest(key.encode(), _local_session_key.encode())


def origin_ok(websocket: WebSocket) -> bool:
    """Defend against CSWSH: reject non-loopback web Origins when bound locally."""
    origin = websocket.headers.get("origin")
    if not origin:
        return True
    parsed = urlparse(origin)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    allowed = {"127.0.0.1", "localhost", "::1"}
    if HOST not in ("0.0.0.0", "::", ""):
        allowed.add(HOST.lower())
    elif websocket.url.hostname:
        allowed.add(websocket.url.hostname.lower())
    return host in allowed


@app.get("/")
async def index(request: Request):
    return await subtitle_page(request)


def _desktop_audio() -> dict | None:
    # A /watch connection alone tells us nothing about an audio device.
    state = max((s for s in _active_sessions.values() if s.desktop_source and not s.input_ended),
                key=lambda s: s.last_audio, default=None)
    if state is None:
        return None
    now = time.monotonic()
    return {"source": state.desktop_source,
            "receiving": bool(state.last_audio and now - state.last_audio < 3),
            "signal": bool(state.last_signal and now - state.last_signal < 6)}


@app.get("/health")
async def health():
    snap = _get_glossary_snapshot()
    return JSONResponse({
        "status": "ok",
        "version": __version__,
        "engine": engine is not None,
        "backend": _asr_backend,
        "policy": _asr_policy,
        "asr_device": "cpu",
        "fast_live": FAST_LIVE,
        "mt_stream": MT_STREAM,
        "asr_model": ASR_MODEL,
        "asr_auto": ASR_AUTO, "asr_rtf": _asr_rtf,
        "asr_scheduler": _scheduler.status(),
        "channel_mode": CHANNEL_MODE, "dual_enabled": _dual_enabled(),
        "early_hits": _early_hits, "streamrevise": MT_STREAMREVISE, "mt_acceleration": os.getenv("MT_ACCELERATION", ""),
        "asr_lang": ASR_LANG,
        "asr_profiles": [m for m in xasr.MODELS if online_asr.available(m)],
        "source": SOURCE_LANG_FULL,
        "target": TARGET_LANG_FULL,
        "glossary": snap.glossary_id,
        "glossary_name": snap.name,
        "glossary_count": len(snap.entries),
        "glossaries": list(_cached_glossaries_list),
        "denoise": AUDIO_DENOISE,
        "agc": AUDIO_AGC,
        "simplify_zh": SIMPLIFY_ZH,
        "asr_refine": bool(ASR_REFINE and REFINE_URL),
        "refine_available": bool(REFINE_URL),
        "refine_tier": REFINE_TIER if REFINE_URL else "",
        "refine_model": REFINE_MODEL if REFINE_URL else "",
        "refine_ok": mt_state.refine_ok,
        "mt_degraded": mt_state.degraded,
        "mt_ok": mt_state.ok,
        "mt_failed": mt_state.failed,
        "sessions": sessions,
        "desktop_audio": _desktop_audio(),
        "journal_revision": _journal_revision,
    })


@app.get("/config")
async def get_config():
    snap = _get_glossary_snapshot()
    return JSONResponse({
        "asr_lang": ASR_LANG,
        "target_lang": TARGET_LANG_FULL,
        "glossary": snap.glossary_id,
        "glossary_name": snap.name,
        "glossary_count": len(snap.entries),
        "glossaries": list(_cached_glossaries_list),
        "asr_model": ASR_MODEL,
        "channel_mode": CHANNEL_MODE,
        "policy": _asr_policy,
        "asr_device": "cpu",
        "denoise": AUDIO_DENOISE,
        "agc": AUDIO_AGC,
        "simplify_zh": SIMPLIFY_ZH,
        "skip_same_lang": SKIP_SAME_LANG,
        "asr_refine": bool(ASR_REFINE and REFINE_URL),
        "refine_available": bool(REFINE_URL),
        "refine_tier": REFINE_TIER if REFINE_URL else "",
        "refine_model": REFINE_MODEL if REFINE_URL else "",
    })


@app.post("/config")
async def update_config(request: Request):
    """Update runtime ASR/MT language, glossary, and DSP preprocessing toggles."""
    if not write_request_ok(request):
        return JSONResponse({"error": "invalid token"}, status_code=401)
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid json"}, status_code=400)

    global TARGET_LANG_FULL, AUDIO_DENOISE, AUDIO_AGC, ASR_MODEL, engine, CHANNEL_MODE, _asr_rtf, ASR_AUTO
    changed_mt_view = False
    if not isinstance(data, dict):
        return JSONResponse({"error": "设置格式无效。"}, status_code=400)
    if "glossary" in data and not isinstance(data["glossary"], str):
        return JSONResponse({"error": "术语表设置无效。"}, status_code=400)
    req_glossary = normalize_glossary_id(data.get("glossary", ACTIVE_GLOSSARY), fallback=DEFAULT_GLOSSARY_ID)
    mode = data.get("channel_mode", CHANNEL_MODE)
    if mode not in ("auto", "mix", "dual"):
        return JSONResponse({"error": "双路识别设置无效。"}, status_code=400)
    if mode != CHANNEL_MODE and (sessions or _engine_lock.locked()):
        return JSONResponse({"error": "请先停止收音，再切换双路识别。"}, status_code=409)
    if "asr_model" in data and data["asr_model"] != ASR_MODEL:
        model = data["asr_model"]
        if model not in xasr.MODELS:
            return JSONResponse({"error": "识别档位无效。"}, status_code=400)
        if sessions or _engine_lock.locked():
            return JSONResponse({"error": "请先停止收音，再切换识别档位。"}, status_code=409)
        async with _engine_lock:
            if not online_asr.available(model):
                return JSONResponse({"error": "请在启动配置中下载所选识别档位。"}, status_code=409)
            engine = None
            try:
                engine, _asr_rtf = await asyncio.to_thread(_load_profile, model)
            except (ImportError, OSError, RuntimeError, ValueError):
                log.exception("Unable to switch X-ASR profile")
                engine, _asr_rtf = await asyncio.to_thread(_load_profile, ASR_MODEL)
                return JSONResponse({"error": "切换失败，已恢复原档位。"}, status_code=503)
            ASR_MODEL = model
            ASR_AUTO = False
    if "channel_mode" in data:
        CHANNEL_MODE = mode
    if "target_lang" in data and isinstance(data["target_lang"], str):
        tgt = data["target_lang"].strip()
        if tgt and tgt != TARGET_LANG_FULL:
            TARGET_LANG_FULL = tgt
            changed_mt_view = True
    snap = _get_glossary_snapshot()
    if isinstance(data.get("glossary"), str):
        switched, snap = await asyncio.to_thread(_apply_glossary_switch_sync, req_glossary)
        if switched:
            changed_mt_view = True
    if "denoise" in data:
        AUDIO_DENOISE = bool(data["denoise"])
    if "agc" in data:
        AUDIO_AGC = bool(data["agc"])
    if changed_mt_view:
        _notify_active_sessions()
    log.info(
        "Config updated: asr_lang=%s target_lang=%s glossary=%s denoise=%s agc=%s asr_refine=%s",
        ASR_LANG, TARGET_LANG_FULL, snap.glossary_id, AUDIO_DENOISE, AUDIO_AGC, ASR_REFINE,
    )
    return JSONResponse({
        "ok": True,
        "mt_stream": MT_STREAM,
        "asr_lang": ASR_LANG,
        "asr_model": ASR_MODEL,
        "channel_mode": CHANNEL_MODE,
        "target_lang": TARGET_LANG_FULL,
        "glossary": snap.glossary_id,
        "glossary_name": snap.name,
        "glossary_count": len(snap.entries),
        "glossaries": list(_cached_glossaries_list),
        "denoise": AUDIO_DENOISE,
        "agc": AUDIO_AGC,
        "asr_refine": bool(ASR_REFINE and REFINE_URL),
        "refine_available": bool(REFINE_URL),
    })


@app.get("/metrics")
async def metrics():
    return JSONResponse({
        "mt_requests": mt_state.requests,
        "mt_ok": mt_state.ok,
        "mt_failed": mt_state.failed,
        "mt_retries": mt_state.retries,
        "mt_term_misses": mt_state.term_misses,
        "mt_preview_failures": mt_state.preview_failures,
        "refine_ok": mt_state.refine_ok,
        "refine_failed": mt_state.refine_failed,
        "mt_latency_p50_ms": mt_state.pct(0.5),
        "mt_latency_p95_ms": mt_state.pct(0.95),
        "mt_degraded": mt_state.degraded,
        "active_sessions": sessions,
    })


@app.get("/glossaries")
async def get_glossaries():
    snap = await asyncio.to_thread(_reload_glossary_if_needed)
    return JSONResponse({
        "active": snap.glossary_id,
        "active_name": snap.name,
        "dir": GLOSSARIES_DIR,
        "glossaries": list(_cached_glossaries_list),
    })


@app.get("/terms")
async def get_terms():
    return JSONResponse(await asyncio.to_thread(_get_terms_snapshot_payload))


@app.post("/terms")
async def update_terms(request: Request):
    """Append a glossary line at runtime: {"src":"...","dst":"...","note":"..."}."""
    if not write_request_ok(request):
        return JSONResponse({"error": "invalid token"}, status_code=401)
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid json"}, status_code=400)
    src = (data.get("src") or "").strip()
    dst = (data.get("dst") or "").strip()
    note = (data.get("note") or "运行时追加").strip()
    if not src or not dst:
        return JSONResponse({"error": "src and dst required"}, status_code=400)
    if any(ch in val for val in (src, dst, note) for ch in ("\t", "\r", "\n")):
        return JSONResponse({"error": "tab/newline characters are not allowed"}, status_code=400)
    _, snap = await asyncio.to_thread(_append_term_and_reload_sync, src, dst, note)
    _notify_active_sessions()
    return JSONResponse({"ok": True, "src": src, "dst": dst, "count": len(snap.entries)})


@app.delete("/terms")
async def delete_term(request: Request):
    """Remove glossary entries matching {"src": "..."} at runtime."""
    if not write_request_ok(request):
        return JSONResponse({"error": "invalid token"}, status_code=401)
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid json"}, status_code=400)
    src = (data.get("src") or "").strip()
    if not src:
        return JSONResponse({"error": "src required"}, status_code=400)
    removed, snap = await asyncio.to_thread(_remove_term_and_reload_sync, src)
    if removed:
        _notify_active_sessions()
    return JSONResponse({"ok": True, "removed": removed, "count": len(snap.entries)})


@app.get("/export/defaults")
async def get_export_defaults(request: Request):
    defaults = {
        "directory": str(default_export_dir()),
        "filename": default_filename(),
        "formats": list(VALID_FORMATS),
    }
    if write_request_ok(request):
        try:
            defaults["parts"] = await asyncio.to_thread(journal.list_parts)
        except OSError:
            defaults["parts"] = None  # 当前场次仍可单独导出。
        defaults["has_current"] = journal.has_records()
        defaults["journal_revision"] = _journal_revision
    return JSONResponse(defaults)


@app.post("/journal/split")
async def split_live_journal(request: Request):
    """只在用户确认并完成最后一句后分场。与收音启动、清空共用事件循环。"""
    global _journal_revision, _recent_context_tail
    if not write_request_ok(request):
        return JSONResponse({"ok": False, "error": "invalid token"}, status_code=403)
    if await request.body():
        try:
            data = await request.json()
        except ValueError:
            data = None
        if not isinstance(data, dict) or data.get("revision", _journal_revision) != _journal_revision:
            return JSONResponse({"ok": False, "error": "当前场次已变化，请核对后再分场。"}, status_code=409)
    try:
        part = journal.split()
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=409)
    except OSError:
        return JSONResponse({"ok": False, "error": "分场保存失败，本场记录已保留。请检查目录权限和磁盘空间。"}, status_code=500)
    _recent_context_tail = ""
    _journal_revision += 1
    revision = _journal_revision
    await _broadcast_watchers({"lines": [], "journal_revision": revision})
    return JSONResponse({"ok": True, "part": part, "journal_revision": revision})


@app.post("/journal/clear")
async def clear_live_journal(request: Request):
    """Explicitly clear the single rolling live ledger after user confirmation."""
    if not write_request_ok(request):
        return JSONResponse({"ok": False, "error": "invalid token"}, status_code=403)
    try:
        journal.clear()
    except OSError:
        return JSONResponse({"ok": False, "error": "无法清空会议记录"}, status_code=500)
    global _journal_revision, _recent_context_tail
    _recent_context_tail = ""
    _journal_revision += 1
    revision = _journal_revision
    for state in _active_sessions.values():
        state.cleared_line_count = max(state.cleared_line_count, state.raw_line_count)
        state.cleared_buffer = state.latest_payload.get("buffer_transcription") or state.cleared_buffer
        state.latest_payload = {}
        state.reset_prefix()
        _cancel_debounce(state)
        _sync_tail(state, None)
        _drop_interim(state)
        _clear_revisions(state)
        if state.early_task:
            state.early_task.cancel()
            state.early_task = state.early_key = None
        state.finalized_results.clear()
        state.text_translations.clear()
        state.journal_count = 0
    await _broadcast_watchers({"lines": [], "journal_revision": revision})
    return JSONResponse({"ok": True, "journal_revision": revision})


@app.post("/export")
async def export_meeting_records(request: Request):
    if not write_request_ok(request):
        return JSONResponse({"ok": False, "error": "invalid token"}, status_code=403)
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "invalid body"}, status_code=400)
    records = body.get("records")
    if not isinstance(records, list):
        return JSONResponse({"ok": False, "error": "records must be a list"}, status_code=400)
    use_journal = body.get("use_journal", True)
    part_id = body.get("part", "")
    if not isinstance(part_id, str):
        return JSONResponse({"ok": False, "error": "无效场次"}, status_code=400)
    if part_id:
        try:
            final_records = await asyncio.to_thread(journal.part_records, part_id)
        except ValueError:
            return JSONResponse({"ok": False, "error": "所选场次不存在，请重新选择。"}, status_code=400)
        except OSError:
            return JSONResponse({"ok": False, "error": "无法完整读取所选场次，已取消导出。"}, status_code=500)
    else:
        if use_journal and body.get("revision", _journal_revision) != _journal_revision:
            return JSONResponse({"ok": False, "error": "当前场次已变化，请重新打开导出窗口。"}, status_code=409)
        final_records = journal.resolve_export_records(records) if use_journal else list(records)
    if not final_records:
        return JSONResponse({"ok": False, "error": "暂无已定稿字幕记录可导出"}, status_code=400)
    fmt = str(body.get("format") or "docx")
    directory = body.get("directory")
    filename = body.get("filename")
    try:
        out_path = export_records(
            final_records,
            fmt=fmt,
            directory=directory,
            filename=filename,
        )
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    except OSError:
        return JSONResponse({"ok": False, "error": "保存失败，请检查目标目录是否有写入权限或文件是否被占用"}, status_code=500)
    return JSONResponse({
        "ok": True,
        "count": len(final_records),
        "path": str(out_path),
        "directory": str(out_path.parent),
        "filename": out_path.name,
    })


@app.post("/export/open-dir")
async def open_export_directory(request: Request):
    if not write_request_ok(request):
        return JSONResponse({"ok": False, "error": "invalid token"}, status_code=403)
    try:
        body = await request.json()
    except Exception:
        body = {}
    directory = body.get("directory") if isinstance(body, dict) else None
    try:
        opened = open_directory(directory)
    except OSError:
        return JSONResponse({"ok": False, "error": "无法打开目标目录，请检查路径是否存在"}, status_code=500)
    return JSONResponse({"ok": True, "directory": str(opened)})


@app.post("/export/pick-dir")
async def pick_export_directory(request: Request):
    if not write_request_ok(request):
        return JSONResponse({"ok": False, "error": "invalid token"}, status_code=403)
    try:
        body = await request.json()
    except Exception:
        body = {}
    initial_dir = body.get("directory") if isinstance(body, dict) else None
    selected = await asyncio.to_thread(pick_directory, initial_dir)
    return JSONResponse({
        "ok": True,
        "cancelled": not bool(selected),
        "directory": selected,
    })


@app.get("/subtitle")
async def subtitle_page(request: Request):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "subtitle.html")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            response = HTMLResponse(f.read())
        if not ACCESS_TOKEN and _is_loopback_url(str(request.url)):
            response.set_cookie(
                LOCAL_SESSION_COOKIE, _local_session_key,
                httponly=True, samesite="strict", secure=request.url.scheme == "https",
            )
            response.headers["Cache-Control"] = "no-store"
        return response
    return HTMLResponse("<h3>subtitle.html not found</h3>", status_code=404)


def _frame_config() -> tuple:
    return (TARGET_LANG_FULL, ASR_LANG, SIMPLIFY_ZH, ASR_MERGE_GAP_SEC,
            ASR_MERGE_MAX_CHARS, ASR_SPLIT_SOFT_CHARS, ASR_SPLIT_HARD_CHARS, FAST_LIVE)


def _prepare_frame(state: SessionState, payload: dict) -> dict:
    """Keep validated source segments through the last safe boundary before an edit."""
    raw = payload.get("lines") or []
    base = len(state.fixed_raw)
    config = _frame_config()
    if config != state.frame_config:
        state.reset_prefix()
        state.frame_config = config
        base = 0
    elif base:
        required = state.boundaries[-1][-1]
        previous = state.fixed_raw
        if required > base:
            previous = previous + state.tail_raw[:required - base]
        unchanged = common_prefix_size(raw, previous, min(required, len(raw)))
        if unchanged < required or len(raw) <= base:
            state.rewind_prefix(min(unchanged, max(0, len(raw) - 1)))
            base = len(state.fixed_raw)
    # A producer may mutate the same line dictionaries on its next tick.
    state.tail_raw = [line.copy() for line in raw[base:]]
    # Track source boundaries through filtering, many-to-one merges and one-to-many splits.
    payload["lines"] = [dict(line, _raw_end=i) for i, line in enumerate(state.tail_raw, base + 1)]
    if state.fixed_speaker is not None and state.diarizer is not None:
        state.diarizer.resume_after(state.fixed_speaker)
    postprocess_payload(payload, diarizer=state.diarizer)
    # Whisper may echo the end of its initial prompt before committing any speech.
    # Suppress only that draft. Never remove words from a committed source line.
    draft = payload.get("buffer_transcription") or ""
    if (not state.fixed_speech and len(draft) >= 10
            and (_SIMPLIFIED_ZH_PROMPT.endswith(draft) or re.fullmatch(r"这.{0,2}是简体中文和规范标点。", draft))
            and not any(line.get("speaker") != -2 for line in payload["lines"])):
        payload["buffer_transcription"] = ""
    state.raw_ends = [line.pop("_raw_end") for line in payload["lines"]]
    payload["journal_revision"] = _journal_revision
    payload["session_epoch"] = state.epoch
    return payload


def _advance_prefix(state: SessionState, frame: dict) -> None:
    """Keep complete source segments, tracking any holes in their translations."""
    lines = frame["lines"]
    last = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].get("speaker") != -2), -1)
    speech = state.fixed_speech
    speaker = state.fixed_speaker
    count = 0
    offset = len(state.fixed_lines)
    holes = {}
    for i in range(last):
        line = lines[i]
        if line.get("confirmed") is False:
            break
        required = state.raw_ends[i]
        if line.get("speaker") != -2:
            src = line["text"].strip()
            if not (line.get("translation") or line.get("same_lang")):
                holes[i] = speech
            speech += 1
            if line.get("track") != "mic":
                speaker = line.get("speaker")
            if not src.endswith(_SENTENCE_END_CHARS) and ASR_MERGE_GAP_SEC > 0:
                required = state.raw_ends[i + 1]
        if state.raw_ends[i] != state.raw_ends[i + 1]:
            count = i + 1
            state.boundaries.append((state.raw_ends[i], offset + count, speech, speaker, required))
            state.fixed_speech = speech
            state.fixed_speaker = speaker
    if count:
        for i, idx in holes.items():
            if i < count:
                state.pending_lines[offset + i] = idx
                state.term_context.remember_pending(idx)
        consumed = state.raw_ends[count - 1] - len(state.fixed_raw)
        state.fixed_raw.extend(state.tail_raw[:consumed])
        state.tail_raw = state.tail_raw[consumed:]
        state.fixed_lines.extend(lines[:count])
        state.raw_ends = state.raw_ends[count:]
        state.last_sent_sig = _payload_signature(state.active_frame())


def _backfill_history(state: SessionState, edits: list | None) -> int:
    """Refresh only outstanding rows, without touching previously published snapshots."""
    first = len(state.fixed_lines)
    ready = state.ready_sources
    if not ready:
        return first
    resolved = []
    for row, idx in state.pending_lines.items():
        old = state.fixed_lines[row]
        if old["text"].strip() not in ready:
            continue
        line = old.copy()
        fill_translations({"lines": [line]}, state, speech_offset=idx, committed_only=True)
        if line != old:
            journal.upsert_payload_lines(state.epoch, [line], speech_offset=idx)
            if (sink := latency.current().terms) is not None:
                sink.published(idx, line, _journal_revision, mt_state.degraded)
            state.fixed_lines[row] = line
            if edits is not None:
                edits.append([row, line])
            first = min(first, row)
        if line.get("translation") or line.get("same_lang"):
            resolved.append(row)
    for row in resolved:
        state.term_context.pending.pop(state.pending_lines.pop(row), None)
    ready.clear()
    return first


def _update_frame(state: SessionState, frame: dict, *, edits: list | None = None) -> int | None:
    """Commit the mutable suffix. Return the first output index to replace, or None for a repeat."""
    fill_translations(frame, state, speech_offset=state.fixed_speech)
    if any("confirmed" in line for line in frame["lines"]):
        for key in ("buffer_translation", "buffer_translation_source", "buffer_streaming"):
            frame.pop(key, None)
    offset = _backfill_history(state, edits) if state.pending_lines else len(state.fixed_lines)
    state.latest_payload = {**frame, "lines": state.fixed_lines + frame["lines"]}
    sig = _payload_signature(frame)
    if sig == state.last_sent_sig and offset == len(state.fixed_lines):
        return None
    with latency.current().span("journal"):
        state.journal_count = journal.upsert_payload_lines(
            state.epoch, frame["lines"], speech_offset=state.fixed_speech, previous_count=state.journal_count
    )
    if (sink := latency.current().terms) is not None:
        idx = state.fixed_speech
        for line in frame["lines"]:
            if line.get("speaker") != -2:
                sink.published(idx, line, _journal_revision, mt_state.degraded)
                idx += 1
    state.last_sent_sig = sig
    _advance_prefix(state, frame)
    return offset


def _refresh_frame(state: SessionState) -> dict:
    # Translation-only updates must not run diarization or split processed text again.
    if state.frame_config != _frame_config():
        return _prepare_frame(state, {**state.latest_payload, "lines": state.fixed_raw + state.tail_raw})
    frame = state.active_frame()
    frame["lines"] = [line.copy() for line in frame["lines"]]
    return frame


async def _publish_frame(state: SessionState, websocket: WebSocket, frame: dict, *, from_asr: bool = False) -> None:
    tail_from = len(state.fixed_lines)
    edits = [] if state.pending_lines else None
    trace = latency.current()
    with trace.span("frame_update"):
        offset = _update_frame(state, frame, edits=edits)
    if from_asr:
        # Update the queued source before a slow socket can let an obsolete timer fire.
        schedule_translations(state.active_frame(), state, speech_offset=state.fixed_speech)
    if offset is None:
        return
    payload = state.latest_payload
    with trace.span("send_source"):
        # A stalled source must not hold send_lock indefinitely.
        async with asyncio.timeout(DESKTOP_TIMEOUT):
            await websocket.send_json(_wire_frame(websocket, payload, offset, edits=edits, tail_from=tail_from))
    trace.gauge("watchers", len(_watchers))
    with trace.span("send_viewers"):
        await _broadcast_watchers(payload, offset, edits=edits, tail_from=tail_from)


async def _finish_translations(state: SessionState) -> None:
    """Drain successive batches, including a tail deferred by GPU congestion.

    Waiting on a single snapshot of inflight misses the tasks scheduled after
    that batch finishes. Stop when no progress is possible or the budget expires.
    """
    state.input_ended = True
    _drop_interim(state)
    _clear_revisions(state)
    if state.revision_tasks:
        await asyncio.gather(*state.revision_tasks, return_exceptions=True)
    if state.tail_work and state.tail_work.prefix:
        task = state.tail_work.task
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        state.tail_work = None
    deadline = time.monotonic() + MT_TIMEOUT + 2
    while state.latest_payload:
        if not mt_state.degraded:
            active = state.active_frame()
            if _has_unscheduled_work(active, state, include_tail=True, speech_offset=state.fixed_speech):
                schedule_translations(active, state, speech_offset=state.fixed_speech)
            flush_pending_debounce(state)
        pending = [task for task in state.inflight if not task.done()]
        remaining = deadline - time.monotonic()
        if not pending or remaining <= 0:
            # A final may have completed while cancellation of a preview was draining.
            async with state.send_lock:
                if state.latest_payload:
                    _update_frame(state, _refresh_frame(state))
            return
        before = state.completed
        attempted = {key[:2] for key in state.scheduled}
        _, waiting = await asyncio.wait(pending, timeout=remaining)
        if waiting:
            return
        async with state.send_lock:
            if state.latest_payload:
                _update_frame(state, _refresh_frame(state))
        if before == state.completed:
            # Discarded jobs for an older target/glossary may have held every slot.
            # Give the current version its first try, but never loop on failed work.
            current = (TARGET_LANG_FULL, _get_glossary_snapshot().cache_version)
            if not attempted or attempted == {current}:
                return


async def flusher(state: SessionState, websocket: WebSocket, stop: asyncio.Event):
    """Push corrected snapshots when background translations complete, recover, or backfill after congestion."""
    was_degraded = False
    while not stop.is_set():
        cur_degraded = mt_state.degraded
        if was_degraded and not cur_degraded and state.latest_payload:
            # 熔断冷却结束：立即自动补译此前因暂不可用而漏翻的字幕行
            schedule_translations(state.active_frame(), state, speech_offset=state.fixed_speech)
            state.dirty.set()
        elif not cur_degraded and state.latest_payload and not mt_state.is_compute_congested(len(state.inflight)):
            # 算力回归宽裕时，自动补全此前因拥堵退避暂未翻译的段落
            active = state.active_frame()
            if _has_unscheduled_work(active, state, include_tail=True, speech_offset=state.fixed_speech):
                schedule_translations(active, state, speech_offset=state.fixed_speech)
            elif MT_STREAMREVISE and not state.input_ended:
                # A track emits a stable prefix only once. Retry it after a
                # final on the opposite track releases the translation slots.
                _schedule_revisions(state, _speech_lines(active), state.fixed_speech,
                                    _get_glossary_snapshot(), TARGET_LANG_FULL)
        was_degraded = cur_degraded
        try:
            await asyncio.wait_for(state.dirty.wait(), timeout=0.2)
        except asyncio.TimeoutError:
            continue
        await asyncio.sleep(0)  # coalesce completions already queued on this event-loop turn
        state.dirty.clear()
        async with state.send_lock:
            if not state.latest_payload:
                continue
            try:
                await _publish_frame(state, websocket, _refresh_frame(state))
            except asyncio.TimeoutError:
                _diag("stalled", session=state.epoch, timeout_ms=int(DESKTOP_TIMEOUT * 1000))
                return
            except (WebSocketDisconnect, StarletteWebSocketDisconnect, RuntimeError):
                return


@app.websocket("/watch")
async def watch_endpoint(websocket: WebSocket):
    """Passive viewer WebSocket for displaying audio_agent.py subtitles in browser."""
    if not origin_ok(websocket):
        await websocket.close(code=4403, reason="origin not allowed")
        return
    if not token_ok(websocket):
        await websocket.close(code=4401, reason="invalid token")
        return
    await websocket.accept()
    _watchers.add(websocket)
    try:
        latest = _latest_desktop if websocket.query_params.get("desktop") == "1" else _latest_broadcast
        if latest and latest.get("journal_revision") == _journal_revision:
            await websocket.send_json(latest)
        while True:
            await websocket.receive_text()
    except (WebSocketDisconnect, StarletteWebSocketDisconnect, RuntimeError):
        pass
    finally:
        _watchers.discard(websocket)


class _RecognitionStopped(Exception):
    """The consumer exited while audio was still in flight."""


async def _browser_audio(websocket, trace):
    """An optional pair of numeric peaks per five seconds, separate from binary PCM."""
    while True:
        frame = await websocket.receive()
        if frame["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(frame.get("code", 1006))
        if frame.get("bytes") is not None:
            return frame["bytes"]
        match = re.fullmatch(r"c:([0-9]{1,7}):([0-9]{1,7})", frame.get("text") or "")
        if match:
            trace.observe("web_buffer_ms", int(match[1]))
            trace.observe("web_send_gap_ms", int(match[2]))


def _require_publisher(publisher):
    if publisher.done():
        raise _RecognitionStopped


async def _capture_io(operation, results, publisher, queue, timeout):
    """A disconnected consumer cannot wake a producer waiting on a full queue."""
    task = asyncio.create_task(operation)
    try:
        async with asyncio.timeout(timeout):
            while True:
                # A browser may go idle immediately after filling the last slot.
                # Keep the connection open if that backlog starts draining.
                full = timeout is None and queue is not None and queue.full()
                done, _ = await asyncio.wait((task, results, publisher), return_when=asyncio.FIRST_COMPLETED,
                                             timeout=DESKTOP_TIMEOUT if full else None)
                if done:
                    break
                if queue.full():
                    raise asyncio.TimeoutError
            _require_publisher(publisher)
            if results.done() and (results.cancelled() or not results.result() or
                                   (queue is not None and (not task.done() or not queue.empty()))):
                raise _RecognitionStopped
            return await task
    except BaseException:
        # Never let an abandoned receive or put outlive this session.
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise


async def _drain_recognition(results, publisher, queue):
    # EOS is already enqueued. Allow a slow backlog to drain as long as
    # the consumer keeps taking packets, even beyond one timeout interval.
    while not results.done():
        before = queue.qsize() if queue is not None else 0
        done, _ = await asyncio.wait((results, publisher), timeout=DESKTOP_TIMEOUT,
                                     return_when=asyncio.FIRST_COMPLETED)
        _require_publisher(publisher)
        if not done and (not before or queue.qsize() >= before):
            raise asyncio.TimeoutError
    if results.cancelled() or not results.result() or (queue is not None and not queue.empty()):
        raise _RecognitionStopped


@app.websocket("/asr")
async def websocket_endpoint(websocket: WebSocket):
    global sessions, _recent_context_tail
    mode = websocket.query_params.get("mode", "full")
    if mode != "full":
        await websocket.accept()
        await websocket.send_json({"type": "error", "error": "only mode=full is supported"})
        await websocket.close(code=4400)
        return
    if not origin_ok(websocket):
        await websocket.close(code=4403, reason="origin not allowed")
        return
    if not token_ok(websocket):
        await websocket.close(code=4401, reason="invalid token")
        return
    if sessions >= MAX_SESSIONS or _engine_lock.locked():
        await websocket.close(code=1013, reason="session limit reached")
        return
    _scheduler.begin_recording()
    sessions += 1
    # Never prime a new recording with the previous meeting's last sentence.
    _recent_context_tail = ""

    stereo = websocket.query_params.get("channels") == "2"
    dual = stereo and _dual_enabled()
    diarizer = SpeakerDiarizer(enable=SPEAKER_DIARIZATION, max_speakers=7 if dual else 8)
    log.info("[说话人] 分辨模式：%s", diarizer.mode)
    state = SessionState(epoch=journal.start_recording(), diarizer=diarizer)
    source = websocket.query_params.get("desktop_source")
    if source in ("system", "mic", "mix"):
        state.desktop_source = source
    _active_sessions[state.epoch] = state
    processor = None
    result_task = stop = flush_task = queue = None
    started = time.monotonic()
    report_at = started + 30.
    packets = audio_bytes = max_gap = max_wait = high_water = 0
    stage = "session_start"
    _diag(stage, session=state.epoch, stereo=stereo, dual=dual)
    trace = latency.LatencyTrace("engine", session=state.epoch, scheduler=_scheduler)
    web_stats = bool(trace) and not state.desktop_source and websocket.query_params.get("capture_stats") == "1"

    try:
        try:
            processor = (online_asr.DualProcessor if dual else AudioProcessor)(recognizer=engine)
        except ValueError as exc:
            await websocket.accept()
            await websocket.send_json({"type": "error", "error": str(exc)})
            await websocket.close(code=4400)
            return

        await websocket.accept()
        await websocket.send_json({
            "type": "config", "useAudioWorklet": True,
            "mode": "full", "independent_tracks": dual,
            **({"capture_stats": True} if web_stats else {}),
            "context": {"supported": False, "maxCharacters": 0, "backend": _asr_backend},
        })
        trace.start()
        processor.latency = trace
        trace.gauge("stereo", stereo)
        trace.gauge("dual", dual)
        trace.gauge("asr_step_ms", 480 if ASR_MODEL == xasr.ECO else 160)
        trace.gauge("speaker_enabled", diarizer.mode != "disabled")
        trace.gauge("speaker_onnx", diarizer.mode == "onnx-campplus")
        trace.gauge("mt_streamrevise", MT_STREAMREVISE)
        acceleration = os.getenv("MT_ACCELERATION")
        if acceleration in ("CPU", "Vulkan"):
            trace.gauge("mt_vulkan", acceleration == "Vulkan")
        stop = asyncio.Event()
        preprocessor = AudioPreprocessor(denoise=AUDIO_DENOISE, agc=AUDIO_AGC)
        if dual:
            local = AudioPreprocessor(denoise=AUDIO_DENOISE, agc=AUDIO_AGC)
        flush_task = asyncio.create_task(flusher(state, websocket, stop))
        results_generator = await processor.create_tasks()
        result_task = asyncio.create_task(_stream_results(websocket, results_generator, state))

        if isinstance(getattr(processor, "queue", None), asyncio.Queue):
            queue = processor.queue
        while True:
            stage = "input_timeout"
            receive = _browser_audio(websocket, trace) if web_stats else websocket.receive_bytes()
            message = await _capture_io(receive, result_task, flush_task, queue,
                                        DESKTOP_TIMEOUT if state.desktop_source else None)
            mic = b""
            if stereo and len(message) % 4:
                await websocket.close(code=1003, reason="incomplete stereo PCM")
                return
            if message:
                trace.add_audio("received", len(message) // (4 if stereo else 2))
                trace.gauge("denoise", AUDIO_DENOISE)
                trace.gauge("agc", AUDIO_AGC)
                packets += 1
                audio_bytes += len(message)
                if state.desktop_source:
                    now = time.monotonic()
                    max_gap = max(max_gap, int((now - (state.last_audio or started)) * 1000))
                    state.last_audio = now
                    # Sample only a few PCM values for the input indicator. Never alter transmitted audio.
                    sample = memoryview(message)[:min(len(message) & ~1, 1024)].cast("h")
                    if any(abs(x) > 100 for x in sample[::7]):
                        state.last_signal = state.last_audio
                if stereo:
                    pair = np.frombuffer(message, dtype="<i2").reshape(-1, 2)
                    if dual:
                        message = pair[:, 0].tobytes()
                        local.denoise, local.agc = AUDIO_DENOISE, AUDIO_AGC
                        with trace.span("preprocess_mic"):
                            mic = local.process_pcm_bytes(pair[:, 1].tobytes())
                    else:
                        combined = pair[:, 0].astype(np.int32) + pair[:, 1]
                        message = combined.clip(-32768, 32767).astype("<i2").tobytes()
                with trace.span("speaker_feed"):
                    diarizer.feed_pcm16_bytes(message)
                preprocessor.denoise = AUDIO_DENOISE
                preprocessor.agc = AUDIO_AGC
                with trace.span("preprocess_main"):
                    message = preprocessor.process_pcm_bytes(message)
            if not message:
                state.input_ended = True
                if state.revisions:
                    _clear_revisions(state)
                    state.dirty.set()
                if state.interim_work or state.interim:
                    _drop_interim(state)
                    state.dirty.set()
                if state.preview:
                    state.preview = None
                    state.preview_base = None
                    state.dirty.set()
            ingest = processor.process_audio((message, mic) if dual else message)
            stage = "queue_timeout"
            before = time.monotonic()
            with trace.span("enqueue"):
                try:
                    if queue is not None and not queue.full():
                        # OnlineProcessor.put cannot suspend while space remains.
                        await ingest
                    else:
                        await _capture_io(ingest, result_task, flush_task, queue, DESKTOP_TIMEOUT)
                finally:
                    now = time.monotonic()
                    max_wait = max(max_wait, int((now-before)*1000))
            if queue is not None:
                queued = queue.qsize()
                high_water = max(high_water, queued)
                state.congested = queued > 8
                trace.gauge("queue", queued)
                trace.gauge("congested", state.congested)
                trace.gauge("mt_inflight", len(state.inflight))
            if state.desktop_source and now >= report_at:
                _diag("progress", session=state.epoch, packets=packets, bytes=audio_bytes,
                      elapsed_ms=int((now-started)*1000), queue=high_water, rows=state.raw_line_count,
                      gap_ms=max_gap, wait_ms=max_wait, inflight=len(state.inflight))
                report_at = now + 30.
                max_wait = max_gap = high_water = 0
            if not message:
                break
        stage = "drain_timeout"
        await _drain_recognition(result_task, flush_task, queue)
        _require_publisher(flush_task)
        await _finish_translations(state)
        async with state.send_lock:
            _require_publisher(flush_task)
            if state.latest_payload:
                _update_frame(state, _refresh_frame(state))
            payload = state.latest_payload or {"lines": [], "journal_revision": _journal_revision}
            # The recorder can shut down as soon as it receives ready_to_stop.
            # Deliver a complete snapshot to passive viewers before acknowledging it.
            await _broadcast_watchers(payload)
            try:
                async with asyncio.timeout(DESKTOP_TIMEOUT):
                    await websocket.send_json(_public_frame(payload))
                incomplete = sum(1 for ln in payload["lines"] if ln.get("speaker") != -2
                                 and ln.get("text") and not ln.get("translation") and not ln.get("same_lang"))
                async with asyncio.timeout(DESKTOP_TIMEOUT):
                    await websocket.send_json({"type": "ready_to_stop", "untranslated": incomplete})
                _diag("drained", session=state.epoch, pending=incomplete)
            except (WebSocketDisconnect, StarletteWebSocketDisconnect, RuntimeError):
                pass
    except (asyncio.TimeoutError, _RecognitionStopped) as exc:
        stopped = isinstance(exc, _RecognitionStopped)
        _diag("stalled" if stopped else stage, session=state.epoch, packets=packets,
              queue=queue.qsize() if queue is not None else 0, wait_ms=max_wait, gap_ms=max_gap)
        log.warning("Audio input or recognition stalled, releasing session %s", state.epoch)
        try:
            reason = "recognition failed" if stopped else "audio stalled"
            await asyncio.wait_for(websocket.close(code=1011, reason=reason), 2)
        except (RuntimeError, OSError, asyncio.TimeoutError, WebSocketDisconnect, StarletteWebSocketDisconnect):
            pass
    except (WebSocketDisconnect, StarletteWebSocketDisconnect) as exc:
        _diag("socket_closed", error=exc, session=state.epoch, packets=packets)
        log.info("Client disconnected")
    except Exception as exc:
        _diag("server_error", error=exc, session=state.epoch)
        log.exception("WebSocket error: %s", exc)
    finally:
        try:
            _diag("session_exit", session=state.epoch, elapsed_ms=int((time.monotonic()-started)*1000),
                  rows=state.raw_line_count, packets=packets, bytes=audio_bytes, close_requested=state.input_ended)
            state.input_ended = True
            if stop:
                stop.set()
            producers = [task for task in (result_task, flush_task) if task]
            for task in producers:
                task.cancel()
            if producers:
                await asyncio.gather(*producers, return_exceptions=True)
            await _withdraw_previews(state.epoch)
            _active_sessions.pop(state.epoch, None)
            journal.end_recording()
            _cancel_debounce(state)
            _drop_interim(state)
            _clear_revisions(state)
            if state.early_task:
                state.early_task.cancel()
                await asyncio.gather(state.early_task, return_exceptions=True)
            if state.revision_tasks:
                await asyncio.gather(*state.revision_tasks, return_exceptions=True)
            for task in list(state.inflight):
                if not task.done():
                    task.cancel()
            if state.inflight:
                await asyncio.gather(*state.inflight, return_exceptions=True)
        finally:
            # Cancellation decisions must be queued before the last diagnostic flush.
            trace.close()
        try:
            if processor:
                await processor.cleanup()
        finally:
            sessions -= 1
            _recent_context_tail = ""


async def _stream_results(websocket, results_generator, state: SessionState):
    """Push X-ASR source changes immediately, translate sealed clauses in the background."""
    try:
        async for response in results_generator:
            # X-ASR owns immutable history rows. Constructing a legacy reader here
            # can import WhisperLiveKit and Torch after the microphone has opened.
            payload = response.to_dict()
            trace = latency.current()
            waiting = time.perf_counter()
            async with state.send_lock:
                trace.observe("frame_lock", (time.perf_counter() - waiting) * 1000)
                raw_lines = payload.get("lines") or []
                # A stream includes the current growing clause.
                # Count through the last speech line, leaving trailing silence out of the boundary.
                state.raw_line_count = len(raw_lines)
                while state.raw_line_count and raw_lines[state.raw_line_count - 1].get("speaker") == -2:
                    state.raw_line_count -= 1
                payload["lines"] = raw_lines[state.cleared_line_count:]
                with trace.span("frame_prepare"):
                    _prepare_frame(state, payload)
                if state.cleared_buffer:
                    if payload.get("buffer_transcription") == state.cleared_buffer:
                        payload["buffer_transcription"] = ""
                    else:
                        state.cleared_buffer = ""
                await _publish_frame(state, websocket, payload, from_asr=True)
        # Only the endpoint acknowledges the stop, after successful recognition.
    except (WebSocketDisconnect, StarletteWebSocketDisconnect) as exc:
        _diag("socket_closed", error=exc, session=state.epoch)
        return False
    except Exception as exc:
        _diag("result_error", error=exc, session=state.epoch, rows=state.raw_line_count)
        log.error("Result stream stopped (%s)", type(exc).__name__)
        return False
    return True


if __name__ == "__main__":
    _startup("routes")
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
