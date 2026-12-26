"""Locate and download a Hy-MT3 Q4_K_M GGUF from Hugging Face.

Portable: honours HF_ENDPOINT (mirrors), HF_HUB_OFFLINE, MODELS_DIR, and
supports both model tiers. Skips download if a matching file already exists.

Usage:
    python download_model.py                 # auto tier from hardware
    python download_model.py --model 1.8b
    python download_model.py --model 7b
"""
import argparse
import io
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from core import streamrevise
from core.hardware import detect
from core.net_speed import normalize_download_source, race_endpoints
from core.paths import hf_hub_cache_dir, hf_model_cached, hf_repo_dir_name, model_dir

HF_OFFICIAL = "https://huggingface.co"
HF_MIRROR = "https://hf-mirror.com"

REPOS = {
    "1.8b": streamrevise.MODEL_REPO,
    "7b": "tencent/Hy-MT3-7B-GGUF",
}
REFINE_REPOS = {
    "1.5b": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    "3b": "Qwen/Qwen2.5-3B-Instruct-GGUF",
}
MODELSCOPE_FILES: dict[str, tuple[str, str]] = {
    "1.8b": ("Tencent-Hunyuan/Hy-MT3-1.8B-GGUF", "Hy-MT3-1.8B-Q4_K_M.gguf"),
    "7b": ("Tencent-Hunyuan/Hy-MT3-7B-GGUF", "Hy-MT3-7B-Q4_K_M.gguf"),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    "3b": ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
}
MODELSCOPE_REPOS = {k: v[0] for k, v in MODELSCOPE_FILES.items()}
DEFAULT_GGUF_FILENAMES = {k: v[1] for k, v in MODELSCOPE_FILES.items()}
DEFAULT_GGUF_FILENAMES["1.8b"] = streamrevise.MODEL_FILE
SPEAKER_ONNX_FILENAME = "speaker-campplus.onnx"
SPEAKER_ONNX_CANDIDATES: tuple[tuple[str, str], ...] = (
    (
        "gh-proxy 镜像",
        "https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    ),
    (
        "ghproxy.net 镜像",
        "https://ghproxy.net/https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    ),
    (
        "GitHub 直链",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    ),
)
TARGET_TOKEN = "q4_k_m"
_MULTIPART_MIN_BYTES = 4 * 1024 * 1024
_CHUNK_SIZE = 4 * 1024 * 1024
_DEFAULT_WORKERS = 6


def _emit_progress(label: str, done_bytes: int, total_bytes: int | None, elapsed: float) -> None:
    done_mb = done_bytes / (1024 * 1024)
    speed = done_mb / max(elapsed, 0.1)
    if total_bytes and total_bytes > 0:
        total_mb = total_bytes / (1024 * 1024)
        pct = min(100.0, done_bytes * 100.0 / total_bytes)
        print(
            f"[下载进度] {label}: {done_mb:.1f} / {total_mb:.1f} MB ({pct:.0f}%) · {speed:.2f} MB/s",
            flush=True,
        )
    else:
        print(f"[下载进度] {label}: 已下载 {done_mb:.1f} MB · {speed:.2f} MB/s", flush=True)


def make_progress_tqdm_class(label: str, *, interval_sec: float = 2.0):
    """构造将 tqdm \\r 进度条转为按行 flush 输出的监控类，防止 GUI 管道缓冲卡死。"""
    try:
        from tqdm.std import tqdm as _BaseTqdm  # type: ignore[import-not-found]
    except Exception:
        return None

    class _LineProgressTqdm(_BaseTqdm):  # type: ignore[misc,valid-type]
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("file", io.StringIO())
            super().__init__(*args, **kwargs)
            self._p_t0 = time.monotonic()
            self._p_last = 0.0
            self._p_label = str(getattr(self, "desc", "") or label)

        def update(self, n=1):
            res = super().update(n)
            now = time.monotonic()
            total = getattr(self, "total", None)
            done = int(getattr(self, "n", 0) or 0)
            if (now - self._p_last) >= interval_sec or (total and done >= total):
                self._p_last = now
                _emit_progress(self._p_label, done, int(total) if total else None, now - self._p_t0)
            return res

        def close(self):
            total = getattr(self, "total", None)
            done = int(getattr(self, "n", 0) or 0)
            if done > 0 and (not total or done >= total):
                _emit_progress(self._p_label, done, int(total) if total else None, time.monotonic() - self._p_t0)
            super().close()

    return _LineProgressTqdm


def _save_part_state(state_file: Path, total: int, chunk_size: int, done_indices: set[int]) -> None:
    import json

    tmp = state_file.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"total": total, "chunk_size": chunk_size, "done": sorted(done_indices)}),
        encoding="utf-8",
    )
    tmp.replace(state_file)


def _load_part_state(state_file: Path, total: int, chunk_size: int) -> set[int] | None:
    import json

    if not state_file.is_file():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        if int(data.get("total", -1)) == total and int(data.get("chunk_size", -1)) == chunk_size:
            return {int(x) for x in data.get("done", [])}
    except Exception:
        pass
    return None


class _RangeMismatch(Exception):
    """The download source did not return the requested byte range."""


def _content_range(header: str) -> tuple[int, int, int] | None:
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", header.strip(), re.IGNORECASE)
    if match:
        start, end, total = map(int, match.groups())
        if 0 <= start <= end < total:
            return start, end, total
    return None


def _run_range_workers(
    *,
    label: str,
    origin_url: str,
    cdn_url: str,
    part: Path,
    state_file: Path,
    filename: str,
    total: int,
    chunk_size: int,
    ranges: list[tuple[int, int, int]],
    done_indices: set[int],
    initial_bytes: int,
    workers: int,
    timeout: int,
    interval_sec: float,
    t0: float,
) -> bool:
    import concurrent.futures
    import threading

    if not ranges:
        return True

    part.parent.mkdir(parents=True, exist_ok=True)
    with open(part, "r+b" if part.exists() else "w+b") as fh:
        if part.stat().st_size != total:
            fh.truncate(total)

        file_lock = threading.Lock()
        prog_lock = threading.Lock()
        url_lock = threading.Lock()
        active_url = [cdn_url]
        transferred = [0]
        last_emit = [0.0]

        def add_bytes(n: int) -> None:
            now = time.monotonic()
            with prog_lock:
                transferred[0] += n
                if (now - last_emit[0]) >= interval_sec:
                    last_emit[0] = now
                    _emit_progress(filename, initial_bytes + transferred[0], total, now - t0)

        def fetch_one(idx: int, start: int, end: int) -> None:
            expected = end - start + 1
            for attempt in range(3):
                with url_lock:
                    target_url = active_url[0]
                buf = bytearray()
                try:
                    req = urllib.request.Request(
                        target_url,
                        headers={
                            "User-Agent": "RealtimeSubtitle-Downloader/1.0",
                            "Range": f"bytes={start}-{end}",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        interval = _content_range(resp.headers.get("Content-Range", ""))
                        if getattr(resp, "status", 0) != 206 or interval != (start, end, total):
                            raise _RangeMismatch(f"unexpected response for bytes {start}-{end}/{total}")
                        while len(buf) < expected:
                            piece = resp.read(min(256 * 1024, expected - len(buf)))
                            if not piece:
                                break
                            buf.extend(piece)
                            add_bytes(len(piece))
                    if len(buf) != expected:
                        raise OSError(f"incomplete chunk {idx}: {len(buf)}/{expected}")
                    with file_lock:
                        fh.seek(start)
                        fh.write(buf)
                        if idx >= 0:
                            done_indices.add(idx)
                            if len(done_indices) % 4 == 0:
                                fh.flush()
                                _save_part_state(state_file, total, chunk_size, done_indices)
                    return
                except (urllib.error.URLError, OSError, TimeoutError, ValueError):
                    if buf:
                        with prog_lock:
                            transferred[0] = max(0, transferred[0] - len(buf))
                    if attempt == 2:
                        raise
                    # CDN 签名过期时重回原址刷新解析链接
                    try:
                        refresh_req = urllib.request.Request(
                            origin_url,
                            headers={"User-Agent": "RealtimeSubtitle-Downloader/1.0", "Range": "bytes=0-0"},
                        )
                        with urllib.request.urlopen(refresh_req, timeout=timeout) as rr:
                            new_url = getattr(rr, "geturl", lambda: origin_url)()
                            with url_lock:
                                active_url[0] = new_url
                    except Exception:
                        pass
                    time.sleep(0.5 * (attempt + 1))

        max_w = max(1, min(workers, len(ranges)))
        print(f"[*] {label} 启用 {max_w} 线程并发分片下载 {filename}...", flush=True)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
                futs = [pool.submit(fetch_one, idx, s, e) for idx, s, e in ranges]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
            fh.flush()
            with file_lock:
                _save_part_state(state_file, total, chunk_size, done_indices)
            _emit_progress(filename, total, total, time.monotonic() - t0)
            return True
        except _RangeMismatch:
            raise
        except Exception as exc:
            fh.flush()
            with file_lock:
                _save_part_state(state_file, total, chunk_size, done_indices)
            print(f"[提示] {label}并发下载未完成（{exc}），保留断点并切换通道...", flush=True)
            return False


def download_from_url(
    label: str,
    url: str,
    out_dir: Path,
    filename: str,
    *,
    timeout: int = 30,
    interval_sec: float = 2.0,
    workers: int = _DEFAULT_WORKERS,
) -> Path | None:
    """直链断点续传下载 GGUF 模型（大文件且支持 Range 时自动开启多线程并发）并按行输出进度。"""
    try:
        return _download_from_url(label, url, out_dir, filename, timeout, interval_sec, workers)
    except _RangeMismatch:
        print(f"[提示] {label}未返回请求的分片，改用完整下载...", flush=True)
        try:
            return _download_from_url(label, url, out_dir, filename, timeout, interval_sec, 1, restart=True)
        except _RangeMismatch:
            return None


def _download_from_url(
    label: str, url: str, out_dir: Path, filename: str,
    timeout: int, interval_sec: float, workers: int, *, restart: bool = False,
) -> Path | None:
    dest = out_dir / filename
    part = out_dir / f"{filename}.part"
    state_file = out_dir / f"{filename}.part.json"
    print(f"[*] 尝试{label}直链下载：{url}", flush=True)

    # 若存在上次多线程断点元数据，直接并发补全剩余分片
    if not restart and part.is_file() and state_file.is_file():
        try:
            probe_req = urllib.request.Request(
                url,
                headers={"User-Agent": "RealtimeSubtitle-Downloader/1.0", "Range": "bytes=0-0"},
            )
            with urllib.request.urlopen(probe_req, timeout=timeout) as pr:
                interval = _content_range(pr.headers.get("Content-Range", ""))
                if getattr(pr, "status", 0) != 206 or not interval or interval[:2] != (0, 0):
                    raise _RangeMismatch("unexpected response for range probe")
                cdn_url = getattr(pr, "geturl", lambda: url)()
            total = interval[2]
            done_set = _load_part_state(state_file, total, _CHUNK_SIZE)
            if done_set is not None and part.stat().st_size == total:
                ranges = [
                    (idx, start, min(total - 1, start + _CHUNK_SIZE - 1))
                    for idx, start in enumerate(range(0, total, _CHUNK_SIZE))
                    if idx not in done_set
                ]
                completed_bytes = total - sum(end - start + 1 for _, start, end in ranges)
                if _run_range_workers(
                    label=label,
                    origin_url=url,
                    cdn_url=cdn_url,
                    part=part,
                    state_file=state_file,
                    filename=filename,
                    total=total,
                    chunk_size=_CHUNK_SIZE,
                    ranges=ranges,
                    done_indices=done_set,
                    initial_bytes=completed_bytes,
                    workers=workers,
                    timeout=timeout,
                    interval_sec=interval_sec,
                    t0=time.monotonic(),
                ) and part.stat().st_size == total:
                    part.replace(dest)
                    state_file.unlink(missing_ok=True)
                    return dest
                return None
        except (urllib.error.URLError, OSError, TimeoutError, ValueError):
            pass

    existing = part.stat().st_size if not restart and part.is_file() and not state_file.is_file() else 0
    headers = {"User-Agent": "RealtimeSubtitle-Downloader/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status == 200:
                existing = 0
                mode = "wb"
                content_len = resp.headers.get("Content-Length")
                total = int(content_len) if content_len and content_len.isdigit() else None
            elif status == 206:
                interval = _content_range(resp.headers.get("Content-Range", ""))
                if not existing or not interval or interval[0] != existing or interval[1] != interval[2] - 1:
                    raise _RangeMismatch("unexpected response for resumed download")
                mode = "ab"
                total = interval[2]
            else:
                return None

            accept_ranges = str(resp.headers.get("Accept-Ranges", "")).strip().lower()
            cdn_url = getattr(resp, "geturl", lambda: url)()
            t0 = time.monotonic()
            out_dir.mkdir(parents=True, exist_ok=True)

            # 首次大文件直连且服务端支持 Range：用当前连接读取首块，随后并发拉取剩余分片
            if (
                existing == 0
                and workers > 1
                and total is not None
                and total >= _MULTIPART_MIN_BYTES
                and accept_ranges == "bytes"
            ):
                first_end = min(total - 1, _CHUNK_SIZE - 1)
                first_expected = first_end + 1
                got_first = bytearray()
                last_emit = 0.0
                while len(got_first) < first_expected:
                    chunk = resp.read(min(256 * 1024, first_expected - len(got_first)))
                    if not chunk:
                        break
                    got_first.extend(chunk)
                    now = time.monotonic()
                    if (now - last_emit) >= interval_sec:
                        last_emit = now
                        _emit_progress(filename, len(got_first), total, now - t0)
                if len(got_first) == first_expected:
                    with open(part, "wb") as fh:
                        fh.write(got_first)
                    done_set = {0}
                    _save_part_state(state_file, total, _CHUNK_SIZE, done_set)
                    ranges = []
                    idx = 1
                    for start in range(_CHUNK_SIZE, total, _CHUNK_SIZE):
                        end = min(total - 1, start + _CHUNK_SIZE - 1)
                        ranges.append((idx, start, end))
                        idx += 1
                    if _run_range_workers(
                        label=label,
                        origin_url=url,
                        cdn_url=cdn_url,
                        part=part,
                        state_file=state_file,
                        filename=filename,
                        total=total,
                        chunk_size=_CHUNK_SIZE,
                        ranges=ranges,
                        done_indices=done_set,
                        initial_bytes=first_expected,
                        workers=workers,
                        timeout=timeout,
                        interval_sec=interval_sec,
                        t0=t0,
                    ):
                        if part.stat().st_size == total:
                            part.replace(dest)
                            state_file.unlink(missing_ok=True)
                            return dest
                    return None

            done = existing
            last_emit = 0.0
            if mode == "wb":
                state_file.unlink(missing_ok=True)
            with open(part, mode) as fh:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    if (now - last_emit) >= interval_sec:
                        last_emit = now
                        _emit_progress(filename, done, total, now - t0)
            _emit_progress(filename, done, total, time.monotonic() - t0)
        if part.is_file() and part.stat().st_size > 0 and (total is None or part.stat().st_size == total):
            part.replace(dest)
            state_file.unlink(missing_ok=True)
            return dest
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        print(f"[提示] {label}通道未完成（{exc}），自动切换备用通道...", flush=True)
    return None


def download_from_modelscope(
    repo: str,
    filename: str,
    out_dir: Path,
    *,
    timeout: int = 30,
    interval_sec: float = 2.0,
) -> Path | None:
    """通过魔搭社区 (ModelScope) 直链断点下载 GGUF 模型并实时输出进度。"""
    url = f"https://modelscope.cn/models/{repo}/resolve/master/{filename}"
    return download_from_url("魔搭 ModelScope", url, out_dir, filename, timeout=timeout, interval_sec=interval_sec)


def resolve_tier(arg: str) -> str:
    if arg != "auto":
        return arg
    try:
        rec = detect().recommend()
        return rec["tier"]
    except Exception:
        return "1.8b"


def _list_repo_gguf_files(repo: str, source: str, *, hf_api_cls) -> tuple[list[str], str]:
    """在官方与镜像元信息接口间选择最快可达的一侧列出仓库中的 GGUF 文件。"""
    if source == "mirror":
        endpoints = [HF_MIRROR, HF_OFFICIAL]
    elif source == "official":
        endpoints = [HF_OFFICIAL, HF_MIRROR]
    else:
        raced = race_endpoints(
            [
                ("HF-Mirror", f"{HF_MIRROR}/api/models/{repo}"),
                ("HuggingFace 官方", f"{HF_OFFICIAL}/api/models/{repo}"),
            ],
            mode="auto",
            probe_throughput=False,
            timeout=3.0,
        )
        endpoints = [HF_MIRROR if r.url.startswith(HF_MIRROR) else HF_OFFICIAL for r in raced]

    last_exc: Exception | None = None
    for ep in endpoints:
        try:
            api = hf_api_cls(endpoint=ep)
            files = api.list_repo_files(repo, repo_type="model")
            return list(files), ep
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"无法连接 HuggingFace / 镜像列出文件（{last_exc}）")


def _infer_modelscope_key(repo: str, tier: str = "", refine_tier: str = "") -> str:
    if refine_tier in MODELSCOPE_FILES:
        return refine_tier
    if tier in MODELSCOPE_FILES:
        return tier
    low = (repo or "").lower()
    for candidate_key in ("1.8b", "7b", "1.5b", "3b"):
        if candidate_key in low:
            return candidate_key
    return ""


def _select_download_routes(
    repo: str,
    filename: str,
    source: str,
    *,
    tier: str = "",
    refine_tier: str = "",
) -> list[tuple[str, str]]:
    """对当前机器并发测速所有可用下载路径，返回按真实速度由快到慢排列的通道列表。"""
    is_sr = repo == streamrevise.MODEL_REPO
    ref = streamrevise.MODEL_REVISION if is_sr else "main"
    candidates: list[tuple[str, str]] = [
        ("HuggingFace 官方", f"{HF_OFFICIAL}/{repo}/resolve/{ref}/{filename}"),
        ("HF-Mirror 国内镜像", f"{HF_MIRROR}/{repo}/resolve/{ref}/{filename}"),
    ]
    # The legacy ModelScope 1.8B file is a different model.
    ms_key = "" if is_sr else _infer_modelscope_key(repo, tier=tier, refine_tier=refine_tier)
    if ms_key and ms_key in MODELSCOPE_FILES:
        ms_repo, ms_name = MODELSCOPE_FILES[ms_key]
        candidates.append(("魔搭 ModelScope", f"https://www.modelscope.cn/models/{ms_repo}/resolve/master/{ms_name}"))

    norm = normalize_download_source(source)
    if norm == "auto":
        raced = race_endpoints(candidates, mode="auto", probe_throughput=True, timeout=7.0, log=print)
        return [(r.name, r.url) for r in raced]
    if norm == "mirror":
        order = ("魔搭 ModelScope", "HF-Mirror 国内镜像", "HuggingFace 官方")
    else:
        order = ("HuggingFace 官方", "HF-Mirror 国内镜像", "魔搭 ModelScope")
    by_name = {n: u for n, u in candidates}
    return [(n, by_name[n]) for n in order if n in by_name]


def download_speaker_model(out: Path, source: str, *, force: bool = False) -> Path | None:
    """按国内外最快通道下载轻量中英双语声纹模型 speaker-campplus.onnx（约 27MB）。"""
    dest = out / SPEAKER_ONNX_FILENAME
    if dest.is_file() and dest.stat().st_size > 1024 * 1024 and not force:
        print(f"[*] Speaker ONNX already present: {dest.name} -- skip download.", flush=True)
        return dest

    norm = normalize_download_source(source)
    if norm == "auto":
        raced = race_endpoints(SPEAKER_ONNX_CANDIDATES, mode="auto", probe_throughput=True, timeout=6.0, log=print)
        ordered = [(r.name, r.url) for r in raced]
    elif norm == "official":
        ordered = [c for c in SPEAKER_ONNX_CANDIDATES if "GitHub" in c[0]] + [
            c for c in SPEAKER_ONNX_CANDIDATES if "GitHub" not in c[0]
        ]
    else:
        ordered = list(SPEAKER_ONNX_CANDIDATES)

    for label, route_url in ordered:
        got = download_from_url(label, route_url, out, SPEAKER_ONNX_FILENAME, timeout=20, workers=6)
        if got is not None:
            print(f"[OK] Downloaded speaker ONNX to: {got}", flush=True)
            return got
    return None


def download_asr_model(asr_model: str, source: str, *, force: bool = False) -> Path | None:
    """用 6 线程 HTTP Range 直链并发下载 faster-whisper ASR 模型到 HF 标准缓存结构，失败回退 snapshot_download。"""
    hub_dir = hf_hub_cache_dir()
    if hf_model_cached(asr_model, cache_dir=hub_dir) and not force:
        print(f"[*] ASR model already present: {asr_model} -- skip download.", flush=True)
        return hub_dir / hf_repo_dir_name(asr_model)

    dir_name = hf_repo_dir_name(asr_model)
    if dir_name.startswith("models--"):
        parts = dir_name[len("models--"):].split("--", 1)
        repo_id = f"{parts[0]}/{parts[1]}" if len(parts) == 2 else f"Systran/faster-whisper-{asr_model}"
    else:
        repo_id = f"Systran/faster-whisper-{asr_model}"

    candidates: list[tuple[str, str]] = [
        ("魔搭 ModelScope", f"https://www.modelscope.cn/models/{repo_id}/resolve/master/model.bin"),
        ("HF-Mirror 国内镜像", f"{HF_MIRROR}/{repo_id}/resolve/main/model.bin"),
        ("HuggingFace 官方", f"{HF_OFFICIAL}/{repo_id}/resolve/main/model.bin"),
    ]
    norm = normalize_download_source(source)
    if norm == "auto":
        raced = race_endpoints(candidates, mode="auto", probe_throughput=True, timeout=7.0, log=print)
        ordered = [(r.name, r.url) for r in raced]
    elif norm == "mirror":
        ordered = candidates
    else:
        ordered = [candidates[2], candidates[1], candidates[0]]

    repo_root = hub_dir / dir_name
    snap_dir = repo_root / "snapshots" / "main"
    refs_dir = repo_root / "refs"
    required_files = ("config.json", "tokenizer.json", "model.bin")
    optional_files = ("vocabulary.txt", "vocabulary.json", "preprocessor_config.json")

    for label, bin_url in ordered:
        base_url = bin_url.rsplit("/model.bin", 1)[0]
        snap_dir.mkdir(parents=True, exist_ok=True)
        refs_dir.mkdir(parents=True, exist_ok=True)
        ok_req = True
        for fname in required_files:
            if (snap_dir / fname).is_file() and (snap_dir / fname).stat().st_size > 0 and not force:
                continue
            got = download_from_url(label, f"{base_url}/{fname}", snap_dir, fname, timeout=25, workers=6)
            if got is None:
                ok_req = False
                break
        if not ok_req:
            continue
        for opt in optional_files:
            if (snap_dir / opt).is_file() and (snap_dir / opt).stat().st_size > 0 and not force:
                continue
            download_from_url(label, f"{base_url}/{opt}", snap_dir, opt, timeout=10, workers=2)
        (refs_dir / "main").write_text("main", encoding="utf-8")
        if hf_model_cached(asr_model, cache_dir=hub_dir):
            print(f"[OK] ASR model downloaded to: {snap_dir}", flush=True)
            return snap_dir

    # 直链全部未成功时，回退 huggingface_hub snapshot_download
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return None
    tqdm_cls = make_progress_tqdm_class(asr_model)
    for ep in ([HF_OFFICIAL, HF_MIRROR] if norm == "official" else [HF_MIRROR, HF_OFFICIAL]):
        try:
            print(f"[*] 回退至 {ep} snapshot_download 下载 {repo_id}...", flush=True)
            kw: dict = {"repo_id": repo_id, "cache_dir": str(hub_dir), "endpoint": ep}
            if tqdm_cls is not None:
                kw["tqdm_class"] = tqdm_cls
            try:
                p = Path(snapshot_download(**kw))
            except TypeError:
                kw.pop("tqdm_class", None)
                p = Path(snapshot_download(**kw))
            if hf_model_cached(asr_model, cache_dir=hub_dir):
                return p
        except Exception as exc:
            print(f"[提示] {ep} snapshot_download 失败（{exc}）...", flush=True)
    return None


def download_streamrevise(out: Path, source: str, *, force: bool = False) -> Path:
    """Validate the pinned weights before publishing the GGUF filename."""
    dest = out / streamrevise.MODEL_FILE
    if not force and streamrevise.verify_model(dest):
        print(f"[*] StreamRevise 已验证 {dest.name}", flush=True)
        return dest
    print(f"[*] Selected: {dest.name}", flush=True)
    routes = _select_download_routes(streamrevise.MODEL_REPO, dest.name, source, tier="1.8b")
    for label, url in routes:
        candidate = download_from_url(label, url, out, dest.name + ".download")
        if candidate is None:
            continue
        if not streamrevise.verify_model(candidate):
            print(f"[提示] {label} 返回的 StreamRevise 文件未通过大小或 SHA-256 校验。", flush=True)
            continue
        candidate.replace(dest)
        print(f"[OK] StreamRevise 已下载并验证 {dest}", flush=True)
        return dest
    raise SystemExit("StreamRevise 下载失败或 SHA-256 校验失败，请检查网络和可用磁盘空间。")


def main():
    ap = argparse.ArgumentParser(description="Download Hy-MT3 / Qwen2.5 GGUF, ASR or speaker ONNX model")
    ap.add_argument("--model", choices=["auto", "1.8b", "7b"], default="auto")
    ap.add_argument("--refine", choices=["1.5b", "3b"], default="",
                    help="download built-in Qwen2.5 GGUF refine model instead of MT model")
    ap.add_argument("--asr", default="", choices=["x-asr-160", "x-asr-480"],
                    help="download X-ASR bilingual streaming INT8 model")
    ap.add_argument("--speaker", action="store_true",
                    help="download lightweight 3D-Speaker CAMP++ ONNX model (~27MB)")
    ap.add_argument("--source", choices=["auto", "mirror", "official"],
                    default=os.environ.get("DOWNLOAD_SOURCE", "auto"),
                    help="auto (speed race domestic+overseas), mirror, or official")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()

    out = model_dir()
    out.mkdir(parents=True, exist_ok=True)
    source = normalize_download_source(args.source)
    if args.speaker:
        print(f"[*] Target: speaker ONNX\n[*] Source mode: {source}\n[*] Output: {out}", flush=True)
        got = download_speaker_model(out, source, force=args.force)
        if got is None:
            raise SystemExit("Abort: speaker ONNX download failed.")
        return
    if args.asr:
        print(f"[*] Target ASR: {args.asr}\n[*] Source mode: {source}", flush=True)
        from core import xasr
        got = xasr.ensure(model_dir(), args.asr)
        if got is None:
            raise SystemExit(f"Abort: ASR model {args.asr} download failed.")
        return

    tier = args.refine or resolve_tier(args.model)
    if tier == "1.8b":
        download_streamrevise(out, source, force=args.force)
        return

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        raise SystemExit("huggingface_hub missing. Run: python -m pip install huggingface_hub")

    if args.refine:
        repo = REFINE_REPOS[tier]
        key = f"qwen2.5-{tier}"
    else:
        repo = REPOS[tier]
        key = tier
    print(f"[*] Tier: {tier}\n[*] Repo: {repo}\n[*] Source mode: {source}\n[*] Output: {out}", flush=True)

    existing = [p for p in out.glob("*.gguf") if key in p.name.lower()]
    if existing and not args.force:
        print(f"[*] GGUF already present: {existing[0].name} -- skip download.", flush=True)
        return

    try:
        files, meta_ep = _list_repo_gguf_files(repo, source, hf_api_cls=HfApi)
        candidates = [f for f in files if f.lower().endswith(".gguf") and TARGET_TOKEN in f.lower()]
        if not candidates:
            print("[!] No Q4_K_M gguf found. Available gguf files:", flush=True)
            for f in files:
                if f.lower().endswith(".gguf"):
                    print("    ", f, flush=True)
            raise SystemExit("Abort: no matching quant file.")
        filename = candidates[0]
        print(f"[*] Selected: {filename} (metadata via {meta_ep})", flush=True)
    except Exception as exc:
        if tier in DEFAULT_GGUF_FILENAMES:
            filename = DEFAULT_GGUF_FILENAMES[tier]
            print(f"[提示] HF 元信息查询受限（{exc}），改用预设文件名尝试魔搭/直链：{filename}", flush=True)
        else:
            print(f"[!] {exc}", flush=True)
            raise SystemExit(2)

    routes = _select_download_routes(repo, filename, source, tier=tier, refine_tier=args.refine)
    tqdm_cls = make_progress_tqdm_class(filename)
    lock_file = out / ".cache" / "huggingface" / "download" / f"{filename}.lock"
    if lock_file.is_file():
        print(f"[等待] 检测到同模型下载锁 ({lock_file.name})，若前序任务正在收尾将自动继续...", flush=True)

    for label, route_url in routes:
        target_name = DEFAULT_GGUF_FILENAMES.get(tier, filename) if "modelscope.cn" in route_url else filename
        # 优先使用 6 线程 HTTP Range 并发断点直连（绕过 hf_xet 单并发限速与 HF-Mirror 308 回跳问题）
        got = download_from_url(label, route_url, out, target_name)
        if got is not None:
            print(f"[OK] Downloaded to: {got}", flush=True)
            return
        if "modelscope.cn" in route_url:
            continue

        ep = HF_MIRROR if route_url.startswith(HF_MIRROR) else HF_OFFICIAL
        dl_kwargs = {
            "repo_id": repo,
            "filename": filename,
            "repo_type": "model",
            "local_dir": str(out),
            "endpoint": ep,
        }
        if tqdm_cls is not None:
            dl_kwargs["tqdm_class"] = tqdm_cls
        try:
            print(f"[*] 回退至 {label} ({ep}) hf_hub_download 下载 {filename}...", flush=True)
            local = hf_hub_download(**dl_kwargs)
            print(f"[OK] Downloaded to: {local}", flush=True)
            return
        except TypeError:
            dl_kwargs.pop("tqdm_class", None)
            try:
                local = hf_hub_download(**dl_kwargs)
                print(f"[OK] Downloaded to: {local}", flush=True)
                return
            except Exception as exc:
                print(f"[提示] {label} hf_hub_download 失败（{exc}），尝试下一通道...", flush=True)
        except Exception as exc:
            print(f"[提示] {label} 下载失败（{exc}），尝试下一通道...", flush=True)

    raise SystemExit("Abort: all download routes failed.")


if __name__ == "__main__":
    main()
