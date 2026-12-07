"""国内外下载通道并发测速与自动择优工具。

在配置阶段与模型下载前，对海外官方源与国内镜像源执行轻量并发探针
（延迟探针或 512KB Range 真实吞吐探针），按实测最快通道自动排序，
兼顾中国大陆无代理环境、代理环境与海外主机，不把单一通道写死。
"""
from __future__ import annotations

import concurrent.futures
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Sequence

LogFn = Callable[[str], None]
_USER_AGENT = "RealtimeSubtitle-SpeedProbe/1.0"


@dataclass(frozen=True)
class ProbeResult:
    name: str
    url: str
    ok: bool
    latency_ms: float
    bytes_per_sec: float = 0.0
    error: str = ""


def normalize_download_source(value: str | bool | None) -> str:
    """将配置值规范为 'auto' | 'mirror' | 'official'。"""
    if isinstance(value, bool):
        return "mirror" if value else "official"
    raw = str(value or "auto").strip().lower()
    if raw in ("mirror", "cn", "china", "domestic", "true", "1"):
        return "mirror"
    if raw in ("official", "global", "overseas", "direct", "false", "0"):
        return "official"
    return "auto"


def probe_url(
    name: str,
    url: str,
    *,
    probe_throughput: bool = False,
    sample_bytes: int = 512 * 1024,
    timeout: float = 3.5,
) -> ProbeResult:
    """对单个 URL 执行轻量延迟或 Range 真实吞吐测速（永不抛异常）。"""
    t0 = time.monotonic()
    try:
        headers = {"User-Agent": _USER_AGENT}
        if probe_throughput:
            headers["Range"] = f"bytes=0-{max(1024, int(sample_bytes)) - 1}"
            req = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status not in (200, 206):
                    return ProbeResult(name, url, False, (time.monotonic() - t0) * 1000.0, 0.0, f"HTTP {status}")
                got = 0
                limit = max(1024, int(sample_bytes))
                while got < limit:
                    chunk = resp.read(min(65536, limit - got))
                    if not chunk:
                        break
                    got += len(chunk)
                elapsed = max(0.001, time.monotonic() - t0)
                bps = got / elapsed if got > 0 else 0.0
                return ProbeResult(name, url, got > 0, elapsed * 1000.0, bps)
        else:
            req = urllib.request.Request(url, headers=headers, method="HEAD")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", 200)
                    elapsed = max(0.001, time.monotonic() - t0)
                    return ProbeResult(name, url, 200 <= status < 400, elapsed * 1000.0)
            except urllib.error.HTTPError as exc:
                # 部分镜像或对象存储禁止 HEAD (405)，改用极小 Range GET 验证
                if exc.code in (403, 405):
                    req_get = urllib.request.Request(
                        url, headers={**headers, "Range": "bytes=0-63"}, method="GET"
                    )
                    with urllib.request.urlopen(req_get, timeout=timeout) as resp:
                        _ = resp.read(64)
                        elapsed = max(0.001, time.monotonic() - t0)
                        status = getattr(resp, "status", 200)
                        return ProbeResult(name, url, 200 <= status < 400, elapsed * 1000.0)
                return ProbeResult(name, url, False, (time.monotonic() - t0) * 1000.0, 0.0, f"HTTP {exc.code}")
    except Exception as exc:
        return ProbeResult(name, url, False, (time.monotonic() - t0) * 1000.0, 0.0, str(exc))


def race_endpoints(
    candidates: Sequence[tuple[str, str]],
    *,
    mode: str = "auto",
    probe_throughput: bool = False,
    sample_bytes: int = 512 * 1024,
    timeout: float = 3.5,
    log: LogFn | None = None,
) -> list[ProbeResult]:
    """并发探针竞速并返回按实测最优顺序排列的结果列表。"""
    if not candidates:
        return []
    norm = normalize_download_source(mode)
    if norm != "auto" or len(candidates) == 1:
        return [ProbeResult(name, url, True, 0.0) for name, url in candidates]

    results: list[ProbeResult] = []
    workers = min(len(candidates), 6)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(
                probe_url,
                name,
                url,
                probe_throughput=probe_throughput,
                sample_bytes=sample_bytes,
                timeout=timeout,
            )
            for name, url in candidates
        ]
        for fut in futs:
            try:
                results.append(fut.result(timeout=timeout + 1.5))
            except Exception as exc:
                results.append(ProbeResult("unknown", "", False, timeout * 1000.0, 0.0, str(exc)))

    ok_items = [r for r in results if r.ok]
    bad_items = [r for r in results if not r.ok]
    if probe_throughput:
        ok_items.sort(key=lambda r: (-r.bytes_per_sec, r.latency_ms))
    else:
        ok_items.sort(key=lambda r: r.latency_ms)
    ordered = [*ok_items, *bad_items]

    if log and ok_items:
        parts = []
        for r in ok_items:
            if probe_throughput and r.bytes_per_sec > 0:
                parts.append(f"{r.name} ({r.bytes_per_sec / (1024 * 1024):.2f} MB/s)")
            else:
                parts.append(f"{r.name} ({r.latency_ms:.0f} ms)")
        log(f"[测速] 已选最快通道：{' > '.join(parts)}")
    return ordered


def select_fastest_urls(
    candidates: Sequence[tuple[str, str]],
    *,
    mode: str = "auto",
    probe_throughput: bool = False,
    sample_bytes: int = 512 * 1024,
    timeout: float = 3.5,
    log: LogFn | None = None,
) -> list[str]:
    """按给定候选与模式返回按最快排序后的 URL 列表。"""
    norm = normalize_download_source(mode)
    if norm == "official":
        ordered = sorted(
            candidates,
            key=lambda item: (0 if any(k in item[1].lower() for k in ("pypi.org", "pytorch.org", "python.org", "huggingface.co", "github.com", "gyan.dev")) else 1),
        )
        return [u for _, u in ordered]
    if norm == "mirror":
        ordered = sorted(
            candidates,
            key=lambda item: (0 if any(k in item[1].lower() for k in ("tuna.tsinghua", "aliyun", "sjtu.edu.cn", "huaweicloud", "hf-mirror", "modelscope")) else 1),
        )
        return [u for _, u in ordered]
    raced = race_endpoints(
        candidates,
        mode="auto",
        probe_throughput=probe_throughput,
        sample_bytes=sample_bytes,
        timeout=timeout,
        log=log,
    )
    return [r.url for r in raced if r.url]
