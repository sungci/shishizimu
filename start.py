"""Cross-platform one-command launcher for the realtime subtitle app.

Replaces 02_llama_server.bat + 03_server.bat. Starts llama-server (MT engine)
and the subtitle service, waits for both health endpoints, then streams logs.
Ctrl-C stops both children gracefully. No hardcoded paths.

Usage:
    python start.py                       # auto-detect model + hardware
    python start.py --tier 7b             # force quality tier
    python start.py --no-mt               # only subtitle service (external MT)
    python start.py --llama-server PATH   # explicit engine binary
"""
import time

_LAUNCH_TIME = time.monotonic()

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable, Sequence

from core.asr_runtime import (
    WHISPER_MODEL_SHA256, default_whisper_cache_dir, sha256_matches,
)
from core import streamrevise, xasr
from core.paths import model_dir
from core.env import load_env
from core.hardware import detect, describe
from core.paths import (
    APP_DIR, find_gguf, find_llama_server, find_refine_gguf,
    hf_hub_cache_dir as hf_hub_cache_dir,  # Public compatibility import.
    hf_model_cached, hf_repo_dir_name, install_hint, is_windows, prepend_bin_to_path,
)

MT_PORT = 8080
REFINE_PORT = 8081
SUB_PORT = 8000

ASR_FIRST_DOWNLOAD_HINT = (
    "[提示] X-ASR 单个档位约 134 MB，校验通过后使用本地缓存。"
    "下载时可按 Ctrl+C 取消。"
)
# 阶段感知心跳文案（体验优化）。
# 实测：模型已缓存时，03_server.py 从打印 "SimulStreaming will use ..."（约 8s）
# 到 "Application startup complete"（约 17s）之间存在约 9 秒**完全静默**期
# （加载模型 + warmup），用户极易误判为卡死而按 Ctrl+C。因此心跳必须在整个
# wait_health 期间运行（而非仅首次下载时），且文案要随阶段变化说明"正在做什么"。
STAGE_START = "start"          # 未捕获到阶段标志前的默认阶段
STAGE_LOADING = "loading"      # 已进入模型加载/预热阶段
STAGE_READY = "ready"          # 服务即将就绪
STAGE_HEARTBEAT_MESSAGES: dict[str, str] = {
    STAGE_START: "[wait] 正在启动语音识别服务（加载模型约需 10-20 秒，请稍候）...",
    STAGE_LOADING: "[wait] 正在加载 ASR 模型与预热（通常 10-20 秒，界面暂无输出属正常）...",
    STAGE_READY: "[wait] 语音识别服务启动中，即将就绪...",
}
ASR_HEARTBEAT_MESSAGE = STAGE_HEARTBEAT_MESSAGES[STAGE_START]  # 向后兼容旧引用
ASR_HEARTBEAT_INTERVAL = 5.0  # 5s：确保 9 秒静默期内至少出现一次心跳

# cublas warmup 告警的一行中文友好替代提示（只打印一次）。
# 实测：用户环境 torch 为纯 CPU 版（torch.cuda.is_available() 为 False），
# align 模块的 CUDA warmup 必然失败并抛出 "Library cublas64_12.dll is not found"，
# 该错误被 WLK 内部捕获为非致命（随后 Engine ready + health 200 正常）。
# 但它以 ERROR + traceback 形式出现会吓到用户，故在日志整形层降级为友好提示。
CUBLAS_WARMUP_FRIENDLY = (
    "[提示] 语音模型预热跳过（当前 torch 为 CPU 版，无 CUDA 加速库）；"
    "不影响字幕功能，仅首次识别可能略慢。"
)
SUB_READY_NOTE = (
    "[ok]   subtitle service ready（X-ASR 中英流式识别已就绪）"
)

# 进入抑制窗口的匹配条件：warmup 失败 + cublas 相关（只抑制这一特定模式）。
_CUBLAS_WARMUP_RE = re.compile(r"Model warmup failed", re.IGNORECASE)
_CUBLAS_LIB_RE = re.compile(r"cublas64_12\.dll", re.IGNORECASE)
# traceback 跟随行的特征：缩进、"Traceback" 头、"File \""、异常类型行。
_TRACEBACK_LINE_RE = re.compile(
    r"^\s*(?:Traceback \(most recent call last\)|File \"|\w*(?:Error|Exception)\b)",
    re.IGNORECASE,
)
_SUPPRESS_MAX_LINES = 10  # 抑制窗口最多吞掉的跟随行数，超过即解除，避免吞真实日志

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get(url: str, timeout: float = 1.5) -> bool:
    try:
        with _NO_PROXY_OPENER.open(url, timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _port_listening(port: int, host: str = "127.0.0.1") -> bool:
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            return s.connect_ex((host, port)) == 0
    except OSError:
        return False


def _port_bindable(port: int, host: str = "127.0.0.1") -> bool:
    """Return True if local TCP socket bind succeeds (detects occupied or Windows-reserved ports)."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if is_windows() and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                except OSError:
                    pass
            s.bind((host, int(port)))
            return True
    except OSError:
        return False


def find_free_bindable_port(
    preferred: int,
    host: str = "127.0.0.1",
    fallback_start: int | None = None,
    avoid: set[int] | None = None,
) -> int:
    """Return `preferred` if free and bindable, else a nearby free local port."""
    blocked = avoid or set()
    if preferred not in blocked and not _port_listening(preferred, host) and _port_bindable(preferred, host):
        return preferred
    base = fallback_start if fallback_start is not None else (preferred + 10000)
    for offset in range(50):
        cand = base + offset
        if cand in blocked or cand > 65535:
            continue
        if not _port_listening(cand, host) and _port_bindable(cand, host):
            return cand
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def prepare_service_ports(
    env: dict[str, str],
    probe_host: str,
    *,
    need_mt: bool,
    need_sub: bool,
    replace: bool,
) -> tuple[int, int]:
    """Ensure MT/Subtitle ports are free and bindable; reclaim own stale listeners or auto-fallback."""
    mt_port, sub_port = resolve_ports(env)
    needed_ports: list[int] = []
    if need_mt:
        needed_ports.append(mt_port)
    if need_sub:
        needed_ports.append(sub_port)

    if replace:
        busy_ports = [p for p in needed_ports if _port_listening(p, probe_host)]
        if busy_ports:
            stopped = _stop_listeners_on_ports(busy_ports)
            if stopped:
                print(f"[stop] 已清理旧版字幕残留进程 (PID: {stopped})。", flush=True)

    if need_mt:
        mt_busy = _port_listening(mt_port, "127.0.0.1")
        if mt_busy or not _port_bindable(mt_port, "127.0.0.1"):
            new_mt = find_free_bindable_port(mt_port, "127.0.0.1", fallback_start=18080)
            reason = "已被其他程序占用" if mt_busy else "被系统保留或不可绑定"
            print(
                f"[port] 翻译端口 {mt_port} {reason}，自动改用空闲端口 {new_mt}",
                flush=True,
            )
            mt_port = new_mt
            env["MT_URL"] = f"http://127.0.0.1:{mt_port}/v1/chat/completions"

    if need_sub:
        avoid = {mt_port} if need_mt else set()
        sub_busy = _port_listening(sub_port, probe_host)
        if sub_port in avoid or sub_busy or not _port_bindable(sub_port, probe_host):
            new_sub = find_free_bindable_port(sub_port, probe_host, fallback_start=18000, avoid=avoid)
            reason = "与翻译端口冲突" if sub_port in avoid else ("已被其他程序占用" if sub_busy else "被系统保留或不可绑定")
            print(
                f"[port] 字幕端口 {sub_port} {reason}，自动改用空闲端口 {new_sub}",
                flush=True,
            )
            sub_port = new_sub
            env["PORT"] = str(sub_port)

    return mt_port, sub_port


def _win_short_path(path: Path) -> str:
    """Best-effort Windows 8.3 short ASCII path for native binaries with non-ASCII fopen limits."""
    if not is_windows():
        return str(path)
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(512)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))
        if 0 < n < len(buf) and buf.value:
            return buf.value
    except Exception:
        pass
    return str(path)


def llama_model_launch_args(gguf_path: str | Path) -> tuple[str, Path]:
    """Return (model_arg, cwd) so C/C++ llama-server avoids Windows ANSI/UTF-8 path open failures."""
    p = Path(gguf_path).expanduser().resolve()
    # Passing basename with cwd=parent ensures non-ASCII folder names never break llama-server fopen.
    if p.name.isascii():
        return p.name, p.parent
    short = _win_short_path(p)
    if Path(short).name.isascii():
        return Path(short).name, Path(short).parent
    return str(p), p.parent


def _process_cmdline(pid: int) -> str:
    """Best-effort inspect full command line for a PID without raising."""
    if pid <= 0:
        return ""
    if is_windows():
        try:
            out = subprocess.check_output(
                [
                    "powershell", "-NoProfile", "-Command",
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine",
                ],
                text=True,
                encoding="utf-8",
                errors="replace",
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,  # type: ignore[attr-defined]
                timeout=4,
            )
            return out.strip()
        except Exception:
            return ""
    proc_cmd = Path(f"/proc/{int(pid)}/cmdline")
    if proc_cmd.is_file():
        try:
            return proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        except OSError:
            pass
    try:
        return subprocess.check_output(
            ["ps", "-p", str(int(pid)), "-o", "args="],
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
    except Exception:
        return ""


def _is_own_service_pid(pid: int) -> bool:
    """Return True only when PID is clearly a leftover instance of this subtitle app."""
    cmd = _process_cmdline(pid).lower()
    if not cmd:
        return False
    app_dir_low = str(APP_DIR).lower()
    if "03_server.py" in cmd:
        return True
    if "start.py" in cmd and (app_dir_low in cmd or "shishizimu" in cmd):
        return True
    if "llama-server" in cmd and (
        app_dir_low in cmd or "hy-mt3" in cmd or "qwen2.5" in cmd or ("--jinja" in cmd and "-ctk" in cmd)
    ):
        return True
    return False


def _stop_listeners_on_ports(ports: Sequence[int]) -> list[int]:
    """Terminate only confirmed leftover instances of this app on target ports (--replace)."""
    port_set = {int(p) for p in ports}
    if not port_set:
        return []
    candidate_pids: set[int] = set()
    if is_windows():
        try:
            out = subprocess.check_output(
                ["netstat", "-ano", "-p", "TCP"],
                text=True, encoding="utf-8", errors="replace", timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW,  # type: ignore[attr-defined]
            )
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3].upper() == "LISTENING":
                    addr = parts[1]
                    try:
                        p = int(addr.rsplit(":", 1)[-1])
                        pid = int(parts[4])
                    except ValueError:
                        continue
                    if p in port_set and pid > 0 and pid != os.getpid():
                        candidate_pids.add(pid)
        except Exception:
            pass
    else:
        for p in port_set:
            try:
                out = subprocess.check_output(
                    ["lsof", "-t", f"-iTCP:{p}", "-sTCP:LISTEN"],
                    text=True, stderr=subprocess.DEVNULL, timeout=3,
                )
                for tok in out.split():
                    if tok.isdigit() and int(tok) != os.getpid():
                        candidate_pids.add(int(tok))
            except Exception:
                pass

    own_pids = [pid for pid in sorted(candidate_pids) if _is_own_service_pid(pid)]
    if not own_pids:
        return []
    for pid in own_pids:
        _kill_pid_tree(pid)
    deadline = time.time() + 5.0
    while time.time() < deadline and any(_port_listening(p) for p in port_set):
        time.sleep(0.2)
    return own_pids


_line_lock = threading.Lock()


def _emit(message: str) -> None:
    # The desktop reads line-oriented status markers from the same pipe as both children.
    with _line_lock:
        print(message, flush=True)


def _startup(stage: str) -> None:
    elapsed = round((time.monotonic() - _LAUNCH_TIME) * 1000)
    _emit("[startup] " + json.dumps({"stage": "launcher_" + stage, "elapsed_ms": elapsed}))


def wait_health(url: str, proc: subprocess.Popen, timeout: float,
                stop: threading.Event | None = None) -> bool:
    cancel = stop or threading.Event()
    deadline = time.monotonic() + timeout
    while not cancel.is_set() and proc.poll() is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        # A refused connection can take seconds on Windows. Probe quickly at
        # first, retaining the full HTTP allowance before declaring a timeout.
        if _get(url, timeout=min(remaining, 0.5 if remaining > 3 else 1.5)):
            return True
        cancel.wait(0.15)
    return False


def _wait_services(services: dict[str, tuple[subprocess.Popen, str]], timeout: float) -> str | None:
    """Return the failed service, also watching a ready sibling for premature exit."""
    cancel = threading.Event()
    with ThreadPoolExecutor(max_workers=len(services)) as pool:
        pending = {pool.submit(wait_health, url, proc, timeout, cancel): name
                   for name, (proc, url) in services.items()}
        try:
            while pending:
                done, _ = wait(pending, timeout=0.15, return_when=FIRST_COMPLETED)
                for name, (proc, _) in services.items():
                    if proc.poll() is not None:
                        return name
                for future in done:
                    name = pending.pop(future)
                    if not future.result():
                        return name
                    _startup(name + "_ready")
                    _emit("[ok]   MT engine ready" if name == "mt" else SUB_READY_NOTE)
        finally:
            cancel.set()
    return None


def decode_line(raw: bytes) -> str:
    """解码子进程输出行：UTF-8 优先，回退 GBK(cp936)，最后 replace 兜底。

    中文 Windows 下 Python 子进程默认以 GBK 输出日志；build_env 注入
    PYTHONIOENCODING=utf-8 后应以 UTF-8 输出。两种编码都尝试，保证任一环境
    都能正确显示中文且不抛异常（llama-server 的纯 ASCII 输出也被 UTF-8 正确解码）。
    """
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    try:
        return raw.decode("gbk")
    except UnicodeDecodeError:
        pass
    return raw.decode("utf-8", errors="replace")


def reshape_line(line: str, state: dict) -> list[str]:
    """日志整形纯函数：把 cublas warmup 的吓人 ERROR + traceback 降级为一条中文提示。

    严格只处理 "Model warmup failed" 且含 "cublas64_12.dll" 这一特定模式：

      1. 匹配行 → 输出 CUBLAS_WARMUP_FRIENDLY（同一 state 内只输出一次），
         并进入抑制窗口（最多抑制 _SUPPRESS_MAX_LINES 行跟随 traceback）。
      2. 抑制窗口内遇到 traceback 特征行（缩进、"Traceback"、"File \""、异常行）
         → 丢弃；遇到其他内容 → 结束窗口并按普通行处理，绝不吞真实错误。
      3. 其他 ERROR / traceback 一律原样返回。

    Args:
        line: 单行日志（已解码、无行尾换行）。
        state: 可变字典，跨行保存 {"warmup_notified": bool, "suppress_left": int}。

    Returns:
        应打印的行列表（可能为空：被抑制；可能为 1 行）。
    """
    state.setdefault("warmup_notified", False)
    state.setdefault("suppress_left", 0)

    # 抑制窗口内：只吞 traceback 跟随行，其他内容立即解除抑制。
    if state["suppress_left"] > 0:
        if line.strip() and _TRACEBACK_LINE_RE.match(line):
            state["suppress_left"] -= 1
            return []
        state["suppress_left"] = 0
        # 不 return，继续按普通行处理（保证真实日志不被误吞）。

    if _CUBLAS_WARMUP_RE.search(line) and _CUBLAS_LIB_RE.search(line):
        state["suppress_left"] = _SUPPRESS_MAX_LINES
        if not state["warmup_notified"]:
            state["warmup_notified"] = True
            return [CUBLAS_WARMUP_FRIENDLY]
        return []

    return [line]


def stage_for_line(line: str) -> str | None:
    """从单行日志推断启动阶段；返回 None 表示该行不改变阶段（纯函数）。

    仅向前推进阶段（start → loading → ready），不做回退，避免日志交错抖动。
    """
    if "SimulStreaming will use" in line or "Loading Whisper" in line:
        return STAGE_LOADING
    if "Application startup complete" in line or "Engine ready:" in line:
        return STAGE_READY
    return None


class StageTracker:
    """线程安全的启动阶段状态：stream 线程写、heartbeat 线程读。"""

    def __init__(self, initial: str = STAGE_START):
        self._lock = threading.Lock()
        self._stage = initial

    def get(self) -> str:
        with self._lock:
            return self._stage

    def advance(self, new_stage: str | None) -> None:
        """仅允许阶段向前推进，忽略 None / 回退。"""
        if new_stage is None:
            return
        order = {STAGE_START: 0, STAGE_LOADING: 1, STAGE_READY: 2}
        with self._lock:
            if order.get(new_stage, 0) > order.get(self._stage, 0):
                self._stage = new_stage


def stream(proc: subprocess.Popen, tag: str,
           tracker: StageTracker | None = None) -> None:
    """Relay child stdout/stderr with a tag; decoding is fault-tolerant.

    额外职责（体验优化，不修改第三方包源码）：
      - 日志整形：cublas warmup 告警降级中文提示、抑制其 traceback（reshape_line）；
      - 阶段感知：解析日志行推进 tracker，供心跳线程选择更有信息量的文案。
    """
    assert proc.stdout is not None
    state: dict = {}
    for raw in proc.stdout:
        line = decode_line(raw).rstrip()
        if not line:
            continue
        if tracker is not None:
            tracker.advance(stage_for_line(line))
        for out in reshape_line(line, state):
            _emit(f"[{tag}] {out}")


def heartbeat(stop_event: threading.Event, message: str | Callable[[], str],
              interval: float = 8.0) -> None:
    """守护线程心跳：每 interval 秒打印一次消息，stop_event 置位即停止。

    message 既可以是固定字符串（旧行为），也可以是**无参可调用对象**——
    后者用于阶段感知文案：每次打印前才求值，从而反映最新启动阶段。
    用 Event.wait 代替 time.sleep，服务就绪后可立即退出，不空转、不无限循环。
    """
    while not stop_event.is_set():
        if stop_event.wait(timeout=interval):
            break
        text = message() if callable(message) else message
        _emit(text)


_hf_repo_dir_name = hf_repo_dir_name
_hf_model_cached = hf_model_cached


def asr_model_cached(model_size: str, cache_dir: Path | None = None,
                     whisper_cache_dir: Path | None = None) -> bool:
    """Diagnostic for both formats when using the optional SimulStreaming fast encoder.

    Startup uses models_ready() because either individual backend can also work offline.
    """
    if not _hf_model_cached(model_size, cache_dir):
        return False

    expected = WHISPER_MODEL_SHA256.get(model_size)
    if not expected:
        # 未知 size 无官方 hash，保守视为未缓存，触发下载提示与放宽等待。
        return False
    wdir = whisper_cache_dir if whisper_cache_dir is not None else default_whisper_cache_dir()
    return sha256_matches(wdir / f"{model_size}.pt", expected)


def _parse_port(url_or_port: str, default: int) -> int:
    """Extract port from a numeric string or URL; fall back to default."""
    raw = str(url_or_port or "").strip()
    if raw.isdigit():
        return int(raw)
    m = re.search(r":(\d+)(?:/|$)", raw)
    return int(m.group(1)) if m else default


def resolve_ports(env: dict[str, str]) -> tuple[int, int]:
    """Return (mt_port, sub_port) derived from env with defaults."""
    return _parse_port(env.get("MT_URL", ""), MT_PORT), _parse_port(env.get("PORT", ""), SUB_PORT)


def subtitle_wait_timeout(wait: int, asr_cached: bool, first_download_min: int = 240) -> int:
    """字幕服务健康等待超时：首次下载场景放宽到 max(wait, 240)s，否则用 wait。

    MT 引擎等待仍使用 args.wait，不受影响；--wait 默认值与 CLI 语义不变，
    仅内部针对下载场景放宽（纯函数，便于测试）。
    """
    return wait if asr_cached else max(wait, first_download_min)


def build_env(args, asr_model: str, *, gpu: bool = False) -> dict:
    env = os.environ.copy()
    if gpu and env.get("FAST_LIVE") == "1" and env.get("ASR_DEVICE", "auto").lower() != "cpu":
        # Leave CPU time for audio callbacks when the models share a GPU.
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    env.update({
        # 强制子进程 Python 以 UTF-8 输出日志，避免中文 Windows 下 GBK 日志乱码。
        "PYTHONIOENCODING": "utf-8",
        "SOURCE_LANG": env.get("SOURCE_LANG", "中文"),
        "TARGET_LANG": env.get("TARGET_LANG", "简体中文"),
        "ASR_LANG": "auto",
        "ASR_MODEL": env.get("ASR_MODEL", asr_model),
        "MT_URL": env.get("MT_URL", f"http://127.0.0.1:{MT_PORT}/v1/chat/completions"),
        "HOST": env.get("HOST", "127.0.0.1"),
        "PORT": env.get("PORT", str(SUB_PORT)),
    })
    return env


def apply_asr_cache_env(env: dict[str, str], asr_cached: bool) -> dict[str, str]:
    """When ASR models are verified locally, skip HF network checks to prevent startup hangs."""
    if asr_cached and not env.get("HF_HUB_OFFLINE"):
        env["HF_HUB_OFFLINE"] = "1"
    return env


def effective_display_rec(rec: dict, environ: dict[str, str] | None = None) -> dict:
    """Return a copy of hardware recommendation reflecting explicit ASR_MODEL override."""
    src_env = environ if environ is not None else os.environ
    out = dict(rec)
    configured_asr = (src_env.get("ASR_MODEL") or "").strip()
    if configured_asr and configured_asr != out.get("asr_model"):
        out["asr_model"] = f"{configured_asr} (当前配置; 硬件默认 {out.get('asr_model', '-')})"
    return out


def refine_gpu_layers(hw, mt_tier: str, refine_tier: str) -> int:
    """Choose safe GPU layer offload for secondary refine llama-server alongside MT + ASR."""
    if not getattr(hw, "has_nvidia", False):
        return 0
    vram = float(getattr(hw, "vram_gb", 0.0) or 0.0)
    mt_norm = (mt_tier or "").lower()
    ref_norm = (refine_tier or "").lower()
    # 7B translation already consumes ~5GB VRAM; keep secondary refine on CPU unless >10GB VRAM.
    if mt_norm == "7b" and vram < 10.0:
        return 0
    if ref_norm == "3b":
        return 99 if vram >= 5.5 else 0
    return 99 if vram >= 3.5 else 0


def resolve_refine_launch(
    env: dict[str, str],
    hw,
    *,
    mt_port: int,
    sub_port: int,
    mt_tier: str,
    explicit_server: str = "",
) -> tuple[str, str, int, int] | None:
    """Prepare built-in refine llama-server launch params when ASR_REFINE=1; gracefully disable if missing."""
    if env.get("ASR_REFINE") not in ("1", "true", "True"):
        return None
    if env.get("REFINE_URL"):
        return None
    refine_tier = (env.get("REFINE_TIER") or "").strip().lower()
    refine_gguf = (env.get("REFINE_GGUF") or "").strip()
    if not refine_gguf:
        found_ref = find_refine_gguf(refine_tier or None)
        refine_gguf = str(found_ref) if found_ref else ""
    server_bin = explicit_server or find_llama_server() or ""
    if not refine_gguf or not server_bin:
        print(
            f"[warn] 未找到内置润色模型 ({refine_tier or 'auto'}) 或推理引擎，将自动切换为直译模式。",
            flush=True,
        )
        env["ASR_REFINE"] = "0"
        env["REFINE_URL"] = ""
        return None
    avoid = {p for p in (mt_port, sub_port) if p > 0}
    refine_port = find_free_bindable_port(REFINE_PORT, "127.0.0.1", fallback_start=18081, avoid=avoid)
    env["REFINE_URL"] = f"http://127.0.0.1:{refine_port}/v1/chat/completions"
    ngl = refine_gpu_layers(hw, mt_tier, refine_tier or ("3b" if "3b" in refine_gguf.lower() else "1.5b"))
    env["REFINE_NGL"] = str(ngl)
    return server_bin, refine_gguf, refine_port, ngl


def managed_pids_file(app_dir: Path | None = None) -> Path:
    return (app_dir or APP_DIR) / ".running_pids.json"


def _kill_pid_tree(pid: int) -> None:
    if pid <= 0 or pid == os.getpid():
        return
    if is_windows():
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,  # type: ignore[attr-defined]
                timeout=6,
            )
            return
        except Exception:
            pass
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass


def _process_identity(pid: int) -> tuple[str, str] | None:
    """Return the process creation marker and executable, or None if unverified."""
    try:
        if is_windows():
            # Five PowerShell/CIM launches per startup used to block the ready
            # signal even after the service was already listening.
            import ctypes as ct
            from ctypes import wintypes as wt

            api = ct.WinDLL("kernel32", use_last_error=True)
            api.OpenProcess.restype = wt.HANDLE
            handle = wt.HANDLE(api.OpenProcess(0x1000, False, pid))  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return None
            try:
                ticks = [wt.FILETIME() for _ in range(4)]
                if not api.GetProcessTimes(handle, *(ct.byref(t) for t in ticks)):
                    return None
                path = ct.create_unicode_buffer(32768)
                size = wt.DWORD(len(path))
                if not api.QueryFullProcessImageNameW(handle, 0, path, ct.byref(size)):
                    return None
                created = (ticks[0].dwHighDateTime << 32) | ticks[0].dwLowDateTime
                return str(created), path.value
            finally:
                api.CloseHandle(handle)

        if sys.platform.startswith("linux"):
            proc = Path("/proc") / str(pid)
            # The command in parentheses can contain spaces and parentheses.
            stat = (proc / "stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
            boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
            return f"{boot_id}:{stat[19]}", str((proc / "exe").readlink())

        out = subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "lstart=", "-o", "comm="],
            encoding="utf-8", stderr=subprocess.DEVNULL, timeout=3,
            env={**os.environ, "LC_ALL": "C"},
        )
        *date, exe = out.strip().split(maxsplit=5)
        if len(date) == 5 and exe:
            return " ".join(date), exe
    except (OSError, ValueError, IndexError, KeyError, TypeError, subprocess.SubprocessError):
        pass
    return None


def record_managed_pids(pids: Sequence[int], pid_file: Path | None = None) -> None:
    target = pid_file or managed_pids_file()
    clean = sorted({int(p) for p in pids if p and int(p) > 0})
    records = {}
    for pid in clean:
        identity = _process_identity(pid)
        if identity is not None:
            records[str(pid)] = identity
    try:
        target.write_text(json.dumps({"processes": records}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def cleanup_stale_managed_pids(pid_file: Path | None = None) -> int:
    """Terminate leftover processes (including fallback-port llama-server.exe) from prior runs."""
    target = pid_file or managed_pids_file()
    if not target.is_file():
        return 0
    killed = 0
    try:
        data = json.loads(target.read_text(encoding="utf-8", errors="replace"))
        records = data.get("processes") if isinstance(data, dict) else None
    except (OSError, ValueError):
        records = None
    for pid_str, expected in records.items() if isinstance(records, dict) else ():
        if not pid_str.isascii() or not pid_str.isdecimal() or not isinstance(expected, list):
            continue
        pid = int(pid_str)
        if pid <= 0 or pid == os.getpid() or len(expected) != 2:
            continue
        if _process_identity(pid) != tuple(expected):
            continue
        _kill_pid_tree(pid)
        killed += 1
    try:
        target.unlink(missing_ok=True)
    except OSError:
        pass
    if killed:
        time.sleep(0.4)
    return killed


def gpu_layers(listing, tier):
    # llama.cpp defaults to the first Vulkan device. Never pool reported memory.
    match = re.search(r"(?m)^\s*Vulkan0: .*?([0-9]+) MiB free\)", listing)
    return 99 if match and int(match[1]) >= (6000 if tier == "7b" else 2400) else 0


def probe_layers(server, tier, flags):
    try:
        probe = subprocess.run([server, "--list-devices"], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, creationflags=flags, timeout=6)
        if probe.returncode == 0:
            return gpu_layers(probe.stdout.decode("utf8", errors="replace"), tier)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return 0


def configure_mt_model(env: dict, gguf: str | Path) -> None:
    """Tell the subtitle service which prompts the selected model supports."""
    enabled = streamrevise.is_streamrevise(gguf)
    if enabled and not streamrevise.verify_model(Path(gguf).expanduser()):
        raise SystemExit(
            "[error] StreamRevise 文件大小或 SHA-256 校验失败，请运行 python download_model.py --model 1.8b"
        )
    env["MT_STREAMREVISE"] = "1" if enabled else "0"


def mt_generation_args(env: dict) -> list[str]:
    common = ["-c", "1024", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja"]
    if env["MT_STREAMREVISE"] == "1":
        return common + ["--cache-ram", "256", "--temp", "0", "--seed", "42", "--no-webui"]
    return common + ["--temp", "0.7", "--top-p", "0.6"]


def _prepare_models(env: dict, gguf: str, server: str, tier: str, flags: int,
                    need_sub: bool) -> int:
    """Overlap local digests and the read-only Vulkan probe. Repair only after MT validation."""
    def probe() -> int:
        layers = probe_layers(server, tier, flags)
        _startup("probe")
        return layers

    with ThreadPoolExecutor(max_workers=2) as pool:
        devices = pool.submit(probe) if server else None
        checked = (pool.submit(xasr.ready, model_dir(), env["ASR_MODEL"], verify=True)
                   if need_sub else None)
        configure_mt_model(env, gguf)
        if checked is not None and not checked.result():
            xasr.ensure(model_dir(), env["ASR_MODEL"])
        _startup("models")
        return devices.result() if devices is not None else 0


def _stop_children(children: list[subprocess.Popen]) -> None:
    for child in children:
        if child.poll() is None:
            if is_windows():
                _kill_pid_tree(child.pid)
            else:
                child.terminate()
    for child in children:
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)


def _dsp_files(root: Path):
    """Only Python, extension and matching cache files under the bundled SciPy."""
    import stat
    stack = [root]
    suffix = ("." + sys.implementation.cache_tag + ".pyc", ".py", ".pyd")
    while stack:
        try:
            with os.scandir(stack.pop()) as entries:
                for item in entries:
                    info = item.stat(follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                        continue  # Never follow Windows reparse points, including junctions.
                    if stat.S_ISDIR(info.st_mode):
                        if item.name not in {"tests", "test", "datasets"}:
                            stack.append(item.path)
                    elif stat.S_ISREG(info.st_mode) and item.name.endswith(suffix):
                        yield item.path
        except OSError:
            # This directory can still be imported normally if it becomes available.
            continue


def _warm_dsp(root: Path, stop: threading.Event):
    """Bound cold file reads to startup. Import and DSP stay in the server."""
    from itertools import islice
    deadline = time.monotonic() + 16
    files = islice(_dsp_files(root), 1500)
    lock = threading.Lock()

    def read():
        while not stop.is_set() and time.monotonic() < deadline:
            with lock:
                path = next(files, None)
            if path is None:
                return
            try:
                with open(path, "rb") as src:
                    src.read(65536)
            except OSError:
                # Read-ahead is optional. The actual import retains its own error handling.
                continue

    workers = []
    for _ in range(2):
        worker = threading.Thread(target=read, daemon=True)
        try:
            worker.start()
        except RuntimeError:
            break
        workers.append(worker)
    read()
    for worker in workers:
        worker.join()


def _prefetch_dsp():
    stop = threading.Event()
    runtime = APP_DIR / "runtime"
    if is_windows() and Path(sys.executable).parent == runtime:
        root = runtime / "Lib" / "site-packages" / "scipy"
        try:
            if root.is_dir() and root.resolve() == root:
                threading.Thread(target=_warm_dsp, args=(root, stop), daemon=True).start()
        except (OSError, RuntimeError):
            stop.set()
    return stop


def main():
    _startup("imports")
    n = load_env()
    prepend_bin_to_path()
    if n:
        print(f"[env] loaded {n} keys from .env", flush=True)
    ap = argparse.ArgumentParser(description="Start Hy MT3 realtime subtitle app")
    ap.add_argument("--tier", choices=["auto", "1.8b", "7b"], default="auto")
    ap.add_argument("--quality-first", action="store_true",
                    help="allow 7B on >=6GB VRAM (higher latency)")
    ap.add_argument("--no-mt", action="store_true", help="skip llama-server")
    ap.add_argument("--only-mt", action="store_true", help="start MT engine only")
    ap.add_argument("--replace", action="store_true",
                    help="stop existing processes on target ports before starting")
    ap.add_argument("--llama-server", default="", help="explicit llama-server binary path")
    ap.add_argument("--gguf", default="", help="explicit GGUF model path")
    ap.add_argument("--wait", type=int, default=120, help="health wait seconds")
    args = ap.parse_args()
    if args.no_mt and args.only_mt:
        ap.error("--no-mt 与 --only-mt 不能同时使用")

    priming = threading.Event() if args.only_mt else _prefetch_dsp()
    hw = detect()
    _startup("hardware")
    server = ""
    rec = hw.recommend(quality_first=args.quality_first)
    if args.tier != "auto":
        rec["tier"] = args.tier
        rec["model_file"] = "Hy-MT3-7B-Q4_K_M.gguf" if args.tier == "7b" else streamrevise.MODEL_FILE
        if args.tier == "7b" and not hw.gpu_vram_enough_7b:
            print("[warn] 7B selected with low VRAM; expect slow inference.", flush=True)
            rec["ngl"] = 0
    print("=== hardware profile ===")
    print(describe(hw, effective_display_rec(rec)), flush=True)

    # .env.example 中声明了 GGUF 环境变量，这里真正读取它；--gguf 优先级更高。
    gguf = args.gguf or os.getenv("GGUF") or ""
    if not gguf:
        found = find_gguf(rec["tier"])
        gguf = str(found) if found else ""
    if not args.no_mt:
        if not gguf:
            print(f"\n[error] GGUF not found ({rec['model_file']}). Run: python download_model.py --model {rec['tier']}",
                  flush=True)
            sys.exit(2)
        server = args.llama_server or find_llama_server()
        if not server:
            print(f"\n[error] llama-server not found.\n{install_hint()}\n"
                  f"Or pass --llama-server <path>.", flush=True)
            sys.exit(2)
        print(f"\n[mt]    {server}\n[model] {gguf}", flush=True)

    env = build_env(args, xasr.DEFAULT, gpu=hw.has_nvidia)
    if env["ASR_MODEL"] not in xasr.MODELS:
        env["ASR_MODEL"] = xasr.DEFAULT
    env.update(ASR_LANG="auto", ASR_DEVICE="cpu", ASR_REFINE="0", REFINE_TIER="none", REFINE_URL="")
    env.setdefault("FAST_LIVE", "1")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0
    # --replace releases old GPU allocations before sampling available memory.
    layers = _prepare_models(env, gguf, "" if args.replace else server,
                             rec["tier"], flags, need_sub=not args.only_mt)
    print(
        f"[cfg]  ASR_MODEL={env['ASR_MODEL']} | ASR_LANG={env['ASR_LANG']} | TARGET_LANG={env['TARGET_LANG']}",
        flush=True,
    )
    sub_host = env.get("HOST", "127.0.0.1")
    probe_host = "127.0.0.1" if sub_host in ("0.0.0.0", "::", "") else sub_host
    if args.replace:
        reclaimed = cleanup_stale_managed_pids()
        if reclaimed:
            print(f"[stop] 已清理 {reclaimed} 个上次残留的后台服务进程（释放显存与端口）...", flush=True)
    mt_port, sub_port = prepare_service_ports(
        env,
        probe_host,
        need_mt=not args.no_mt,
        need_sub=not args.only_mt,
        replace=args.replace,
    )
    _startup("ports")
    if args.replace and not args.no_mt:
        layers = probe_layers(server, rec["tier"], flags)
        _startup("probe")
    children: list[subprocess.Popen] = []
    stop_heartbeat = threading.Event()
    try:
        if not args.no_mt:
            mt_model_arg, mt_cwd = llama_model_launch_args(gguf)
        while True:
            services = {}
            if not args.no_mt:
                env["MT_ACCELERATION"] = "Vulkan" if layers else "CPU"
                cmd = [server, "-m", mt_model_arg, "--host", "127.0.0.1", "--port", str(mt_port),
                       "-ngl", str(layers), *mt_generation_args(env)]
                mt = subprocess.Popen(cmd, cwd=str(mt_cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      env=env, creationflags=flags)
                children.append(mt)
                record_managed_pids([os.getpid(), *(c.pid for c in children)])
                _startup("mt_started")
                threading.Thread(target=stream, args=(mt, "mt"), daemon=True).start()
                services["mt"] = (mt, f"http://127.0.0.1:{mt_port}/health")
                _emit(f"[wait] MT engine on :{mt_port} ...")

            if not args.only_mt:
                _emit(f"[asr] X-ASR {env['ASR_MODEL']} · CPU · 中英流式识别")
                tracker = StageTracker()
                sub = subprocess.Popen([sys.executable, "-B", "-u", "03_server.py"], cwd=APP_DIR,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       env=env, creationflags=flags)
                children.append(sub)
                record_managed_pids([os.getpid(), *(c.pid for c in children)])
                _startup("sub_started")
                threading.Thread(target=stream, args=(sub, "asr", tracker), daemon=True).start()
                services["sub"] = (sub, f"http://{probe_host}:{sub_port}/health")
                _emit(f"[wait] subtitle service on :{sub_port} ...")
                stop_heartbeat = threading.Event()
                threading.Thread(
                    target=heartbeat, daemon=True,
                    args=(stop_heartbeat, lambda t=tracker: STAGE_HEARTBEAT_MESSAGES[t.get()]),
                    kwargs={"interval": ASR_HEARTBEAT_INTERVAL},
                ).start()

            failed = _wait_services(services, args.wait)
            stop_heartbeat.set()
            if failed is None:
                break
            if failed == "sub":
                _emit("[error] subtitle service failed to become healthy.")
                raise SystemExit(4)
            if not layers:
                _emit("[error] MT engine failed to become healthy.")
                raise SystemExit(3)

            # Both children inherit MT_ACCELERATION. Restart this batch only,
            # so a Vulkan fallback cannot leave stale health/latency metadata.
            _startup("fallback")
            _emit("[mt] Vulkan startup failed, retrying on CPU")
            _stop_children(children)
            children.clear()
            layers = 0

        priming.set()
        _startup("ready")
        if args.only_mt:
            _emit("\n=== MT ONLY READY ===\nCtrl-C to stop.")
        else:
            _emit(f"\n=== READY ===\nOpen http://localhost:{sub_port}/subtitle\n"
                  "Ctrl-C to stop all services.")
        while children and all(c.poll() is None for c in children):
            time.sleep(0.5)
    except KeyboardInterrupt:
        _emit("\n[stop] shutting down ...")
    finally:
        priming.set()
        stop_heartbeat.set()
        _stop_children(children)
        try:
            managed_pids_file().unlink(missing_ok=True)
        except OSError:
            pass
        _emit("[stop] all services stopped.")


if __name__ == "__main__":
    main()
