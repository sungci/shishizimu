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
import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Sequence

from core.env import load_env
from core.hardware import detect, describe
from core.paths import (
    APP_DIR, find_gguf, find_llama_server, find_refine_gguf, hf_hub_cache_dir,
    hf_model_cached, hf_repo_dir_name, install_hint, is_windows, prepend_bin_to_path,
)

MT_PORT = 8080
REFINE_PORT = 8081
SUB_PORT = 8000

# 首次下载 ASR 模型的醒目提示 + 等待期心跳文案（体验优化）。
# 461MB 模型在首次启动 03_server.py 时由 WhisperLiveKit 内部下载，若无提示
# 用户易把缓慢进度条误判为卡死而按 Ctrl+C，故前置说明并在等待期打印心跳。
ASR_FIRST_DOWNLOAD_HINT = (
    "[提示] 首次启动可能需要下载语音识别模型（约 460MB，两套模型合计约 461MB），"
    "首次约 1-2 分钟，进度慢属正常，请勿按 Ctrl+C 误判为卡死；"
    "已下载部分会缓存，中断后重跑可续装。"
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
    "[ok]   subtitle service ready（如需更高识别精度可安装 CUDA 版 torch，非必需）"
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

# 内置 whisper 官方模型的 SHA256（取自 whisperlivekit 0.2.19
# whisperlivekit/whisper/__init__.py::_MODELS 的 URL 倒数第二段）。
# SimulStreaming 模式同时需要 HF ctranslate2 的 model.bin 与内置 whisper 的
# <size>.pt 两套模型；后者由 WLK 通过 _download() 下载并以 SHA256 校验完整性，
# 因此缓存检测必须按同一 hash 校验，否则损坏的 .pt 会被误判为"已缓存"。
WHISPER_MODEL_SHA256: dict[str, str] = {
    "tiny.en": "d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03",
    "tiny": "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9",
    "base.en": "25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead",
    "base": "ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e",
    "small.en": "f953ad0fd29cacd07d5a9eda5624af0f6bcf2258be67c92b79389873d91e0872",
    "small": "9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794",
    "medium.en": "d7440d1dc186f76616474e0ff0b3b6b879abc9d1a4926b7adfa41db2d497ab4f",
    "medium": "345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1",
    "large-v1": "e4b87e7e0bf463eb8e6956e646f1e277e901512310def2c24bf0e11bd3c28e9a",
    "large-v2": "81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524",
    "large-v3": "e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb",
    "large": "e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb",
    "large-v3-turbo": "aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a",
    "turbo": "aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a",
}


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


def wait_health(url: str, proc: subprocess.Popen, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        if _get(url):
            return True
        time.sleep(0.4)
    return False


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
            print(f"[{tag}] {out}", flush=True)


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
        print(text, flush=True)


def default_whisper_cache_dir() -> Path:
    """返回内置 whisper 的 .pt 模型缓存目录（与 WLK load_model 默认逻辑一致）。

    WLK 的 load_model(download_root=None) 内部使用：
        os.path.join(os.getenv("XDG_CACHE_HOME", "~/.cache"), "whisper")
    当前 WLK_DESIRED_CONFIG 未设置 model_cache_dir，故 download_root 为 None，
    实际目录就是这里的结果。检测函数必须与之一致，否则会检测错目录。

    尊重 XDG_CACHE_HOME，未设置时回退 ~/.cache/whisper（零第三方依赖）。
    """
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "whisper"


def sha256_matches(path: Path, expected_sha256: str) -> bool:
    """流式校验文件 SHA256：匹配返回 True，缺文件/损坏/读取异常均返回 False。

    纯函数、只用标准库；分块读取避免一次性把 461MB 模型载入内存。
    expected_sha256 为空时视为校验失败，防止误判。
    """
    if not expected_sha256:
        return False
    try:
        if not path.is_file():
            return False
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return False
    return digest.hexdigest().lower() == expected_sha256.strip().lower()


_hf_repo_dir_name = hf_repo_dir_name
_hf_model_cached = hf_model_cached


def will_use_localagreement(env: dict[str, str]) -> bool:
    """Predict whether 03_server.py will pick LocalAgreement (HF-only, no .pt needed)."""
    policy = (env.get("ASR_POLICY") or "auto").strip().lower()
    device = (env.get("ASR_DEVICE") or "auto").strip().lower()
    if device == "cpu" or policy == "simulstreaming":
        return False
    if policy == "localagreement":
        return True
    try:
        import torch
        return not bool(torch.cuda.is_available())
    except Exception:
        return True


def asr_model_cached(model_size: str, cache_dir: Path | None = None,
                     whisper_cache_dir: Path | None = None) -> bool:
    """检测 SimulStreaming 所需的**两套** ASR 模型是否都已完整缓存。

    0.2.19 的 SimulStreaming 同时加载：
      1) HF ctranslate2 的 faster-whisper model.bin（已有逻辑）；
      2) 内置 whisper 的 <size>.pt（WLK 用 _download 下载并按 SHA256 校验）。
    任一套缺失/损坏都必须返回 False，否则用户会在无预警的情况下经历
    461MB 下载后服务超时失败（本 Bug 的根因：旧实现只检查了第 1 套）。

    cache_dir / whisper_cache_dir 均可注入临时目录便于测试；保持不变的调用
    （只传 model_size 或 cache_dir）向后兼容。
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


def build_env(args, asr_model: str) -> dict:
    env = os.environ.copy()
    env.update({
        # 强制子进程 Python 以 UTF-8 输出日志，避免中文 Windows 下 GBK 日志乱码。
        "PYTHONIOENCODING": "utf-8",
        "SOURCE_LANG": env.get("SOURCE_LANG", "中文"),
        "TARGET_LANG": env.get("TARGET_LANG", "英语"),
        "ASR_LANG": env.get("ASR_LANG", "zh"),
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
            out = subprocess.check_output(
                [
                    "powershell", "-NoProfile", "-Command",
                    "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
                    f"Get-CimInstance Win32_Process -Filter 'ProcessId={pid}' | "
                    "Select-Object CreationDate, ExecutablePath | ConvertTo-Json -Compress",
                ],
                encoding="utf-8", stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW, timeout=4,
            )
            data = json.loads(out)
            created, exe = data["CreationDate"], data["ExecutablePath"]
            return (created, exe) if created and exe else None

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


def main():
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

    hw = detect()
    rec = hw.recommend(quality_first=args.quality_first)
    if args.tier != "auto":
        rec["tier"] = args.tier
        rec["model_file"] = f"Hy-MT3-{('7B' if args.tier == '7b' else '1.8B')}-Q4_K_M.gguf"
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

    env = build_env(args, rec["asr_model"])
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
    children: list[subprocess.Popen] = []
    flags = subprocess.CREATE_NO_WINDOW if is_windows() else 0  # type: ignore[attr-defined]
    stop_heartbeat = threading.Event()

    try:
        if not args.no_mt:
            mt_model_arg, mt_cwd = llama_model_launch_args(gguf)
            cmd = [server, "-m", mt_model_arg, "--host", "127.0.0.1", "--port", str(mt_port),
                   "-ngl", str(rec["ngl"]), "-c", "1024", "-np", "2",
                   "-ctk", "q8_0", "-ctv", "q8_0", "--jinja",
                   "--temp", "0.7", "--top-p", "0.6"]
            mt = subprocess.Popen(cmd, cwd=str(mt_cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  env=env, creationflags=flags)
            children.append(mt)
            record_managed_pids([os.getpid(), *(c.pid for c in children)])
            threading.Thread(target=stream, args=(mt, "mt"), daemon=True).start()
            print(f"[wait] MT engine on :{mt_port} ...", flush=True)
            if not wait_health(f"http://127.0.0.1:{mt_port}/health", mt, args.wait):
                print("[error] MT engine failed to become healthy.", flush=True)
                raise SystemExit(3)
            print("[ok]   MT engine ready", flush=True)

        refine_spec = None
        if not args.only_mt:
            refine_spec = resolve_refine_launch(
                env,
                hw,
                mt_port=mt_port,
                sub_port=sub_port,
                mt_tier=rec["tier"],
                explicit_server=args.llama_server or (server if not args.no_mt else ""),
            )
        if refine_spec is not None:
            ref_server, ref_gguf, ref_port, ref_ngl = refine_spec
            ref_model_arg, ref_cwd = llama_model_launch_args(ref_gguf)
            ref_cmd = [
                ref_server, "-m", ref_model_arg, "--host", "127.0.0.1", "--port", str(ref_port),
                "-ngl", str(ref_ngl), "-c", "2048", "-np", "1",
                "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--temp", "0.2",
            ]
            print(f"[ref]  {Path(ref_gguf).name} (port {ref_port}, ngl={ref_ngl})", flush=True)
            ref_proc = subprocess.Popen(
                ref_cmd, cwd=str(ref_cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                env=env, creationflags=flags,
            )
            children.append(ref_proc)
            record_managed_pids([os.getpid(), *(c.pid for c in children)])
            threading.Thread(target=stream, args=(ref_proc, "refine"), daemon=True).start()
            print(f"[wait] Refine engine on :{ref_port} ...", flush=True)
            if not wait_health(f"http://127.0.0.1:{ref_port}/health", ref_proc, args.wait):
                print("[warn] 内置润色引擎启动失败，已自动回退为直译模式。", flush=True)
                if ref_proc.poll() is None:
                    ref_proc.terminate()
                children.remove(ref_proc)
                env["ASR_REFINE"] = "0"
                env["REFINE_URL"] = ""
            else:
                print("[ok]   Refine engine ready", flush=True)

        if not args.only_mt:
            # 首次下载 ASR 模型时，前置醒目提示并在等待期打印心跳，避免误判卡死。
            asr_model = env["ASR_MODEL"]
            if will_use_localagreement(env):
                asr_cached = _hf_model_cached(asr_model)
            else:
                asr_cached = asr_model_cached(asr_model)
            apply_asr_cache_env(env, asr_cached)
            first_dl_min = 480 if "large" in asr_model else 240
            sub_timeout = subtitle_wait_timeout(args.wait, asr_cached, first_download_min=first_dl_min)
            if not asr_cached:
                print(ASR_FIRST_DOWNLOAD_HINT, flush=True)
            else:
                print(f"[asr]  ASR 模型 ({asr_model}) 已完整缓存，启用本地快速加载", flush=True)
            tracker = StageTracker()
            sub = subprocess.Popen([sys.executable, "-u", "03_server.py"], cwd=APP_DIR,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   env=env, creationflags=flags)
            children.append(sub)
            record_managed_pids([os.getpid(), *(c.pid for c in children)])
            threading.Thread(target=stream, args=(sub, "asr", tracker), daemon=True).start()
            mode_note = "" if asr_cached else f"（首次下载模式，最长等待 {sub_timeout}s）"
            print(f"[wait] subtitle service on :{sub_port} ... {mode_note}".rstrip(), flush=True)

            def _hb_msg() -> str:
                stage = tracker.get()
                if not asr_cached and stage == STAGE_START:
                    return ASR_HEARTBEAT_MESSAGE
                return STAGE_HEARTBEAT_MESSAGES.get(stage, ASR_HEARTBEAT_MESSAGE)

            threading.Thread(target=heartbeat,
                             args=(stop_heartbeat, _hb_msg),
                             kwargs={"interval": ASR_HEARTBEAT_INTERVAL}, daemon=True).start()
            healthy = wait_health(f"http://{probe_host}:{sub_port}/health", sub, sub_timeout)
            stop_heartbeat.set()
            if not healthy:
                print("[error] subtitle service failed to become healthy.", flush=True)
                raise SystemExit(4)
            print(SUB_READY_NOTE, flush=True)

        if args.only_mt:
            print(f"\n=== MT ONLY READY ===\nCtrl-C to stop.", flush=True)
        else:
            print(f"\n=== READY ===\nOpen http://localhost:{sub_port}/subtitle\n"
                  "Ctrl-C to stop all services.", flush=True)
        while children and all(c.poll() is None for c in children):
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[stop] shutting down ...", flush=True)
    finally:
        stop_heartbeat.set()
        for c in children:
            if c.poll() is None:
                if is_windows():
                    _kill_pid_tree(c.pid)
                else:
                    c.terminate()
        for c in children:
            try:
                c.wait(timeout=8)
            except subprocess.TimeoutExpired:
                c.kill()
        try:
            managed_pids_file().unlink(missing_ok=True)
        except OSError:
            pass
        print("[stop] all services stopped.", flush=True)


if __name__ == "__main__":
    main()
