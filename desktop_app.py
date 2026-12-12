"""Desktop entry point. Run setup, meeting controls and captions in one local web window."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import webbrowser
from collections import deque
from pathlib import Path

from core import APP_DISPLAY_NAME, EXE_NAME
from core import web_setup
from core.exporter import open_directory
from core.paths import BUNDLE_DIR, is_windows
from core.portable import (
    default_install_dir, detect_existing_installation, find_best_python,
    load_portable_config, normalize_audio_source,
    terminate_active_setup_procs,
)
from core.shortcut import create_shortcut
from core.web_host import AppError, WebHost, local_request


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_INPUT_PREFIX = "=== AUDIO INPUTS === "
_INPUT_NAMES = {"system": "电脑声音", "mic": "麦克风"}
_INPUT_STATES = ("active", "quiet", "recovering", "unavailable")


def _input_status(line):
    """Only allow the agent's two track labels and discrete states into web state."""
    if len(line) > 128:
        return None
    try:
        states = json.loads(line[len(_INPUT_PREFIX):])
    except ValueError:
        return None
    if not isinstance(states, dict) or not states:
        return None
    if any(k not in _INPUT_NAMES or v not in _INPUT_STATES for k, v in states.items()):
        return None
    return states


def _input_warning(states):
    issues = {"recovering": "正在恢复", "unavailable": "不可用"}
    parts = [name + issues[states[key]] for key, name in _INPUT_NAMES.items() if states.get(key) in issues]
    if not parts:
        return ""
    if len(parts) == 1 and len(states) == 2:
        other = next(key for key, state in states.items() if state not in issues)
        parts.append(f"仅采集{_INPUT_NAMES[other]}")
    return "，".join(parts) + "。"

_ASR_SPEC_MAP: dict[str, str] = {
    "large-v3-turbo": "faster-whisper large-v3-turbo（约 1.5 GB，高精度中英识别）",
    "medium": "faster-whisper medium（约 1.5 GB，中英均衡识别）",
    "small": "faster-whisper small（约 460 MB，轻量快速）",
    "base": "faster-whisper base（约 145 MB，极速轻量）",
    "tiny": "faster-whisper tiny（约 75 MB，超轻基础）",
}

_MT_SPEC_MAP: dict[str, str] = {
    "1.8b": "Hy-MT3-1.8B Q4_K_M（约 1.1 GB，低延迟实时翻译）",
    "7b": "Hy-MT3-7B Q4_K_M（约 4.4 GB，高精度翻译；建议 8GB+ 独显）",
}

_REFINE_SPEC_MAP: dict[str, str] = {
    "none": "未启用（直译输出）",
    "1.5b": "Qwen2.5-1.5B-Instruct Q4_K_M（约 1.1 GB，内置纠错断句）",
    "3b": "Qwen2.5-3B-Instruct Q4_K_M（约 2.1 GB，高精度纠错断句）",
}


def build_model_specs_summary(
    hw,
    *,
    asr_model: str,
    tier: str,
    refine_tier: str,
    target_lang: str = "双语互译",
    asr_ready: bool | None = None,
    mt_ready: bool | None = None,
    refine_ready: bool | None = None,
) -> list[tuple[str, str]]:
    """生成可供界面直接展示的具体模型规格与算力环境摘要。"""
    def _tag(flag: bool | None) -> str:
        if flag is True:
            return " [已就绪]"
        if flag is False:
            return " [待准备]"
        return ""

    asr_desc = _ASR_SPEC_MAP.get(asr_model, f"faster-whisper {asr_model}") + _tag(asr_ready)
    if target_lang in ("不翻译", "none"):
        mt_desc = "未启用（已选“仅识别与润色”，算力留给识别/润色）"
    else:
        mt_desc = _MT_SPEC_MAP.get(tier, f"Hy-MT3-{tier}") + _tag(mt_ready)

    if refine_tier == "none":
        ref_desc = _REFINE_SPEC_MAP["none"]
    else:
        ref_desc = _REFINE_SPEC_MAP.get(refine_tier, f"Qwen2.5-{refine_tier}") + _tag(refine_ready)

    if getattr(hw, "has_nvidia", False):
        dev_desc = f"检测到 {hw.gpu_name}（{hw.vram_gb:.1f} GB 显存 · {hw.ram_gb:.0f} GB 内存）"
    else:
        dev_desc = f"CPU（{hw.cpu_cores} 线程 · {hw.ram_gb:.0f} GB 内存）"

    return [
        ("语音识别模型：", asr_desc),
        ("离线翻译模型：", mt_desc),
        ("内置润色模型：", ref_desc),
        ("运行算力环境：", dev_desc),
    ]


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".write_test_{os.getpid()}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _has_portable_seed(cur: Path) -> bool:
    bin_dir = cur / "bin"
    if bin_dir.is_dir():
        ff = bin_dir / ("ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg")
        ll = bin_dir / ("llama-server.exe" if sys.platform.startswith("win") else "llama-server")
        if ff.is_file() or ll.is_file():
            return True
    models_dir = cur / "models"
    if models_dir.is_dir() and any(models_dir.glob("*.gguf")):
        return True
    return False


def recommended_default_install_dir(current_dir: Path | None = None) -> Path:
    """若当前 exe 位于已有便携目录、带预置引擎目录或源码目录且可写则就地使用，否则建议 LocalAppData。"""
    cur = current_dir or (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parent
    )
    if (cur / "portable.json").is_file() or (cur / "03_server.py").is_file():
        return cur
    if _has_portable_seed(cur) and _is_writable_dir(cur):
        return cur
    return default_install_dir()


def read_env_dict(env_file: Path) -> dict[str, str]:
    """只读解析 .env 键值（每次直接读盘，避免进程环境变量缓存）。"""
    result: dict[str, str] = {}
    if not env_file.is_file():
        return result
    for raw in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, _, v = s.partition("=")
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            result[k] = v
    return result


def read_ui_env_settings(install_dir: Path) -> dict[str, str]:
    """读取界面关键配置默认值。"""
    defaults = {
        "ASR_MODEL": "large-v3-turbo",
        "ASR_LANG": "auto",
        "TARGET_LANG": "双语互译",
        "PORT": "8000",
        "AUDIO_DENOISE": "1",
        "ASR_REFINE": "0",
        "REFINE_TIER": "none",
        "REFINE_MODEL": "",
    }
    parsed = read_env_dict(install_dir / ".env")
    for k in defaults:
        if k in parsed:
            defaults[k] = parsed[k]
    return defaults


def find_app_browser() -> str | None:
    """查找 Edge 或 Chrome，以无地址栏独立应用窗口打开字幕。"""
    if not is_windows():
        return None
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return shutil.which("msedge") or shutil.which("chrome")


def subtitle_page_url(port: str | int, audio_source: str = "agent_mix") -> str:
    """构造带前置收音参数与自动进入标识的字幕页地址。"""
    norm = normalize_audio_source(audio_source)
    src_param = "agent" if norm == "agent_mix" else norm
    autostart = "1" if src_param in ("agent", "mic") else "0"
    return f"http://localhost:{port}/subtitle?source={src_param}&autostart={autostart}"


def open_subtitle_window(url: str, *, app_mode: bool = True) -> None:
    """优先使用独立桌面应用窗口打开字幕页面。"""
    if app_mode:
        browser = find_app_browser()
        if browser:
            try:
                subprocess.Popen([browser, f"--app={url}", "--new-window"])
                return
            except OSError:
                pass
    webbrowser.open(url)


def terminate_process_tree(proc: subprocess.Popen | None) -> None:
    """优雅终止并回收整棵托管子进程树，防止 Windows venv 存根先退出留下残留推理进程。"""
    if proc is None or proc.poll() is not None:
        return
    if is_windows():
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=8,
            )
            proc.wait(timeout=3)
            return
        except Exception:
            pass
    try:
        proc.terminate()
        proc.wait(timeout=4)
        return
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


class DesktopApp:
    """Own only the child processes started by this application instance."""

    def __init__(self, force_setup=False, initial_dir=None):
        self.default_dir = Path(initial_dir).resolve() if initial_dir else recommended_default_install_dir()
        self.existing_cfg = (load_portable_config(self.default_dir) if initial_dir
                             else detect_existing_installation())
        if self.existing_cfg and self.existing_cfg.get("portable_mode") and initial_dir:
            self.existing_cfg.update(install_dir=str(self.default_dir), data_dir=str(self.default_dir))
        self._set_config(self.existing_cfg)
        self.identity = hashlib.sha256(str(self.install_dir).casefold().encode()).hexdigest()[:24]
        self.origin = self.session = ""
        self._lock = threading.RLock()
        self._commands = threading.RLock()
        self._server_proc = self._agent_proc = None
        self._sub_port = 0
        self._cookie = self._bearer = ""
        self._audio_source = "agent_mix"
        self._audio_state = "idle"
        self._audio_message = ""
        self._audio_inputs = {}
        self._audio_finished = threading.Event()
        self._audio_finished.set()
        self._audio_result = None
        self._closing = False
        self._activated = False
        self._force_setup = force_setup
        self._logs = deque(maxlen=40)
        self._progress = 0
        self._phase = "setup"
        self._message = ""
        self._revision = 0
        self._worker = None
        self.configured, self.missing = web_setup.ready(self.existing_cfg)
        if self.configured and not force_setup:
            self._phase = "stopped"
        elif self.existing_cfg and self.missing:
            self._message = "请先补齐" + "、".join(self.missing)

    def _set_config(self, cfg):
        self.existing_cfg = cfg
        self.form = web_setup.defaults(cfg, self.default_dir)
        self.install_dir = Path(self.form["install_dir"]).resolve()
        self.data_dir = Path(self.form["data_dir"] or self.install_dir).resolve()

    def page(self):
        source = (BUNDLE_DIR / "subtitle.html").read_text(encoding="utf-8")
        return source.replace("<head>", '<head><meta name="caption-host" content="local">', 1).encode()

    @property
    def installing(self):
        return self._phase == "installing"

    def _report(self, text, phase=None):
        with self._lock:
            if phase:
                self._phase = phase
            self._message = text
            if text and (not self._logs or self._logs[-1] != text):
                self._logs.append(text)

    def _on_progress(self, fraction, text):
        with self._lock:
            self._progress = max(0, min(100, round(fraction * 100)))
            self._report(text)

    def state(self):
        with self._lock:
            cfg = self.existing_cfg or {}
            return {"phase": self._phase, "configured": self.configured,
                    "progress": self._progress, "message": self._message,
                    "revision": self._revision, "form": self.form.copy(),
                    "port": self._sub_port if self._phase == "ready" else 0,
                    "audio": self._audio_state, "audio_message": self._audio_message,
                    "audio_inputs": self._audio_inputs.copy(),
                    "models": {k: cfg.get(k) for k in ("tier", "refine_tier", "asr_model")},
                    "logs": list(self._logs)}

    def _resolve_target_python(self) -> str:
        for subpath in ((".venv/Scripts/python.exe", "runtime/python.exe") if is_windows()
                        else (".venv/bin/python", "runtime/bin/python")):
            local = self.install_dir / subpath
            if local.is_file():
                return str(local)
        saved = (self.existing_cfg or {}).get("python_exe")
        if saved and Path(saved).is_file():
            return str(saved)
        py_exe, _, _ = find_best_python(self.install_dir)
        if py_exe:
            return py_exe
        raise RuntimeError("运行环境不完整，请在设置中检查运行环境。")

    def _service_env(self) -> dict[str, str]:
        env = os.environ.copy()
        local = read_env_dict(self.install_dir / ".env")
        env.update(local)
        cfg = self.existing_cfg or {}
        # Only pass the selected live preset to this child process.
        env["FAST_LIVE"] = "1" if cfg.get("quality_preset") == "fast" else "0"
        env["SHISHIZIMU_HOME"] = str(self.install_dir)
        env["PYTHONIOENCODING"] = "utf-8"
        if cfg.get("portable_mode") or not env.get("MODELS_DIR"):
            env["MODELS_DIR"] = str(self.data_dir / "models")
        if cfg.get("portable_mode") or not env.get("EXPORT_DIR"):
            env["EXPORT_DIR"] = str(self.data_dir / "exports")
        if cfg.get("portable_mode") or not env.get("HF_HOME"):
            env["HF_HOME"] = str(self.data_dir / "models" / ".cache" / "huggingface")
        if cfg.get("portable_mode") or "HF_HOME" in local:
            env["HF_HUB_CACHE"] = str(Path(env["HF_HOME"]) / "hub")
        # A copied offline bundle needs no machine-specific .env.
        for field in ("asr_model", "asr_lang", "target_lang", "refine_tier"):
            if field in cfg and field.upper() not in local:
                env[field.upper()] = str(cfg[field])
        for field, key in (("asr_refine", "ASR_REFINE"), ("denoise", "AUDIO_DENOISE")):
            if field in cfg and key not in local:
                env[key] = "1" if cfg[field] else "0"
        tier = env.get("REFINE_TIER")
        if tier in ("1.5b", "3b") and not env.get("REFINE_MODEL"):
            env["REFINE_MODEL"] = f"qwen2.5-{tier}-instruct"
        bin_dir = self.install_dir / "bin"
        if bin_dir.is_dir():
            env["PATH"] = os.pathsep.join([str(bin_dir), env.get("PATH", "")])
        return env

    def _read_server(self, proc, env):
        assert proc.stdout is not None
        port = None
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").strip()
            with self._lock:
                if self._server_proc is not proc:
                    continue
                found = re.search(r"^\[wait\] subtitle service on :(\d+)", line)
                if found:
                    port = int(found.group(1))
                    self._report("正在加载语音识别模型…")
                elif line.startswith("[wait] MT engine"):
                    self._report("正在加载离线翻译模型…")
                elif line.startswith("[ok]   MT engine"):
                    self._report("正在准备语音和润色服务…")
                elif line == "=== READY ===" and port:
                    self._sub_port = port
                    self._bearer = env.get("ACCESS_TOKEN", "")
                    self._cookie = ""
                    self._report("字幕服务已就绪", "ready")
                elif line.startswith("[error]"):
                    self._logs.append("引擎启动失败，请检查模型和运行环境。")
        proc.wait()
        with self._lock:
            if self._server_proc is not proc:
                return
            self._server_proc = None
            self._sub_port = 0
            self._report("字幕服务意外停止，请重试或检查运行环境。", "failed")
            agent = self._agent_proc
            if agent and agent.stdin:
                try:
                    agent.stdin.close()
                except OSError:
                    pass

    def _start_service(self):
        with self._lock:
            if self._closing or self._server_proc is not None:
                return
            if not self.configured:
                raise AppError("请先完成配置。")
            self._report("正在启动本地服务…", "starting")
            try:
                env = self._service_env()
                env.update(HOST="127.0.0.1", SHISHIZIMU_WEB_ORIGIN=self.origin,
                           SHISHIZIMU_WEB_SESSION=self.session)
                args = [self._resolve_target_python(), "-u", str(self.install_dir / "start.py")]
                tier = self.existing_cfg.get("tier")
                if tier in ("1.8b", "7b"):
                    args.extend(["--tier", tier])
                proc = subprocess.Popen(args, cwd=str(self.install_dir), stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, env=env, creationflags=_NO_WINDOW)
                self._server_proc = proc
                threading.Thread(target=self._read_server, args=(proc, env), daemon=True).start()
            except (OSError, RuntimeError):
                self._report("未能启动本地引擎，请检查配置或修复环境。", "failed")

    def forward(self, method, path, body=None):
        with self._lock:
            if self._phase != "ready" or not self._sub_port:
                raise AppError("正在准备字幕服务。", 503)
            port, cookie, bearer = self._sub_port, self._cookie, self._bearer
        if (method == "POST" or path == "/export/defaults") and not (cookie or bearer):
            _, _, cookie = local_request(port, "GET", "/subtitle")
            with self._lock:
                if port == self._sub_port:
                    self._cookie = cookie
        status, content, _ = local_request(port, method, path, body, cookie=cookie, bearer=bearer,
                                           timeout=180 if path.startswith("/export") else 8)
        return status, content

    def _check_idle(self):
        if self._agent_proc is not None:
            raise AppError("请先停止电脑收音，等末句翻译完成。")
        if self._phase == "ready":
            code, data = self.forward("GET", "/health")
            if code != 200 or json.loads(data).get("sessions", 0):
                raise AppError("仍有收音会话，请先停止收音并等待收尾。")

    def _start_agent_if_needed(self):
        if self._audio_source != "agent_mix" or self._agent_proc is not None:
            return
        cmd = [self._resolve_target_python(), "-u", str(self.install_dir / "audio_agent.py"),
               "--url", f"ws://127.0.0.1:{self._sub_port}/asr?mode=full", "--managed"]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, cwd=str(self.install_dir),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=self._service_env(), creationflags=_NO_WINDOW)
        self._agent_proc = proc
        self._audio_state, self._audio_message = "starting", "正在连接电脑声音和麦克风…"
        self._audio_inputs = {}
        self._audio_result = None
        self._audio_finished = threading.Event()
        threading.Thread(target=DesktopApp._read_agent, args=(self, proc, self._audio_finished),
                         daemon=True).start()

    def _read_agent(self, proc, finished):
        confirmed = False
        last_warning = ""
        try:
            for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").strip()
                if line == "=== AUDIO DRAINED ===":
                    confirmed = True
                elif line.startswith("[警告] 仍有"):
                    last_warning = line[:80]
                elif line.startswith(_INPUT_PREFIX):
                    states = _input_status(line)
                    with self._lock:
                        if states and self._agent_proc is proc and self._audio_state == "recording":
                            self._audio_inputs = states
                            self._audio_message = _input_warning(states)
                elif line.startswith("[采集]"):
                    with self._lock:
                        if self._agent_proc is proc and self._audio_state == "starting":
                            self._audio_state = "recording"
                            self._audio_message = ("麦克风不可用，仅采集电脑声音。" if "source=system" in line else "")
            code = proc.wait()
            with self._lock:
                if self._agent_proc is proc:
                    ok = code == 0 and confirmed
                    self._audio_result = ok
                    self._agent_proc = None
                    self._audio_state = "idle" if ok else "error"
                    self._audio_inputs = {}
                    self._audio_message = last_warning if ok else "收音中断或未收到末句确认，请检查音频设备和最后几条字幕。"
        finally:
            finished.set()

    def _stop_audio(self):
        with self._lock:
            proc = self._agent_proc
            if proc is None:
                if self._audio_state == "error":
                    raise AppError(self._audio_message)
                return
            finished = self._audio_finished
            self._audio_state = "stopping"
            self._audio_inputs = {}
            self._audio_message = ""
            try:
                if proc.stdin:
                    proc.stdin.close()
            except OSError:
                pass
        if not finished.wait(35):
            raise AppError("收音仍在收尾。请稍后重试，未切换音源。")
        if not self._audio_result:
            raise AppError(self._audio_message or "收音未正常结束，未切换音源。")

    def _stop_service(self):
        with self._lock:
            proc, self._server_proc = self._server_proc, None
            self._sub_port = 0
            self._cookie = self._bearer = ""
            self._audio_state, self._audio_message = "idle", ""
            self._audio_inputs = {}
        terminate_process_tree(proc)

    def _apply(self, form, repair):
        try:
            self._stop_service()
            result = web_setup.apply(form, repair=repair, log=self._setup_log, progress=self._on_progress)
            ready, missing = web_setup.ready(result)
            with self._lock:
                self._set_config(result)
                self._revision += 1
                self.configured, self.missing = ready, missing
            if not ready:
                self._report("仍需补齐" + "、".join(missing), "failed")
                return
            self._start_service()
        except Exception as exc:
            self._report(f"配置未完成（{type(exc).__name__}），请检查目录、磁盘和下载通道后重试。", "failed")

    def _setup_log(self, text):
        # Do not expose shell invocations, environment variables or model-server output.
        if text.startswith(("[下载进度]", "[测速]", "[安装进度]")):
            with self._lock:
                self._logs.append(text.split("http", 1)[0][:150])

    def command(self, action, data):
        if action == "probe":
            if self.installing:
                raise AppError("正在配置，请稍候。")
            return web_setup.probe(web_setup.validate(data))
        if action == "pick":
            return {"path": web_setup.pick_folder(data.get("path"), self.install_dir)}
        if action == "open":
            path = self.data_dir / "exports" if data.get("folder") == "exports" else self.install_dir
            open_directory(path)
            return {"ok": True}
        if action == "shortcut":
            exe = self.install_dir / EXE_NAME
            if not exe.is_file():
                raise AppError("请先完成安装。")
            create_shortcut(exe, name=APP_DISPLAY_NAME, working_dir=self.install_dir,
                            icon_path=self.install_dir / "assets/app_icon.ico")
            return {"ok": True}
        with self._commands:
            if self._closing:
                raise AppError("应用正在退出。")
            if action == "connect":
                launch = not self._activated and not self._force_setup and self.configured
                self._activated = True
                if launch:
                    self._start_service()
                return {**self.state(), "auto_start": launch}
            if self.installing or (self._phase == "starting" and action != "exit"):
                raise AppError("正在启动或安装，请稍候。")
            if action == "start":
                self._start_service()
            elif action == "audio/start":
                if self._phase != "ready":
                    raise AppError("请等服务启动完成。")
                self._check_idle()
                with self._lock:
                    self._start_agent_if_needed()
            elif action == "audio/stop":
                self._stop_audio()
            elif action in ("apply", "repair"):
                form = web_setup.validate(data)
                if action == "apply" and self.configured and form == self.form:
                    if self._phase != "ready":
                        self._start_service()
                    return self.state()
                self._check_idle()
                self._progress = 0
                self._report("正在检查安装目录和模型…", "installing")
                self._worker = threading.Thread(target=self._apply, args=(form, action == "repair"), daemon=True)
                self._worker.start()
            elif action == "exit":
                self._check_idle()
                self._closing = True
            else:
                raise AppError("无此操作。", 404)
            return self.state()

    def close(self):
        with self._commands:
            self._closing = True
            try:
                if self._agent_proc is not None:
                    self._stop_audio()
            except AppError:
                terminate_process_tree(self._agent_proc)
            self._stop_service()
            terminate_active_setup_procs()

    def run(self, *, open_browser=True):
        # A second open for the same installation attaches to the existing controller.
        for port in range(17861, 17881):
            try:
                host = WebHost(self, port)
                break
            except OSError:
                try:
                    _, payload, _ = local_request(port, "GET", "/app/id", timeout=.35)
                    if json.loads(payload).get("app") == self.identity:
                        if open_browser:
                            suffix = "?setup=1" if self._force_setup else ""
                            open_subtitle_window(f"http://127.0.0.1:{port}/subtitle{suffix}")
                        return
                except (OSError, ValueError, AttributeError):
                    continue
        else:
            host = WebHost(self)
        host.timeout = .35
        try:
            if open_browser:
                open_subtitle_window(host.origin + "/subtitle")
            while not host.should_close():
                host.handle_request()
        finally:
            host.ending.set()
            host.server_close()
            self.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=f"{APP_DISPLAY_NAME} 桌面程序")
    ap.add_argument("--setup", action="store_true", help="在字幕窗口直接打开配置向导")
    ap.add_argument("--install-dir", default="", help="指定安装目录")
    ap.add_argument("--no-browser", action="store_true", help="只启动本机控制服务，供无头测试使用")
    ap.add_argument("--check", action="store_true", help="仅检查当前配置是否完成并输出 JSON")
    args = ap.parse_args()

    if args.check:
        app = DesktopApp(initial_dir=args.install_dir or None)
        print(json.dumps({
            "install_dir": str(app.install_dir),
            "configured": app.configured,
            "missing": app.missing,
        }, ensure_ascii=False, indent=2))
        if not app.configured:
            raise SystemExit(2)
        return

    app = DesktopApp(force_setup=args.setup, initial_dir=args.install_dir or None)
    app.run(open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
