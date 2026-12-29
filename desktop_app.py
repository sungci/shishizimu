"""Desktop entry point. Run setup, meeting controls and captions in one local web window."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path

from core import APP_DISPLAY_NAME, EXE_NAME
from core.audio_diag import AudioDiagnostics, STARTUP_IDS
from core import web_setup
from core.exporter import open_directory
from core.paths import BUNDLE_DIR, is_windows
from core.portable import (
    default_install_dir, detect_existing_installation, find_best_python,
    load_portable_config,
    terminate_active_setup_procs,
)
from core.shortcut import create_shortcut
from core.web_host import AppError, WebHost, local_request
from core.web_setup import read_env_dict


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


class _PreparedAudio:
    """One unused process with no audio device, session or socket."""
    def __init__(self, proc, env, expire):
        self.proc = proc
        self.env = env
        self.started = time.monotonic_ns()
        self.ready = False
        self.timer = threading.Timer(90, expire, args=(self,))
        self.timer.daemon = True

    def dispatch(self, port):
        try:
            self.proc.stdin.write(f"START {port}\n".encode("ascii"))
            self.proc.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def close(self):
        self.timer.cancel()
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=.3)
        except subprocess.TimeoutExpired:
            terminate_process_tree(self.proc)


class DesktopApp:
    """Own only the child processes started by this application instance."""

    def __init__(self, force_setup=False, initial_dir=None):
        self._started_ns = time.monotonic_ns()
        self._prepared = None
        self._audio_request_ns = None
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
        self._diag = AudioDiagnostics("controller", self.data_dir / "logs" if self.data_dir.is_dir() else "")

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
        env["CAPTION_DIAG_DIR"] = str(self.data_dir / "logs")
        if cfg.get("portable_mode") or not env.get("MODELS_DIR"):
            env["MODELS_DIR"] = str(self.data_dir / "models")
        if cfg.get("portable_mode") or not env.get("EXPORT_DIR"):
            env["EXPORT_DIR"] = str(self.data_dir / "exports")
        if cfg.get("portable_mode"):
            env["LIVE_JOURNAL_FILE"] = str(self.data_dir / "exports" / ".live_session.jsonl")
        if cfg.get("portable_mode") or not env.get("HF_HOME"):
            env["HF_HOME"] = str(self.data_dir / "models" / ".cache" / "huggingface")
        if cfg.get("portable_mode") or "HF_HOME" in local:
            env["HF_HUB_CACHE"] = str(Path(env["HF_HOME"]) / "hub")
        # A copied offline bundle needs no machine-specific .env.
        for field in ("asr_model", "asr_lang", "target_lang", "refine_tier"):
            if field in cfg and field.upper() not in local:
                env[field.upper()] = str(cfg[field])
        env.update(ASR_LANG="auto", ASR_REFINE="0", REFINE_TIER="none", REFINE_URL="")
        profile = cfg.get("custom_asr")
        env["ASR_AUTO"] = "1" if profile == "auto" else "0"
        env["ASR_TWO_INPUTS"] = "0" if cfg.get("audio_source") == "mic" or cfg.get("channel_mode") == "mix" else "1"
        env["CHANNEL_MODE"] = cfg.get("channel_mode", "auto")
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        if profile not in web_setup.xasr.MODELS:
            profile = cfg.get("asr_model")
        env["ASR_MODEL"] = profile if profile in web_setup.xasr.MODELS else web_setup.xasr.DEFAULT
        if "target_lang" in cfg:
            env["TARGET_LANG"] = cfg["target_lang"]
        if "denoise" in cfg:
            env["AUDIO_DENOISE"] = "1" if cfg["denoise"] else "0"
        bin_dir = self.install_dir / "bin"
        if bin_dir.is_dir():
            env["PATH"] = os.pathsep.join([str(bin_dir), env.get("PATH", "")])
        return env

    def _startup(self, stage, *, since=None, stage_ms=None):
        now = time.monotonic_ns()
        elapsed = (now - self._started_ns) // 1_000_000
        if stage_ms is None:
            stage_ms = (now - since) // 1_000_000 if since is not None else elapsed
        self._diag("startup", stage_id=STARTUP_IDS[stage], elapsed_ms=elapsed, stage_ms=stage_ms)

    def _child_startup(self, line):
        # Never persist or display arbitrary model stdout, including on parse errors.
        payload = line.partition("[startup] ")[2]
        if not payload or len(payload) > 256:
            return
        try:
            data = json.loads(payload)
        except ValueError:
            return
        if isinstance(data, dict):
            stage, ms = data.get("stage"), data.get("elapsed_ms")
            if (isinstance(stage, str) and stage.startswith(("server_", "launcher_"))
                    and stage in STARTUP_IDS and type(ms) is int and 0 <= ms <= 86_400_000):
                self._startup(stage, stage_ms=ms)
                return stage

    def _read_server(self, proc, env):
        assert proc.stdout is not None
        with self._lock:
            if self._server_proc is proc:
                self._prepare_audio()
        port = None
        mt_ready = sub_ready = False
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").strip()
            with self._lock:
                if self._server_proc is not proc:
                    continue
                if "[startup] " in line:
                    stage = self._child_startup(line)
                    if stage == "launcher_sub_ready":
                        sub_ready = True
                        if not mt_ready:
                            self._report("正在加载离线翻译模型…")
                    elif stage == "launcher_fallback":
                        mt_ready = sub_ready = False
                        port = None
                    continue
                found = re.search(r"^\[wait\] subtitle service on :(\d+)", line)
                if found:
                    port = int(found.group(1))
                    self._report("正在加载语音识别模型…" if mt_ready else "正在准备语音识别和离线翻译…")
                elif line.startswith("[wait] MT engine"):
                    self._report("正在加载离线翻译模型…")
                elif line.startswith("[ok]   MT engine"):
                    mt_ready = True
                    if not sub_ready:
                        self._report("正在准备中英流式识别…")
                elif line == "=== READY ===" and port:
                    self._sub_port = port
                    self._bearer = env.get("ACCESS_TOKEN", "")
                    self._cookie = ""
                    self._startup("service_ready")
                    self._report("字幕服务已就绪", "ready")
                elif line.startswith("[error]"):
                    self._logs.append("引擎启动失败，请检查模型和运行环境。")
        code = proc.wait()
        self._diag("service_exit", exit_code=code, close_requested=self._closing)
        with self._lock:
            if self._server_proc is not proc:
                return
            self._server_proc = None
            self._discard_prepared()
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
            self._startup("desktop_start")
            self._report("正在启动本地服务…", "starting")
            try:
                env = self._service_env()
                env.update(HOST="127.0.0.1", SHISHIZIMU_WEB_ORIGIN=self.origin,
                           SHISHIZIMU_WEB_SESSION=self.session)
                args = [self._resolve_target_python(), "-B", "-u", str(self.install_dir / "start.py")]
                tier = self.existing_cfg.get("tier")
                if tier in ("1.8b", "7b"):
                    args.extend(["--tier", tier])
                proc = subprocess.Popen(args, cwd=str(self.install_dir), stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, env=env, creationflags=_NO_WINDOW)
                self._server_proc = proc
                self._startup("launcher_spawn")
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
                                           timeout=180 if path.startswith("/export") else 60 if path == "/config" else 8)
        return status, content

    def _check_idle(self):
        if self._agent_proc is not None:
            raise AppError("请先停止电脑收音，等末句翻译完成。")
        if self._phase == "ready":
            code, data = self.forward("GET", "/health")
            if code != 200 or json.loads(data).get("sessions", 0):
                raise AppError("仍有收音会话，请先停止收音并等待收尾。")

    def _agent_env(self):
        env = self._service_env()
        env.pop("CAPTION_RESUME_INPUTS", None)
        return env

    def _spawn_agent(self, env, *args):
        cmd = [self._resolve_target_python(), "-B", "-u", str(self.install_dir / "audio_agent.py"),
               "--managed", *args]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, cwd=str(self.install_dir),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=env, creationflags=_NO_WINDOW)

    def _prepare_audio(self):
        # Called under _lock. Never start a recorder for browser / mic capture.
        if (not is_windows() or self.form.get("audio_source") != "agent_mix"
                or self._prepared or self._agent_proc or self._closing
                or self._phase not in ("starting", "ready")):
            return
        try:
            env = self._agent_env()
            proc = self._spawn_agent(env, "--prewarm")
            slot = self._prepared = _PreparedAudio(proc, env, self._expire_prepared)
            self._startup("prewarm_spawn")
            slot.timer.start()
            threading.Thread(target=self._watch_prepared, args=(slot,), daemon=True).start()
        except (OSError, RuntimeError) as exc:
            self._discard_prepared()
            self._diag("startup", stage_id=STARTUP_IDS["prewarm_spawn"], ok=False, error=exc)

    def _watch_prepared(self, slot):
        # Only this reader consumes stdout before the hand-off to _read_agent.
        ready = any(raw.strip() == b"=== AUDIO PREPARED ===" for raw in slot.proc.stdout)
        with self._lock:
            if self._prepared is not slot and self._agent_proc is not slot.proc:
                return
            if ready:
                slot.ready = True
                self._startup("prewarm_ready", since=slot.started)
            if self._prepared is slot:
                if not ready:
                    self._discard_prepared()
                return
            # An early user request claimed the still-importing child. Recheck
            # ownership and cancellation before granting access to audio devices.
            finished = self._audio_finished
            if self._audio_state == "starting" and self._phase == "ready" and not self._closing:
                if ready and slot.dispatch(self._sub_port):
                    self._startup("audio_dispatch", since=self._audio_request_ns)
                else:
                    slot.close()
                    self._agent_proc = None
                    try:
                        self._start_agent_if_needed()
                    except (OSError, RuntimeError):
                        self._agent_proc = slot.proc
                    else:
                        finished.set()
                        return
            elif self._audio_state == "stopping":
                slot.close()
                self._agent_proc = None
                self._audio_state, self._audio_result = "idle", True
                finished.set()
                return
        self._read_agent(slot.proc, finished)

    def _expire_prepared(self, slot):
        with self._lock:
            if self._prepared is slot:
                self._discard_prepared()

    def _discard_prepared(self):
        if self._prepared:
            slot, self._prepared = self._prepared, None
            slot.close()

    def _claim_prepared(self, env):
        slot, self._prepared = self._prepared, None
        if not slot:
            return None
        slot.timer.cancel()
        if (slot.env == env and slot.proc.poll() is None
                and (not slot.ready or slot.dispatch(self._sub_port))):
            return slot
        slot.close()
        return None

    def _start_agent_if_needed(self, *, resume=""):
        if self._audio_source != "agent_mix" or self._agent_proc is not None:
            return
        env = self._agent_env()
        if resume:
            env["CAPTION_RESUME_INPUTS"] = resume
        slot = self._claim_prepared(env)
        proc = slot.proc if slot else self._spawn_agent(
            env, "--url", f"ws://127.0.0.1:{self._sub_port}/asr?mode=full")
        self._agent_proc = proc
        self._audio_state, self._audio_message = "starting", "正在连接电脑声音和麦克风…"
        self._audio_inputs = {}
        self._audio_result = None
        self._last_input_report = time.monotonic()
        self._audio_finished = threading.Event()
        if not slot or slot.ready:
            self._startup("audio_dispatch", since=self._audio_request_ns)
            threading.Thread(target=DesktopApp._read_agent, args=(self, proc, self._audio_finished),
                             kwargs={"retry": not resume}, daemon=True).start()
        threading.Thread(target=DesktopApp._monitor_agent, args=(self, proc, self._audio_finished),
                         daemon=True).start()

    def _monitor_agent(self, proc, finished):
        # A native recorder can block forever without raising or returning PCM.
        # Monitor progress, not signal level. Leave time for the 30s final drain.
        while not finished.wait(2):
            with self._lock:
                if self._agent_proc is not proc:
                    return
                limit = 16 if self._audio_state == "recording" else 40
                if time.monotonic() - self._last_input_report < limit:
                    continue
                self._diag("monitor_timeout", threshold_ms=limit * 1000)
                self._logs.append("采集进程长时间无响应，正在释放音频设备。")
                try:
                    proc.terminate()
                except OSError:
                    pass
                return

    def _recover_agent(self, proc, fingerprint):
        # Reserve the old slot while its socket drains. Stop/exit can still
        # cancel recovery, including while the health check is in progress.
        with self._lock:
            if (self._agent_proc is not proc or self._audio_state != "recording"
                    or self._closing or self._phase != "ready"):
                return False
            self._audio_state = "starting"
            self._audio_inputs = {}
            self._audio_message = "收音中断，正在重新连接原设备…"
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                code, data = self.forward("GET", "/health")
                if code != 200:
                    return False
                health = json.loads(data)
            except (OSError, ValueError, AppError, http.client.HTTPException):
                return False
            with self._lock:
                if (self._agent_proc is not proc or self._audio_state != "starting"
                        or self._closing or self._phase != "ready"):
                    return False
                if health.get("sessions") == 0 and not health.get("desktop_audio"):
                    self._agent_proc = None
                    self._audio_request_ns = time.monotonic_ns()
                    self._diag("retry_start")
                    try:
                        self._start_agent_if_needed(resume=fingerprint)
                    except (OSError, RuntimeError):
                        self._agent_proc = proc
                        self._diag("retry_failed")
                        return False
                    self._logs.append("收音意外中断，已尝试重连原设备，请检查中断处的字幕。")
                    return True
            time.sleep(.25)
        return False

    def _read_agent(self, proc, finished, retry=True):
        confirmed = False
        last_warning = fingerprint = ""
        try:
            for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").strip()
                if re.fullmatch(r"=== AUDIO DEVICES === [a-f0-9]{64}", line):
                    fingerprint = line[-64:]
                elif line == "=== AUDIO DRAINED ===":
                    confirmed = True
                elif line.startswith("[警告] 仍有"):
                    last_warning = line[:80]
                elif line.startswith(_INPUT_PREFIX) or line == "=== AUDIO ALIVE ===":
                    states = _input_status(line) if line.startswith(_INPUT_PREFIX) else None
                    with self._lock:
                        if self._agent_proc is proc and self._audio_state == "recording":
                            self._last_input_report = time.monotonic()
                            if states:
                                self._audio_inputs = states
                                self._audio_message = _input_warning(states)
                elif line.startswith("[采集]"):
                    with self._lock:
                        if self._agent_proc is proc and self._audio_state == "starting":
                            self._audio_state = "recording"
                            self._startup("audio_active", since=self._audio_request_ns)
                            self._diag("process_start", resumed=not retry)
                            self._last_input_report = time.monotonic()
                            self._audio_message = ("麦克风不可用，仅采集电脑声音。" if "source=system" in line else "")
            code = proc.wait()
            self._diag("process_exit", exit_code=code, confirmed=confirmed, resumed=not retry,
                       close_requested=self._audio_state == "stopping")
            if retry and fingerprint and not confirmed and self._recover_agent(proc, fingerprint):
                return
            with self._lock:
                if self._agent_proc is proc:
                    ok = code == 0 and confirmed
                    self._audio_result = ok
                    self._agent_proc = None
                    self._audio_state = "idle" if ok else "error"
                    self._audio_inputs = {}
                    self._audio_message = last_warning if ok else "收音中断，请检查设备并点击「开始字幕」重试。末句可能不完整。"
                    if not ok:
                        self._logs.append(f"采集异常退出（{code}），请检查音频设备及最后几句字幕。")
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
            self._diag("user_stop", close_requested=self._closing)
            self._last_input_report = time.monotonic()
            self._audio_inputs = {}
            self._audio_message = ""
            try:
                if proc.stdin:
                    proc.stdin.close()
            except OSError:
                pass
        if not finished.wait(35):
            self._diag("drain_timeout")
            raise AppError("收音仍在收尾。请稍后重试，未切换音源。")
        if not self._audio_result:
            raise AppError(self._audio_message or "收音未正常结束，未切换音源。")

    def _stop_service(self):
        with self._lock:
            self._discard_prepared()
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
                requested = time.monotonic_ns()
                self._check_idle()
                with self._lock:
                    if self._phase != "ready" or self._closing:
                        raise AppError("请等服务启动完成。")
                    self._audio_request_ns = requested
                    self._startup("audio_request", since=requested)
                    self._start_agent_if_needed()
            elif action == "audio/stop":
                self._stop_audio()
                with self._lock:
                    self._prepare_audio()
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
            self._diag("app_exit", close_requested=host.ending.is_set())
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
