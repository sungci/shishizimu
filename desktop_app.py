"""「实时字幕 1.2.0」Windows 桌面客户端主程序（前置配置 + 一键确认进入字幕）。

产品体验原则：
  1. 所有环境安装、语音识别语种/质量、翻译目标、降噪与收音设置均前置在配置页面一次完成；
  2. 环境扫描不展示繁琐硬件与工程参数，只给用户明确结论：「已完成 / 未完成」；
  3. 日常双击桌面快捷方式只需快速确认配置无误，一键（或自动）启动服务并直达字幕窗口。
"""
from __future__ import annotations

import argparse
import ctypes
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
import webbrowser

from core import EXE_NAME
from core.exporter import open_directory
from core.hardware import Hardware, detect
from core.portable import (
    APP_DISPLAY_NAME,
    AUDIO_SOURCE_CHOICES,
    normalize_audio_source,
    DOWNLOAD_SOURCE_CHOICES,
    QUALITY_PRESETS,
    REFINE_CHOICES,
    RefineCapability,
    _stream_cmd,
    default_install_dir,
    detect_existing_installation,
    detect_refine_capabilities,
    ensure_asr_model_cached,
    find_best_python,
    load_portable_config,
    probe_environment,
    quick_check_installation,
    resolve_quality_preset,
    run_auto_setup,
    save_portable_config,
    save_user_preferences,
    terminate_active_setup_procs,
)
from core.paths import BUNDLE_DIR, is_windows
from core.shortcut import create_shortcut

BG = "#101419"
CARD = "#1b222b"
CARD_ALT = "#222c37"
BORDER = "#343e4a"
FG = "#f2f5f8"
MUTED = "#b3bfcd"
PRIMARY = "#71e6ce"
PRIMARY_HOVER = "#96f4df"
INK = "#092923"
SUCCESS = PRIMARY
WARN = "#ffcd86"
DANGER = "#ff9c99"

ASR_LANG_LABELS: tuple[tuple[str, str], ...] = (
    ("auto", "中英自动识别（推荐）"),
    ("zh", "中文为主"),
    ("en", "英文为主"),
)

TARGET_LANG_LABELS: tuple[tuple[str, str], ...] = (
    ("双语互译", "中英双语互译（推荐）"),
    ("简体中文", "全部译为简体中文"),
    ("英语", "全部译为英语"),
    ("不翻译", "仅识别与润色（不翻译）"),
)

_PRESET_TO_ZH = {k: v for k, v in QUALITY_PRESETS}
_ZH_TO_PRESET = {v: k for k, v in QUALITY_PRESETS}
_AUDIO_TO_ZH = {k: v for k, v in AUDIO_SOURCE_CHOICES}
_ZH_TO_AUDIO = {v: k for k, v in AUDIO_SOURCE_CHOICES}
_ASR_LANG_TO_ZH = {k: v for k, v in ASR_LANG_LABELS}
_ZH_TO_ASR_LANG = {v: k for k, v in ASR_LANG_LABELS}
_TARGET_TO_ZH = {k: v for k, v in TARGET_LANG_LABELS}
_ZH_TO_TARGET = {v: k for k, v in TARGET_LANG_LABELS}
_REFINE_TO_ZH = {k: v for k, v in REFINE_CHOICES}
_ZH_TO_REFINE = {v: k for k, v in REFINE_CHOICES}
_DL_SOURCE_TO_ZH = {k: v for k, v in DOWNLOAD_SOURCE_CHOICES}
_ZH_TO_DL_SOURCE = {v: k for k, v in DOWNLOAD_SOURCE_CHOICES}


def _resolve_cfg_refine_tier(cfg: dict, env_vals: dict[str, str]) -> str:
    """Resolve effective built-in refine tier ('none'|'1.5b'|'3b') from portable.json/.env."""
    enabled = bool(cfg.get("asr_refine", env_vals.get("ASR_REFINE", "0") in ("1", "true", "True")))
    if not enabled:
        return "none"
    raw = str(cfg.get("refine_tier") or env_vals.get("REFINE_TIER") or "").strip().lower()
    if raw in ("1.5b", "3b"):
        return raw
    return "1.5b"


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


def enable_windows_dpi_awareness() -> None:
    """开启 Windows High-DPI 感知，避免高分屏模糊。"""
    if not is_windows():
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except Exception:
            pass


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


def window_layout(width: int, height: int, dpi: float) -> tuple[int, int, int, int]:
    """Keep the title bar, primary action and scrollable body within the screen."""
    scale = max(1.0, dpi / 96)
    w = min(round(850 * scale), max(300, width - round(48 * scale)))
    h = min(round(665 * scale), max(280, height - round(105 * scale)))
    return w, h, min(w, round(525 * scale)), min(h, round(370 * scale))


def _wrap(label: tk.Label) -> None:
    label.configure(justify="left", anchor="w", wraplength=320)
    label.bind("<Configure>", lambda e: label.configure(wraplength=max(60, e.width - 6)))


class DesktopApp:
    """实时字幕桌面端。首次配置后按偏好启动，运行时也可查看配置。"""

    def __init__(self, force_setup: bool = False, initial_dir: str | None = None) -> None:
        enable_windows_dpi_awareness()
        self.root = tk.Tk()
        self.root.title(APP_DISPLAY_NAME)
        self._scale = max(1., self.root.winfo_fpixels("1i") / 96)
        w, h, min_w, min_h = window_layout(self.root.winfo_screenwidth(), self.root.winfo_screenheight(),
                                            self.root.winfo_fpixels("1i"))
        self.root.geometry(f"{w}x{h}")
        self.root.minsize(min_w, min_h)
        self.root.bind("<MouseWheel>", self._on_wheel)
        self.root.bind("<FocusIn>", self._reveal_focus)
        self.root.bind("<Control-Return>", self._keyboard_start)
        self.root.configure(bg=BG)
        self._apply_icon()
        self._configure_ttk_style()

        self._ui_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self._server_proc: subprocess.Popen | None = None
        self._agent_proc: subprocess.Popen | None = None
        self._service_ready = False
        self._paused_view = None
        self._apply_after_stop: bool | None = None
        self._agent_stopping = False
        self._stop_after_audio = False
        self._quit_after_audio = False
        self._busy = False
        self._probe_seq = 0
        self._sub_port = "8000"
        self._active_view = ""
        self._canvas = None
        self._hw = None

        self.existing_cfg = detect_existing_installation()
        if initial_dir:
            p = Path(initial_dir).expanduser().resolve()
            loaded = load_portable_config(p)
            if loaded and (p / "03_server.py").is_file():
                self.existing_cfg = loaded

        self.container = tk.Frame(self.root, bg=BG)
        self.container.pack(fill="both", expand=True, padx=20, pady=16)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._drain_ui_queue)

        if not force_setup and self.existing_cfg is not None:
            self.show_launcher(self.existing_cfg, auto_start=True)
        else:
            self.show_setup_wizard()

    def _apply_icon(self) -> None:
        for base in (BUNDLE_DIR, Path(__file__).resolve().parent):
            ico = base / "assets" / "app_icon.ico"
            if ico.is_file():
                try:
                    self.root.iconbitmap(str(ico))
                    return
                except Exception:
                    pass

    def _configure_ttk_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Dark.Horizontal.TProgressbar",
            troughcolor=CARD_ALT,
            background=PRIMARY,
            bordercolor=BORDER,
            lightcolor=PRIMARY,
            darkcolor=PRIMARY,
        )

    def _clear_container(self) -> None:
        self._probe_seq += 1
        self._canvas = None
        for child in self.container.winfo_children():
            child.destroy()

    def _make_btn(self, parent, text: str, command, *, kind: str = "secondary", width: int = 0) -> tk.Button:
        bg_map = {
            "primary": (PRIMARY, INK, PRIMARY_HOVER),
            "success": ("#059669", "#ffffff", "#047857"),
            "danger": ("#472a31", DANGER, "#61333b"),
            "secondary": ("#293542", FG, "#354252"),
        }
        bg, fg, active = bg_map.get(kind, bg_map["secondary"])
        kw = {
            "text": text,
            "command": command,
            "bg": bg,
            "fg": fg,
            "activebackground": active,
            "activeforeground": fg,
            "highlightthickness": 2,
            "highlightcolor": "#a0ceff",
            "highlightbackground": bg,
            "takefocus": True,
            "relief": "flat",
            "bd": 0,
            "padx": 12,
            "pady": 8,
            "cursor": "hand2",
            "font": ("Microsoft YaHei UI", 9, "bold" if kind in ("primary", "success") else "normal"),
        }
        if width:
            kw["width"] = width
        button = tk.Button(parent, **kw)
        button.bind("<Return>", lambda e: button.invoke() if not e.state & 4 else None)
        return button

    def _keyboard_start(self, _event):
        if self._active_view == "launcher" and not self._busy:
            self.btn_start_srv.invoke()
        return "break"

    def _scroll_body(self):
        wrap = tk.Frame(self.container, bg=BG)
        wrap.pack(fill="both", expand=True)
        canvas = self._canvas = tk.Canvas(wrap, bg=BG, highlightthickness=0, bd=0, yscrollincrement=18)
        scrollbar = ttk.Scrollbar(wrap, orient="vertical", command=canvas.yview)
        body = tk.Frame(canvas, bg=BG)
        item = canvas.create_window((0, 0), window=body, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        body.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(item, width=e.width))
        return body

    def _on_wheel(self, event):
        if self._canvas and not isinstance(event.widget, (tk.Text, ttk.Combobox)):
            if self._canvas.yview() != (0., 1.):
                self._canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def _reveal_focus(self, event):
        canvas = self._canvas
        if canvas and str(event.widget).startswith(str(canvas) + "."):
            y = event.widget.winfo_rooty() - canvas.winfo_rooty()
            h = event.widget.winfo_height()
            if y < 0 or y + h > canvas.winfo_height():
                canvas.yview_scroll((y - 8) // 18, "units")

    def _make_card(self, parent, title: str) -> tk.Frame:
        outer = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        outer.pack(fill="x", pady=(0, 10))
        hdr = tk.Label(
            outer, text=title, bg=CARD, fg=PRIMARY,
            font=("Microsoft YaHei UI", 10, "bold"), anchor="w",
        )
        hdr.pack(fill="x", padx=16, pady=(10, 6))
        body = tk.Frame(outer, bg=CARD)
        body.pack(fill="x", padx=16, pady=(0, 12))
        return body

    # ------------------------------------------------------------------
    # 前置配置界面（环境安装 + 语音/翻译/模型一次配齐）
    # ------------------------------------------------------------------
    def _back_to_launcher(self) -> None:
        if self._busy:
            return
        if self._paused_view is None:
            self.show_launcher(self.existing_cfg)
            return
        self._probe_seq += 1
        self.container.destroy()
        self.container, self._canvas = self._paused_view
        self._paused_view = None
        self.container.pack(fill="both", expand=True, padx=20, pady=16)
        self._active_view = "launcher"
        if self._server_proc is None:
            self._reset_service_ui("服务已停止。可再次启动字幕。")

    def show_setup_wizard(self) -> None:
        if self._busy or self._active_view == "setup" or self._stop_after_audio:
            return
        # Keep the live controls intact. Opening settings must not tear down
        # the capture session or discard process events while the user edits.
        if self._server_proc is not None:
            self._paused_view = self.container, self._canvas
            self.container.pack_forget()
            self.container = tk.Frame(self.root, bg=BG)
            self.container.pack(fill="both", expand=True, padx=20, pady=16)
        self._clear_container()
        self._active_view = "setup"

        cfg = self.existing_cfg or {}
        default_inst = str(
            Path(cfg["install_dir"]) if cfg.get("install_dir") else recommended_default_install_dir()
        )
        env_vals = read_ui_env_settings(Path(default_inst))

        # 顶部栏 + 固定在底部的操作区，中间配置区自适应滚动（避免展开高级选项时进度条被挤出可视区）
        top = tk.Frame(self.container, bg=BG)
        top.pack(side="top", fill="x", pady=(0, 10))
        tk.Label(
            top, text="环境与字幕设置",
            bg=BG, fg=FG, font=("Microsoft YaHei UI", 15, "bold"),
        ).pack(side="left")
        if self.existing_cfg:
            self._make_btn(
                top, "返回首页",
                self._back_to_launcher,
            ).pack(side="right")

        foot_card = tk.Frame(self.container, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        foot_card.pack(side="bottom", fill="x", pady=(8, 0))
        f_inner = tk.Frame(foot_card, bg=CARD)
        f_inner.pack(fill="x", padx=16, pady=12)

        btn_bar = tk.Frame(f_inner, bg=CARD)
        btn_bar.pack(fill="x", pady=(0, 8))
        self.btn_install = self._make_btn(btn_bar, "一键完成配置", self._start_or_save_setup, kind="primary")
        self.btn_install.grid(row=0, column=0)
        if self._paused_view:
            tk.Label(top, text="查看配置不会中断会议", bg=BG, fg=MUTED,
                     font=("Microsoft YaHei UI", 9)).pack(side="right", padx=8)
        btn_bar.columnconfigure(2, weight=1)
        self.btn_repair = self._make_btn(btn_bar, "修复环境", self._force_reinstall)
        self.btn_repair.grid(row=0, column=1, padx=(8, 0))
        self.lbl_prog = tk.Label(btn_bar, text="设置完成后即可启动", bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9))
        self.lbl_prog.grid(row=0, column=2, padx=(12, 0), sticky="ew")
        _wrap(self.lbl_prog)

        self.progress_bar = ttk.Progressbar(f_inner, style="Dark.Horizontal.TProgressbar", maximum=100, value=0)
        self.progress_bar.pack(fill="x")

        body_parent = self._scroll_body()

        # 1. 配置状态横幅（不暴露复杂硬件与工程参数，只告知完成或未完成）
        status_card = tk.Frame(body_parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        status_card.pack(fill="x", pady=(0, 10))
        st_inner = tk.Frame(status_card, bg=CARD)
        st_inner.pack(fill="x", padx=16, pady=12)
        self.lbl_setup_dot = tk.Label(
            st_inner, text="● 正在检查本机配置状态...",
            bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 11, "bold"),
        )
        self.lbl_setup_dot.grid(row=0, column=0, sticky="w")
        st_inner.columnconfigure(0, weight=1)
        self.lbl_setup_desc = tk.Label(
            st_inner, text="正在确认必要运行组件与离线模型是否已就绪",
            bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9),
        )
        self.lbl_setup_desc.grid(row=1, column=0, sticky="ew")
        _wrap(self.lbl_setup_desc)
        self.btn_rescan = self._make_btn(st_inner, "重新检查", self._trigger_setup_probe)
        self.btn_rescan.grid(row=0, column=1, rowspan=2, padx=(10, 0))

        # 2. 前置语音、翻译与模型配置卡片
        pref_card = self._make_card(body_parent, "音频与翻译")

        cur_asr_lang = str(cfg.get("asr_lang") or env_vals["ASR_LANG"])
        cur_target = str(cfg.get("target_lang") or env_vals["TARGET_LANG"])
        raw_preset = str(cfg.get("quality_preset") or "balanced")
        cur_preset = "balanced" if raw_preset == "auto" else raw_preset
        cur_audio = normalize_audio_source(cfg.get("audio_source"))
        cur_denoise = bool(cfg.get("denoise", env_vals.get("AUDIO_DENOISE", "1") != "0"))
        cur_autolaunch = bool(cfg.get("auto_launch_subtitle", True))
        cur_refine_tier = _resolve_cfg_refine_tier(cfg, env_vals)

        self.var_asr_lang_zh = tk.StringVar(value=_ASR_LANG_TO_ZH.get(cur_asr_lang, ASR_LANG_LABELS[0][1]))
        self.var_target_zh = tk.StringVar(value=_TARGET_TO_ZH.get(cur_target, TARGET_LANG_LABELS[0][1]))
        self.var_preset_zh = tk.StringVar(value=_PRESET_TO_ZH.get(cur_preset, _PRESET_TO_ZH["balanced"]))
        self.var_audio_zh = tk.StringVar(value=_AUDIO_TO_ZH.get(cur_audio, AUDIO_SOURCE_CHOICES[0][1]))
        self.var_denoise = tk.BooleanVar(value=cur_denoise)
        self.var_autolaunch = tk.BooleanVar(value=cur_autolaunch)
        self.var_refine_zh = tk.StringVar(value=_REFINE_TO_ZH.get(cur_refine_tier, REFINE_CHOICES[0][1]))
        self._refine_cap: RefineCapability | None = None

        grid = tk.Frame(pref_card, bg=CARD)
        grid.pack(fill="x")
        grid.columnconfigure(1, weight=1)
        grid.columnconfigure(3, weight=1)

        cells = []

        def _combo_cell(r: int, c: int, label_txt: str, var: tk.StringVar, values: tuple[str, ...]):
            label = tk.Label(grid, text=label_txt, bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9))
            box = ttk.Combobox(grid, textvariable=var, values=values, state="readonly", width=1)
            cells.append((r, c, label, box))
            return box

        def arrange(event):
            single = event.width < 675 * self._scale
            grid.columnconfigure(3, weight=0 if single else 1)
            for r, c, label, box in cells:
                row, col = (r * 2 + c, 0) if single else (r, c * 2)
                label.grid(row=row, column=col, sticky="w", pady=5, padx=(0, 6))
                box.grid(row=row, column=col + 1, sticky="ew", pady=5, padx=(0, 14 if not single and c == 0 else 0))

        grid.bind("<Configure>", arrange)
        _combo_cell(0, 0, "识别语音：", self.var_asr_lang_zh, tuple(v for _, v in ASR_LANG_LABELS))
        target_box = _combo_cell(0, 1, "翻译结果：", self.var_target_zh, tuple(v for _, v in TARGET_LANG_LABELS))
        target_box.bind("<<ComboboxSelected>>", lambda _e: self._trigger_setup_probe())
        preset_box = _combo_cell(1, 0, "模型质量：", self.var_preset_zh, tuple(v for _, v in QUALITY_PRESETS))
        preset_box.bind("<<ComboboxSelected>>", self._on_preset_changed)
        _combo_cell(1, 1, "默认收音：", self.var_audio_zh, tuple(v for _, v in AUDIO_SOURCE_CHOICES))

        chk_row = tk.Frame(pref_card, bg=CARD)
        chk_row.pack(fill="x", pady=(6, 0))
        tk.Checkbutton(
            chk_row, text="开启智能降噪",
            variable=self.var_denoise,
            bg=CARD, fg=FG, selectcolor="#0f1520", activebackground=CARD, activeforeground=FG,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left", padx=(0, 18))
        tk.Checkbutton(
            chk_row, text="打开应用时直接启动字幕",
            variable=self.var_autolaunch,
            bg=CARD, fg=FG, selectcolor="#0f1520", activebackground=CARD, activeforeground=FG,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left")

        # 模型与算力具体规格参考框（随配置项动态更新，方便参考与微调）
        spec_box = tk.Frame(pref_card, bg=CARD_ALT, padx=10, pady=8)
        spec_box.pack(fill="x", pady=(8, 0))
        tk.Label(
            spec_box, text="模型与硬件",
            bg=CARD_ALT, fg=FG, anchor="w", font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(fill="x", pady=(0, 4))
        spec_grid = tk.Frame(spec_box, bg=CARD_ALT)
        spec_grid.pack(fill="x")
        spec_grid.columnconfigure(1, weight=1)
        self._spec_labels: dict[str, tk.Label] = {}
        for idx, key in enumerate(("语音识别模型：", "离线翻译模型：", "内置润色模型：", "运行算力环境：")):
            tk.Label(
                spec_grid, text=key, bg=CARD_ALT, fg=MUTED, width=14, anchor="w",
                font=("Microsoft YaHei UI", 8),
            ).grid(row=idx, column=0, sticky="w", pady=1)
            val_lbl = tk.Label(
                spec_grid, text="正在适配本机规格...", bg=CARD_ALT, fg=FG, anchor="w",
                font=("Microsoft YaHei UI", 8),
            )
            val_lbl.grid(row=idx, column=1, sticky="ew", pady=1)
            _wrap(val_lbl)
            self._spec_labels[key] = val_lbl
        self.lbl_hw_tip = tk.Label(
            spec_box, text="", bg=CARD_ALT, fg=MUTED, anchor="w", justify="left",
            wraplength=580, font=("Microsoft YaHei UI", 8),
        )
        self.lbl_hw_tip.pack(fill="x", pady=(4, 0))
        _wrap(self.lbl_hw_tip)

        # 条件化内置润色选项：仅当本机硬件支持双引擎并行时显现，无任何外部依赖
        self._pref_card_ref = pref_card
        self.refine_row = tk.Frame(pref_card, bg=CARD_ALT, padx=10, pady=8)
        tk.Label(self.refine_row, text="翻译前润色：", bg=CARD_ALT, fg=FG, font=("Microsoft YaHei UI", 9)).pack(side="left", padx=(0, 6))
        self.refine_box = ttk.Combobox(
            self.refine_row, textvariable=self.var_refine_zh,
            values=tuple(v for _, v in REFINE_CHOICES),
            width=34, state="readonly",
        )
        self.refine_box.pack(fill="x", padx=(0, 10))
        self.refine_box.bind("<<ComboboxSelected>>", lambda _e: self._trigger_setup_probe())
        self.lbl_refine_hint = tk.Label(self.refine_row, text="", bg=CARD_ALT, fg=MUTED, font=("Microsoft YaHei UI", 8))
        self.lbl_refine_hint.pack(fill="x")
        _wrap(self.lbl_refine_hint)

        # 3. 存放位置与可折叠高级选项
        loc_card = self._make_card(body_parent, "安装与存放目录")
        self.var_install_dir = tk.StringVar(value=default_inst)
        self.var_portable = tk.BooleanVar(value=bool(cfg.get("portable_mode", True)))
        self.var_data_dir = tk.StringVar(value=str(cfg.get("data_dir") or default_inst))
        raw_dl_source = str(cfg.get("download_source") or ("official" if cfg.get("mirror") is False else "auto"))
        if raw_dl_source not in _DL_SOURCE_TO_ZH:
            raw_dl_source = "auto"
        self.var_dl_source_zh = tk.StringVar(value=_DL_SOURCE_TO_ZH[raw_dl_source])
        self.var_custom_asr = tk.StringVar(value=str(cfg.get("custom_asr") or "auto"))
        self.var_custom_tier = tk.StringVar(value=str(cfg.get("custom_tier") or "auto"))

        dir_row = tk.Frame(loc_card, bg=CARD)
        dir_row.pack(fill="x", pady=(0, 6))
        tk.Label(dir_row, text="软件安装位置：", bg=CARD, fg=FG, width=13, anchor="w", font=("Microsoft YaHei UI", 9)).pack(side="left")
        tk.Entry(
            dir_row, textvariable=self.var_install_dir, bg="#0f1520", fg=FG, insertbackground=FG,
            relief="flat", highlightbackground=BORDER, highlightthickness=1, font=("Consolas", 9),
        ).pack(side="left", fill="x", expand=True, ipady=5, padx=(0, 8))
        self._make_btn(dir_row, "浏览…", self._pick_install_dir).pack(side="left")

        sub_row = tk.Frame(loc_card, bg=CARD)
        sub_row.pack(fill="x")
        tk.Checkbutton(
            sub_row, text="便携模式 · 模型与程序放在一起",
            variable=self.var_portable, command=self._sync_portable_mode,
            bg=CARD, fg=FG, selectcolor="#0f1520", activebackground=CARD, activeforeground=FG,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left")
        self._adv_open = False
        self.btn_adv_toggle = self._make_btn(sub_row, "▶ 高级选项", self._toggle_advanced)
        self.btn_adv_toggle.pack(side="right")

        self.adv_frame = tk.Frame(loc_card, bg=CARD_ALT, padx=12, pady=10)
        adv_r1 = tk.Frame(self.adv_frame, bg=CARD_ALT)
        adv_r1.pack(fill="x", pady=(0, 6))
        tk.Label(adv_r1, text="数据目录", bg=CARD_ALT, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        self._data_ent = tk.Entry(
            adv_r1, textvariable=self.var_data_dir, bg="#0f1520", fg=FG, insertbackground=FG,
            relief="flat", highlightbackground=BORDER, highlightthickness=1, font=("Consolas", 9),
        )
        self._data_ent.pack(side="left", fill="x", expand=True, ipady=4, padx=(6, 8))
        self._data_btn = self._make_btn(adv_r1, "浏览…", self._pick_data_dir)
        self._data_btn.pack(side="left")

        adv_r2a = tk.Frame(self.adv_frame, bg=CARD_ALT)
        adv_r2a.pack(fill="x", pady=(0, 6))
        tk.Label(adv_r2a, text="识别模型", bg=CARD_ALT, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        custom_asr_box = ttk.Combobox(
            adv_r2a, textvariable=self.var_custom_asr,
            values=("auto", "large-v3-turbo", "medium", "small", "base", "tiny"),
            width=14, state="readonly",
        )
        custom_asr_box.pack(side="left", padx=(4, 16))
        custom_asr_box.bind("<<ComboboxSelected>>", lambda _e: self._trigger_setup_probe())
        tk.Label(adv_r2a, text="翻译模型", bg=CARD_ALT, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        custom_tier_box = ttk.Combobox(
            adv_r2a, textvariable=self.var_custom_tier,
            values=("auto", "1.8b", "7b"),
            width=8, state="readonly",
        )
        custom_tier_box.pack(side="left", padx=(4, 0))
        custom_tier_box.bind("<<ComboboxSelected>>", lambda _e: self._trigger_setup_probe())

        adv_r2b = tk.Frame(self.adv_frame, bg=CARD_ALT)
        adv_r2b.pack(fill="x", pady=(0, 6))
        tk.Label(adv_r2b, text="下载通道策略：", bg=CARD_ALT, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        ttk.Combobox(
            adv_r2b, textvariable=self.var_dl_source_zh,
            values=tuple(v for _, v in DOWNLOAD_SOURCE_CHOICES),
            width=44, state="readonly",
        ).pack(side="left", padx=(6, 0))

        self.setup_log = scrolledtext.ScrolledText(
            self.adv_frame, height=5, bg="#090d14", fg="#cbd5e1", relief="flat",
            highlightbackground=BORDER, highlightthickness=1, font=("Consolas", 9),
        )
        self.setup_log.pack(fill="x", pady=(4, 0))
        self._sync_portable_mode()
        self._setup_ready_flag = None
        self._initial_setup = self._setup_snapshot()
        self._trigger_setup_probe()

    def _toggle_advanced(self) -> None:
        self._adv_open = not self._adv_open
        if self._adv_open:
            self.adv_frame.pack(fill="x", pady=(8, 0))
            self.btn_adv_toggle.configure(text="▼ 收起高级选项")
        else:
            self.adv_frame.pack_forget()
            self.btn_adv_toggle.configure(text="▶ 高级选项")

    def _sync_portable_mode(self) -> None:
        portable = self.var_portable.get()
        if portable:
            self.var_data_dir.set(self.var_install_dir.get())
            self._data_ent.configure(state="disabled")
            self._data_btn.configure(state="disabled")
        else:
            self._data_ent.configure(state="normal")
            self._data_btn.configure(state="normal")

    def _pick_install_dir(self) -> None:
        chosen = filedialog.askdirectory(title="选择软件安装目录", initialdir=self.var_install_dir.get())
        if chosen:
            p = str(Path(chosen))
            self.var_install_dir.set(p)
            if self.var_portable.get():
                self.var_data_dir.set(p)
            self._trigger_setup_probe()

    def _pick_data_dir(self) -> None:
        chosen = filedialog.askdirectory(title="选择模型与会议记录保存目录", initialdir=self.var_data_dir.get())
        if chosen:
            self.var_data_dir.set(str(Path(chosen)))
            self._trigger_setup_probe()

    def _on_preset_changed(self, _e=None) -> None:
        # 切换主质量档位时重置高级微调，避免旧配置中的 7b/large 模型锁定新档位选择
        if hasattr(self, "var_custom_asr"):
            self.var_custom_asr.set("auto")
        if hasattr(self, "var_custom_tier"):
            self.var_custom_tier.set("auto")
        self._trigger_setup_probe()

    def _selected_preferences(self) -> dict[str, object]:
        preset = _ZH_TO_PRESET.get(self.var_preset_zh.get(), "balanced")
        asr_lang = _ZH_TO_ASR_LANG.get(self.var_asr_lang_zh.get(), "auto")
        target_lang = _ZH_TO_TARGET.get(self.var_target_zh.get(), "双语互译")
        audio_source = _ZH_TO_AUDIO.get(self.var_audio_zh.get(), "agent_mix")
        custom_asr = self.var_custom_asr.get().strip()
        custom_tier = self.var_custom_tier.get().strip()
        refine_tier = _ZH_TO_REFINE.get(self.var_refine_zh.get(), "none")
        return {
            "quality_preset": preset,
            "asr_lang": asr_lang,
            "target_lang": target_lang,
            "audio_source": audio_source,
            "denoise": self.var_denoise.get(),
            "auto_launch_subtitle": self.var_autolaunch.get(),
            "refine_tier": refine_tier,
            "custom_asr": None if custom_asr in ("", "auto") else custom_asr,
            "custom_tier": "auto" if custom_tier not in ("1.8b", "7b") else custom_tier,
            "download_source": _ZH_TO_DL_SOURCE.get(self.var_dl_source_zh.get(), "auto"),
        }

    def _trigger_setup_probe(self) -> None:
        if self._busy:
            return
        self._probe_seq += 1
        seq = self._probe_seq
        inst = self.var_install_dir.get().strip() or str(recommended_default_install_dir())
        data = inst if self.var_portable.get() else (self.var_data_dir.get().strip() or inst)
        prefs = self._selected_preferences()

        if hasattr(self, "btn_rescan"):
            self.btn_rescan.configure(state="disabled")
        if hasattr(self, "lbl_setup_dot"):
            self.lbl_setup_dot.configure(text="● 正在检查本机配置状态...", fg=MUTED)
            self.lbl_setup_desc.configure(text="正在确认必要运行组件与离线模型是否已就绪", fg=MUTED)

        def _worker():
            try:
                hw = detect()
                target_asr, target_tier = resolve_quality_preset(
                    str(prefs["quality_preset"]),
                    hw,
                    explicit_tier=None if prefs["custom_tier"] == "auto" else str(prefs["custom_tier"]),
                    explicit_asr=prefs["custom_asr"],  # type: ignore[arg-type]
                )
                rep = probe_environment(
                    inst, data, asr_model=target_asr, tier=target_tier, refine_tier=str(prefs["refine_tier"])
                )
                refine_cap = detect_refine_capabilities(hw)
                self._ui_queue.put((
                    "probe_done",
                    (seq, rep, refine_cap, target_asr, target_tier, str(prefs["refine_tier"]), str(prefs["target_lang"])),
                ))
            except Exception as exc:
                self._ui_queue.put(("probe_err", (seq, str(exc))))

        threading.Thread(target=_worker, daemon=True).start()

    def _render_probe_report(
        self,
        rep,
        refine_cap: RefineCapability | None = None,
        *,
        asr_model: str = "",
        tier: str = "1.8b",
        refine_tier: str = "none",
        target_lang: str = "双语互译",
    ) -> None:
        if self._busy or self._active_view != "setup" or not hasattr(self, "lbl_setup_dot"):
            return
        self.btn_rescan.configure(state="normal")
        self._hw = rep.hw
        self._setup_ready_flag = bool(rep.is_runtime_ready)
        if rep.is_runtime_ready:
            self.lbl_setup_dot.configure(text="● 配置已完成", fg=SUCCESS)
            self.lbl_setup_desc.configure(text="运行组件与离线模型已就绪，保存设置后即可进入字幕", fg=MUTED)
            self.btn_install.configure(text="保存并应用" if self._paused_view else "保存配置并进入")
        else:
            self.lbl_setup_dot.configure(text="● 配置未完成", fg=WARN)
            engines_ready = bool(getattr(rep, "ffmpeg_path", None) and getattr(rep, "llama_server_path", None))
            desc = (
                "便携引擎已就绪（无需 Docker 或 GitHub），点击下方按钮即可配置运行环境与模型"
                if engines_ready
                else "点击下方按钮后将自动完成依赖安装与离线模型准备"
            )
            self.lbl_setup_desc.configure(text=desc, fg=MUTED)
            self.btn_install.configure(text="一键完成配置")

        if refine_cap is not None and hasattr(self, "refine_row"):
            self._refine_cap = refine_cap
            # When a bundle moves, keep a previously explicit choice visible.
            current = _ZH_TO_REFINE.get(self.var_refine_zh.get(), "none")
            if current not in refine_cap.choices and current in ("1.5b", "3b"):
                self.refine_box.configure(values=tuple(_REFINE_TO_ZH[c] for c in (*refine_cap.choices, current)))
                self.lbl_refine_hint.configure(text="保留了原有润色档位，本机资源偏紧，可能影响速度。", fg=WARN)
                self.refine_row.pack(fill="x", pady=(8, 0))
                refine_tier = current
            # 基于硬件能力提供新设备可选档位。
            elif refine_cap.capable and len(refine_cap.choices) > 1:
                labels = tuple(_REFINE_TO_ZH[c] for c in refine_cap.choices if c in _REFINE_TO_ZH)
                self.refine_box.configure(values=labels)
                cur_tier = _ZH_TO_REFINE.get(self.var_refine_zh.get(), "none")
                if cur_tier not in refine_cap.choices:
                    cur_tier = "none"
                self.var_refine_zh.set(_REFINE_TO_ZH.get(cur_tier, REFINE_CHOICES[0][1]))
                refine_tier = cur_tier
                self.lbl_refine_hint.configure(
                    text="使用内置模型修正口语断句与同音错字，启用后安装/确认时将自动准备对应模型",
                    fg=SUCCESS if cur_tier != "none" else MUTED,
                )
                self.refine_row.pack(fill="x", pady=(8, 0))
            else:
                refine_tier = "none"
                self.var_refine_zh.set(REFINE_CHOICES[0][1])
                self.refine_row.pack_forget()

        if hasattr(self, "_spec_labels") and getattr(rep, "hw", None) is not None:
            eff_asr = asr_model or str((getattr(rep, "recommendation", {}) or {}).get("asr_model") or "large-v3-turbo")
            eff_tier = tier or str((getattr(rep, "recommendation", {}) or {}).get("tier") or "1.8b")
            spec_rows = build_model_specs_summary(
                rep.hw,
                asr_model=eff_asr,
                tier=eff_tier,
                refine_tier=refine_tier,
                target_lang=target_lang,
                asr_ready=bool(rep.asr_cached),
                mt_ready=(rep.gguf_path is not None),
                refine_ready=(rep.refine_gguf_path is not None) if refine_tier != "none" else None,
            )
            for k, v in spec_rows:
                if k in self._spec_labels:
                    self._spec_labels[k].configure(text=v)
            if hasattr(self, "lbl_hw_tip"):
                has_gpu = bool(getattr(rep.hw, "has_nvidia", False))
                vram_gb = float(getattr(rep.hw, "vram_gb", 0.0) or 0.0)
                if not has_gpu:
                    if eff_tier == "7b" or eff_asr in ("large-v3-turbo", "medium"):
                        self.lbl_hw_tip.configure(
                            text="提示：未检测到独立 NVIDIA 显卡，当前较大模型将以 CPU 运行，首次加载与翻译较慢；如仅做常规会议字幕，建议改用「翻译更快」。",
                            fg=WARN,
                        )
                    else:
                        self.lbl_hw_tip.configure(
                            text="提示：已按无独显配置自动匹配 CPU/核显轻量模型组合，适合日常办公与轻薄本独立运行。",
                            fg=MUTED,
                        )
                elif eff_tier == "7b" and vram_gb < 10.0:
                    self.lbl_hw_tip.configure(
                        text=f"提示：当前 {vram_gb:.1f} GB 显存选 7B 高精度翻译时，已自动搭配轻量语音模型防爆显存；长时快速外语流建议选「性能均衡」(1.8B) 延迟更低。",
                        fg=WARN,
                    )
                else:
                    self.lbl_hw_tip.configure(
                        text=f"提示：已按本机硬件（{vram_gb:.1f} GB 显存）自动匹配最佳尺寸组合：{eff_asr} + {eff_tier.upper()}。",
                        fg=SUCCESS,
                    )

    def _append_log(self, widget: scrolledtext.ScrolledText, msg: str) -> None:
        widget.insert("end", msg.rstrip() + "\n")
        # Keep only the most recent diagnostics in Tk; the transcript is independent.
        if int(widget.index("end-1c").split(".")[0]) > 1500:
            widget.delete("1.0", "301.0")
        widget.see("end")

    def _force_reinstall(self) -> None:
        self._run_setup_worker(force_full=True)

    def _setup_snapshot(self) -> tuple:
        return (self.var_install_dir.get().strip(), self.var_data_dir.get().strip(),
                self.var_portable.get(), self._selected_preferences())

    def _start_or_save_setup(self) -> None:
        if self._paused_view and self._server_proc and self._setup_snapshot() == self._initial_setup:
            self._back_to_launcher()
            return
        # A quick check also covers a save clicked before the async probe finished.
        self._run_setup_worker(force_full=self._setup_ready_flag is False)

    def _run_setup_worker(self, *, force_full: bool) -> None:
        if self._busy:
            return
        inst = self.var_install_dir.get().strip()
        if not inst:
            messagebox.showwarning(APP_DISPLAY_NAME, "请先选择安装目录。")
            return
        portable = self.var_portable.get()
        data = inst if portable else (self.var_data_dir.get().strip() or inst)
        prefs = self._selected_preferences()
        if self._server_proc is not None:
            if not messagebox.askokcancel(
                APP_DISPLAY_NAME, "应用配置需要停止当前字幕服务。请先停止网页收音，确认末句翻译和导出完成。"
                "\n\n现在停止服务并应用吗？", default="cancel",
            ):
                return
            self._apply_after_stop = force_full
            self._busy = True
            self.btn_install.configure(state="disabled", text="正在收尾…")
            self.btn_repair.configure(state="disabled")
            self._stop_server()
            return

        # 若本机已就绪，先快速检查用户选定的质量预设对应模型是否也已就绪
        if not force_full:
            hw = self._hw or detect()
            target_asr, target_tier = resolve_quality_preset(
                str(prefs["quality_preset"]),
                hw,
                explicit_tier=None if prefs["custom_tier"] == "auto" else str(prefs["custom_tier"]),
                explicit_asr=prefs["custom_asr"],  # type: ignore[arg-type]
            )
            ready, _ = quick_check_installation(
                inst, data, asr_model=target_asr, tier=target_tier, refine_tier=str(prefs["refine_tier"])
            )
            if ready:
                cfg = save_user_preferences(
                    inst, data,
                    portable_mode=portable,
                    quality_preset=str(prefs["quality_preset"]),
                    tier=target_tier,
                    asr_model=target_asr,
                    asr_lang=str(prefs["asr_lang"]),
                    target_lang=str(prefs["target_lang"]),
                    denoise=bool(prefs["denoise"]),
                    audio_source=str(prefs["audio_source"]),
                    refine_tier=str(prefs["refine_tier"]),
                    mirror=(str(prefs["download_source"]) != "official"),
                    download_source=str(prefs["download_source"]),
                    auto_launch_subtitle=bool(prefs["auto_launch_subtitle"]),
                    custom_asr=str(prefs["custom_asr"] or "auto"),
                    custom_tier=str(prefs["custom_tier"]),
                )
                self.existing_cfg = cfg
                self.show_launcher(cfg, auto_start=True)
                return

        self._busy = True
        self._probe_seq += 1
        self.btn_install.configure(state="disabled")
        self.btn_repair.configure(state="disabled")
        self.btn_rescan.configure(state="disabled")
        self.setup_log.delete("1.0", "end")
        self.lbl_prog.configure(text="正在准备配置，请稍候...")

        dl_source = str(prefs["download_source"])

        def _worker():
            try:
                cfg = run_auto_setup(
                    install_dir=inst,
                    data_dir=data,
                    portable_mode=portable,
                    download_source=dl_source,
                    tier=str(prefs["custom_tier"]),
                    asr_model=prefs["custom_asr"],  # type: ignore[arg-type]
                    quality_preset=str(prefs["quality_preset"]),
                    asr_lang=str(prefs["asr_lang"]),
                    target_lang=str(prefs["target_lang"]),
                    denoise=bool(prefs["denoise"]),
                    audio_source=str(prefs["audio_source"]),
                    refine_tier=str(prefs["refine_tier"]),
                    auto_launch_subtitle=bool(prefs["auto_launch_subtitle"]),
                    create_desktop_shortcut=False,
                    log=lambda m: self._ui_queue.put(("setup_log", m)),
                    progress=lambda p, msg: self._ui_queue.put(("setup_prog", (p, msg))),
                )
                self._ui_queue.put(("setup_ok", cfg))
            except Exception as exc:
                self._ui_queue.put(("setup_err", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # 日常快捷方式确认与直达页面
    # ------------------------------------------------------------------
    def show_launcher(self, cfg: dict, *, auto_start: bool = False) -> None:
        if self._busy:
            return
        if self._paused_view:
            self._paused_view[0].destroy()
            self._paused_view = None
        self._clear_container()
        self._active_view = "launcher"
        self.existing_cfg = cfg
        self.install_dir = Path(cfg["install_dir"]).expanduser().resolve()
        self.data_dir = Path(cfg.get("data_dir") or self.install_dir).expanduser().resolve()
        settings = read_ui_env_settings(self.install_dir)
        self._sub_port = settings["PORT"]

        asr_lang = str(cfg.get("asr_lang") or settings["ASR_LANG"])
        target_lang = str(cfg.get("target_lang") or settings["TARGET_LANG"])
        raw_preset = str(cfg.get("quality_preset") or "balanced")
        preset = "balanced" if raw_preset == "auto" else raw_preset
        denoise = bool(cfg.get("denoise", settings.get("AUDIO_DENOISE", "1") != "0"))
        self._audio_source = normalize_audio_source(cfg.get("audio_source"))
        auto_launch = bool(cfg.get("auto_launch_subtitle", True))
        refine_tier = _resolve_cfg_refine_tier(cfg, settings)

        ready, missing_items = quick_check_installation(
            self.install_dir,
            self.data_dir,
            asr_model=str(cfg.get("asr_model") or settings["ASR_MODEL"]),
            tier=str(cfg.get("tier") or "") if cfg.get("tier") in ("1.8b", "7b") else None,
            refine_tier=refine_tier,
        )

        top = tk.Frame(self.container, bg=BG)
        top.pack(fill="x", pady=(0, 10))
        tk.Label(top, text=APP_DISPLAY_NAME, bg=BG, fg=FG, font=("Microsoft YaHei UI", 15, "bold")).pack(side="left")
        self.btn_config = self._make_btn(top, "调整配置", self.show_setup_wizard)
        self.btn_config.pack(side="right")
        self._make_btn(top, "导出目录", self._open_exports).pack(side="right", padx=8)

        hero = tk.Frame(self.container, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        hero.pack(fill="x", pady=(0, 10))
        inside = tk.Frame(hero, bg=CARD)
        inside.pack(fill="x", padx=16, pady=12)
        self.lbl_srv_dot = tk.Label(inside, text="●  准备就绪" if ready else "●  需补齐组件",
                                    bg=CARD, fg=SUCCESS if ready else WARN, font=("Microsoft YaHei UI", 12, "bold"))
        self.lbl_srv_dot.pack(anchor="w")
        self.lbl_srv_hint = tk.Label(inside, bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9))
        self.lbl_srv_hint.pack(fill="x", pady=(2, 9))
        _wrap(self.lbl_srv_hint)
        self.audio_choice = tk.StringVar(value=_AUDIO_TO_ZH[self._audio_source])
        def source_changed(_event=None):
            self._audio_source = _ZH_TO_AUDIO[self.audio_choice.get()]
            tips = {
                "agent_mix": "启动后采集电脑声音和麦克风。关闭字幕页后仍会收音，可在此停止。",
                "mic": "打开字幕页后，请在浏览器允许使用麦克风。",
                "mix": "打开字幕页后选择会议标签页，记得勾选分享音频。",
            }
            self.lbl_srv_hint.configure(text=tips[self._audio_source] if ready else "缺少 " + "、".join(missing_items))
        source_changed()
        controls = tk.Frame(inside, bg=CARD)
        controls.pack(fill="x")
        self.btn_start_srv = self._make_btn(controls, "启动字幕" if ready else "完成配置",
                                           self._on_launcher_primary if ready else self.show_setup_wizard,
                                           kind="primary")
        self.btn_start_srv.pack(side="left", padx=(0, 10))
        self.btn_stop_srv = self._make_btn(controls, "停止服务", self._stop_server, kind="danger")
        self.btn_audio = self._make_btn(controls, "停止收音", self._toggle_agent)
        self.source_box = ttk.Combobox(controls, textvariable=self.audio_choice, state="readonly",
                                       values=tuple(_AUDIO_TO_ZH.values()), width=30)
        self.source_box.pack(side="right", fill="x", expand=True, ipady=4)
        self.source_box.bind("<<ComboboxSelected>>", source_changed)

        body = self._scroll_body()
        summary = self._make_card(body, "本次会议")
        self.var_skip_confirm = tk.BooleanVar(value=auto_launch)
        tk.Checkbutton(
            summary, text="打开应用时直接启动字幕", variable=self.var_skip_confirm,
            command=self._persist_autolaunch_pref, bg=CARD, fg=MUTED, selectcolor=BG,
            activebackground=CARD, activeforeground=FG, font=("Microsoft YaHei UI", 9),
        ).pack(side="bottom", anchor="w", pady=(8, 0))

        # All labels are immediately available. Only the hardware line needs a probe.
        hw = self._hw
        eff_asr = str(cfg.get("asr_model") or settings["ASR_MODEL"])
        eff_tier = str(cfg.get("tier") or "1.8b")
        spec_rows = build_model_specs_summary(
            hw or Hardware(0, "", 0, 0, sys.platform),
            asr_model=eff_asr,
            tier=eff_tier,
            refine_tier=refine_tier,
            target_lang=target_lang,
        )
        rows = [
            ("语言", f"{_ASR_LANG_TO_ZH.get(asr_lang, asr_lang)}  →  {_TARGET_TO_ZH.get(target_lang, target_lang)}"),
            ("处理", f"{_PRESET_TO_ZH.get(preset, _PRESET_TO_ZH['balanced'])}    ·    智能降噪{'开' if denoise else '关'}"),
            *spec_rows,
            ("导出位置", str(self.data_dir / "exports")),
        ]
        grid = tk.Frame(summary, bg=CARD)
        grid.pack(fill="x")
        grid.columnconfigure(1, weight=1)
        for idx, (k, v) in enumerate(rows):
            tk.Label(grid, text=k.rstrip("："), bg=CARD, fg=MUTED, anchor="w",
                     font=("Microsoft YaHei UI", 9)).grid(row=idx, column=0, sticky="nw", pady=5, padx=(0, 20))
            label = tk.Label(grid, text=v, bg=CARD, fg=FG, font=("Microsoft YaHei UI", 9))
            label.grid(row=idx, column=1, sticky="ew", pady=5)
            _wrap(label)
            if k == "运行算力环境：" and hw is None:
                label.configure(text="正在检测本机硬件…")
                self.hw_label = label
                seq = self._probe_seq
                def probe():
                    device = detect()
                    text = build_model_specs_summary(device, asr_model=eff_asr, tier=eff_tier,
                                                     refine_tier=refine_tier, target_lang=target_lang)[-1][1]
                    self._ui_queue.put(("hardware", (seq, device, text)))
                threading.Thread(target=probe, daemon=True).start()

        util_bar = tk.Frame(body, bg=BG)
        util_bar.pack(fill="x", pady=(0, 6))
        self._log_open = False
        self.btn_log_toggle = self._make_btn(util_bar, "▶ 运行详情", self._toggle_run_log)
        self.btn_log_toggle.pack(side="left")
        self._make_btn(util_bar, "程序目录", lambda: open_directory(self.install_dir)).pack(side="left", padx=8)
        self._make_btn(util_bar, "创建快捷方式", self._recreate_shortcut).pack(side="left")

        self.run_log_card = tk.Frame(body, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        self.run_log = scrolledtext.ScrolledText(
            self.run_log_card, height=9, bg="#090d14", fg="#cbd5e1", relief="flat",
            highlightbackground=BORDER, highlightthickness=1, font=("Consolas", 9),
        )
        self.run_log.pack(fill="both", expand=True, padx=12, pady=10)
        self._append_log(self.run_log, f"[程序目录] {self.install_dir}")

        if auto_start and ready and auto_launch:
            seq = self._probe_seq
            self.root.after_idle(lambda: self._start_if_current(seq))

    def _start_if_current(self, seq: int) -> None:
        if self._active_view == "launcher" and self._probe_seq == seq and self.var_skip_confirm.get():
            self._start_server()

    def _toggle_run_log(self) -> None:
        self._log_open = not self._log_open
        if self._log_open:
            self.run_log_card.pack(fill="both", expand=True)
            self.btn_log_toggle.configure(text="▼ 收起详情")
            self.root.after_idle(lambda: self._canvas.yview_moveto(1) if self._canvas else None)
        else:
            self.run_log_card.pack_forget()
            self.btn_log_toggle.configure(text="▶ 运行详情")

    def _persist_autolaunch_pref(self) -> None:
        if self.existing_cfg is None:
            return
        self.existing_cfg["auto_launch_subtitle"] = bool(self.var_skip_confirm.get())
        save_portable_config(self.install_dir, self.existing_cfg)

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
        raise RuntimeError("运行环境不完整，请点击右上角「调整配置」。")

    def _service_env(self) -> dict[str, str]:
        env = os.environ.copy()
        local = read_env_dict(self.install_dir / ".env")
        env.update(local)
        cfg = self.existing_cfg or {}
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

    def _on_launcher_primary(self) -> None:
        if self._server_proc is not None and self._server_proc.poll() is None:
            if self._service_ready:
                self._open_subtitle(True)
            return
        self._start_server()

    def _toggle_server(self) -> None:
        if self._server_proc is not None and self._server_proc.poll() is None:
            self._stop_server()
        else:
            self._start_server()

    def _start_server(self) -> None:
        if self._busy or (self._server_proc is not None and self._server_proc.poll() is None):
            return
        try:
            py_exe = self._resolve_target_python()
        except RuntimeError as exc:
            messagebox.showwarning(APP_DISPLAY_NAME, str(exc))
            return

        cfg = self.existing_cfg or {}
        settings = read_ui_env_settings(self.install_dir)
        raw_preset = str(cfg.get("quality_preset") or "balanced")
        preset = "balanced" if raw_preset == "auto" else raw_preset
        eff_asr, eff_tier = resolve_quality_preset(
            preset,
            self._hw,
            explicit_tier=(str(cfg.get("tier")) if cfg.get("tier") in ("1.8b", "7b") else None),
            explicit_asr=(str(cfg.get("asr_model") or settings["ASR_MODEL"]) or None),
        )
        refine_tier = _resolve_cfg_refine_tier(cfg, settings)

        # Cache migration and downloads run in the worker, outside Tk callbacks.
        ready, missing = quick_check_installation(
            self.install_dir,
            self.data_dir,
            asr_model=eff_asr,
            tier=eff_tier,
            refine_tier=refine_tier,
        )
        missing_models = [m for m in missing if m in ("语音模型", "翻译模型", "润色模型")]
        if missing_models:
            self._busy = True
            self.source_box.configure(state="disabled")
            self.btn_config.configure(state="disabled")
            self.btn_start_srv.configure(text="准备模型…", state="disabled", bg="#334155")
            self.lbl_srv_dot.configure(text="● 正在准备当前档位模型...", fg=WARN)
            self.lbl_srv_hint.configure(
                text=f"检测到切换/缺失：{'、'.join(missing_models)}，正在自动补齐（完成后立即启动字幕）…",
                fg=WARN,
            )
            dl_source = str(cfg.get("download_source") or "auto")
            env = self._service_env()
            env["DOWNLOAD_SOURCE"] = dl_source
            env["PYTHONUNBUFFERED"] = "1"

            def _preflight_log(msg: str) -> None:
                self._ui_queue.put(("run_log", msg))
                if msg.startswith("[下载进度] "):
                    self._ui_queue.put(("preflight_hint", msg[len("[下载进度] "):].strip()))
                elif msg.startswith("[测速] "):
                    self._ui_queue.put(("preflight_hint", msg))

            def _preflight() -> None:
                ok_all = True
                try:
                    dl_jobs: list[tuple[str, list[str]]] = []
                    if "翻译模型" in missing_models:
                        dl_jobs.append((f"[*] 正在下载离线翻译模型 ({eff_tier})...", ["--model", eff_tier]))
                    if "润色模型" in missing_models and refine_tier in ("1.5b", "3b"):
                        dl_jobs.append((f"[*] 正在下载内置润色模型 ({refine_tier})...", ["--refine", refine_tier]))
                    for banner, dl_args in dl_jobs:
                        _preflight_log(banner)
                        rc = _stream_cmd(
                            [py_exe, "-u", str(self.install_dir / "download_model.py"), *dl_args, "--source", dl_source],
                            _preflight_log, env=env, cwd=self.install_dir,
                        )
                        if rc != 0:
                            ok_all = False
                    if "语音模型" in missing_models:
                        ok_asr = ensure_asr_model_cached(
                            py_exe, self.install_dir, self.data_dir, eff_asr,
                            mirror=(dl_source != "official"), mirror_mode=dl_source, log=_preflight_log,
                        )
                        if not ok_asr:
                            ok_all = False
                except Exception as exc:
                    _preflight_log(f"[错误] 预下载模型失败：{exc}")
                    ok_all = False
                self._ui_queue.put(("preflight_done", ok_all))

            threading.Thread(target=_preflight, daemon=True).start()
            return

        try:
            self._launch_start_py(py_exe)
        except OSError as exc:
            self._reset_service_ui(str(exc), failed=True)

    def _launch_start_py(self, py_exe: str) -> None:
        self._service_ready = False
        self.btn_config.configure(state="disabled")
        self.source_box.configure(state="disabled")
        self.btn_start_srv.configure(text="启动中…", state="disabled", bg="#334155")
        if hasattr(self, "btn_stop_srv"):
            self.btn_stop_srv.pack(side="left", padx=(0, 10), after=self.btn_start_srv)
        self.lbl_srv_dot.configure(text="● 正在启动字幕服务...", fg=WARN)
        self.lbl_srv_hint.configure(text="正在启动引擎，就绪后自动打开字幕窗口…", fg=MUTED)

        env = self._service_env()
        env["SHISHIZIMU_DESKTOP"] = "1"
        self._sub_port = env.get("PORT", "8000")
        tier = (self.existing_cfg or {}).get("tier") or "auto"
        cmd = [py_exe, "-u", str(self.install_dir / "start.py")]
        if tier in ("1.8b", "7b"):
            cmd.extend(["--tier", tier])

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0
        self._server_proc = subprocess.Popen(
            cmd,
            cwd=str(self.install_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=flags,
        )

        def _reader(proc: subprocess.Popen):
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    if line == "[asr] === OPEN SETTINGS ===":
                        self._ui_queue.put(("srv_settings", (proc, None)))
                        continue
                    self._ui_queue.put(("run_log", line))
                    m = re.search(r"(?:http://localhost:|subtitle service on :)(\d+)", line)
                    if m:
                        self._ui_queue.put(("srv_port", (proc, m.group(1))))
                    if "=== READY ===" in line:
                        self._ui_queue.put(("srv_ready", (proc, None)))
            rc = proc.wait()
            self._ui_queue.put(("srv_exit", (proc, rc)))

        threading.Thread(target=_reader, args=(self._server_proc,), daemon=True).start()

    def _reset_service_ui(self, message: str, *, failed: bool = False) -> None:
        self._service_ready = False
        self._stop_after_audio = False
        self._agent_stopping = False
        if self._active_view != "launcher":
            return
        self.btn_start_srv.configure(text="启动字幕", state="normal", bg=PRIMARY, activebackground=PRIMARY_HOVER)
        self.btn_stop_srv.pack_forget()
        self.btn_stop_srv.configure(state="normal")
        self.btn_audio.pack_forget()
        self.btn_audio.configure(state="normal")
        self.source_box.configure(state="readonly")
        self.btn_config.configure(state="normal")
        self.lbl_srv_dot.configure(text="●  服务未启动" if failed else "●  准备就绪", fg=WARN if failed else SUCCESS)
        self.lbl_srv_hint.configure(text=message, fg=WARN if failed else MUTED)

    def _stop_server(self) -> None:
        if self._agent_proc is not None and self._agent_proc.poll() is None:
            self._stop_after_audio = True
            self.btn_start_srv.configure(state="disabled")
            self.btn_stop_srv.configure(state="disabled")
            self._request_audio_stop()
            return
        self._stop_agent()
        terminate_process_tree(self._server_proc)
        self._server_proc = None
        self._reset_service_ui("服务已停止。可切换音源后再次启动。")
        self._continue_after_stop()

    def _continue_after_stop(self) -> None:
        pending, self._apply_after_stop = self._apply_after_stop, None
        if pending is None or self._quit_after_audio:
            return
        self._busy = False
        self.btn_install.configure(state="normal", text="保存并应用")
        self.btn_repair.configure(state="normal")
        self._run_setup_worker(force_full=pending)

    def _request_audio_stop(self) -> None:
        if self._agent_stopping:
            return
        self._agent_stopping = True
        self.btn_audio.configure(state="disabled", text="收尾中…")
        self.lbl_srv_hint.configure(text="正在结束收音并保存末句翻译…", fg=MUTED)
        proc = self._agent_proc
        if proc and proc.stdin:
            try:
                proc.stdin.close()
            except OSError:
                pass
            self.root.after(35000, lambda: terminate_process_tree(proc) if proc is self._agent_proc else None)

    def _toggle_agent(self) -> None:
        if self._agent_proc is not None:
            self._request_audio_stop()
        elif self._service_ready:
            try:
                self._start_agent_if_needed()
            except (RuntimeError, OSError) as exc:
                self.lbl_srv_hint.configure(text=f"收音启动失败，{exc}", fg=WARN)
                return
            if self._agent_proc is not None:
                self.btn_audio.configure(text="停止收音")
                self.lbl_srv_hint.configure(text="正在启动桌面收音…", fg=MUTED)

    def _start_agent_if_needed(self) -> None:
        if self._audio_source != "agent_mix":
            return
        if self._agent_proc is not None and self._agent_proc.poll() is None:
            return
        py_exe = self._resolve_target_python()
        env = self._service_env()
        ws_url = f"ws://127.0.0.1:{self._sub_port}/asr?mode=full"
        cmd = [py_exe, "-u", str(self.install_dir / "audio_agent.py"), "--url", ws_url, "--managed"]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0
        self._agent_proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE,
            cwd=str(self.install_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=flags,
        )

        def _reader(proc: subprocess.Popen):
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._ui_queue.put(("run_log", f"[音频] {line}"))
                    if line.startswith("[采集]"):
                        self._ui_queue.put(("agent_started", (proc, "source=system" in line)))
            rc = proc.wait()
            self._ui_queue.put(("agent_exit", (proc, rc)))

        threading.Thread(target=_reader, args=(self._agent_proc,), daemon=True).start()

    def _stop_agent(self) -> None:
        if self._agent_proc is not None:
            terminate_process_tree(self._agent_proc)
            self._agent_proc = None

    def _open_subtitle(self, app_mode: bool = True) -> None:
        url = subtitle_page_url(self._sub_port, self._audio_source)
        open_subtitle_window(url, app_mode=app_mode)

    def _open_exports(self) -> None:
        os.environ["SHISHIZIMU_HOME"] = str(self.install_dir)
        exp_dir = self.data_dir / "exports"
        open_directory(exp_dir)

    def _recreate_shortcut(self) -> None:
        exe_path = self.install_dir / EXE_NAME
        target = exe_path if exe_path.is_file() else Path(sys.executable).resolve()
        icon_file = self.install_dir / "assets" / "app_icon.ico"
        try:
            lnk = create_shortcut(
                target,
                name=APP_DISPLAY_NAME,
                working_dir=self.install_dir,
                icon_path=icon_file if icon_file.is_file() else None,
            )
            messagebox.showinfo(APP_DISPLAY_NAME, f"桌面快捷方式已生成：\n{lnk}")
        except OSError as exc:
            messagebox.showerror(APP_DISPLAY_NAME, f"生成桌面快捷方式失败：\n{exc}")

    # ------------------------------------------------------------------
    # 事件队列与退出清理
    # ------------------------------------------------------------------
    def _drain_ui_queue(self) -> None:
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind in ("srv_port", "srv_ready", "srv_settings", "srv_exit", "agent_exit", "agent_started"):
                    proc, payload = payload
                    current = self._agent_proc if kind.startswith("agent_") else self._server_proc
                    if proc is not current:
                        continue  # Stale exit/ready events from a previous run.
                if kind == "hardware":
                    seq, device, text = payload
                    if seq == self._probe_seq and self._active_view == "launcher":
                        self._hw = device
                        self.hw_label.configure(text=text)
                elif kind == "probe_done":
                    seq, rep, refine_cap, asr_m, mt_t, ref_t, tgt_l = payload  # type: ignore[misc]
                    if seq == self._probe_seq:
                        self._render_probe_report(
                            rep, refine_cap, asr_model=asr_m, tier=mt_t, refine_tier=ref_t, target_lang=tgt_l
                        )
                elif kind == "probe_err":
                    seq, err = payload  # type: ignore[misc]
                    if seq == self._probe_seq and self._active_view == "setup" and hasattr(self, "lbl_setup_dot"):
                        self.btn_rescan.configure(state="normal")
                        self.lbl_setup_dot.configure(text="● 配置尚未完成", fg=WARN)
                        self.lbl_setup_desc.configure(text="环境检查未完全通过，点击下方按钮即可自动修复安装", fg=MUTED)
                        self._append_log(self.setup_log, f"[检测提示] {err}")
                elif kind == "setup_log":
                    if self._active_view == "setup" and hasattr(self, "setup_log"):
                        self._append_log(self.setup_log, str(payload))
                elif kind == "setup_prog":
                    if self._active_view == "setup" and hasattr(self, "progress_bar"):
                        pct, msg = payload  # type: ignore[misc]
                        self.progress_bar.configure(value=int(float(pct) * 100))
                        self.lbl_prog.configure(text=str(msg))
                elif kind == "setup_ok":
                    cfg = payload  # type: ignore[assignment]
                    self._busy = False
                    if self._active_view == "setup" and hasattr(self, "btn_install"):
                        self.btn_install.configure(state="normal")
                        self.btn_repair.configure(state="normal")
                        self.btn_rescan.configure(state="normal")
                    self.existing_cfg = cfg  # type: ignore[assignment]
                    save_portable_config(cfg["install_dir"], cfg)  # type: ignore[index]
                    if not cfg.get("setup_ready", True):
                        missing = cfg.get("missing_items") or []
                        missing_text = "、".join(str(x) for x in missing) if missing else "部分运行组件"
                        if self._active_view == "setup":
                            if hasattr(self, "adv_frame") and not self._adv_open:
                                self._toggle_advanced()
                            self._trigger_setup_probe()
                        messagebox.showwarning(
                            APP_DISPLAY_NAME,
                            f"基础设置已保存，但仍有组件未完成就绪：{missing_text}\n\n请展开安装日志查看详细原因，确认网络通畅后再次点击「一键完成配置」补全。",
                        )
                    else:
                        self.show_launcher(cfg, auto_start=True)  # type: ignore[arg-type]
                elif kind == "setup_err":
                    self._busy = False
                    if self._active_view == "setup" and hasattr(self, "btn_install"):
                        self.btn_install.configure(state="normal")
                        self.btn_repair.configure(state="normal")
                        self.btn_rescan.configure(state="normal")
                        self.lbl_prog.configure(text="配置未完成，请展开高级选项查看详情")
                        if not self._adv_open:
                            self._toggle_advanced()
                        self._append_log(self.setup_log, f"[错误] {payload}")
                    messagebox.showerror(APP_DISPLAY_NAME, f"配置过程中遇到问题：\n{payload}")
                elif kind == "run_log":
                    if self._active_view == "launcher" and hasattr(self, "run_log"):
                        self._append_log(self.run_log, str(payload))
                elif kind == "preflight_hint":
                    if self._active_view == "launcher" and hasattr(self, "lbl_srv_hint"):
                        self.lbl_srv_hint.configure(text=str(payload), fg=WARN)
                elif kind == "preflight_done":
                    self._busy = False
                    if payload:
                        try:
                            self._launch_start_py(self._resolve_target_python())
                        except (OSError, RuntimeError) as exc:
                            self._reset_service_ui(str(exc), failed=True)
                    else:
                        self._reset_service_ui("模型准备失败，请检查网络或展开运行详情。", failed=True)
                elif kind == "srv_port":
                    self._sub_port = str(payload)
                elif kind == "srv_settings":
                    if self._service_ready and not self._busy:
                        self.show_setup_wizard()
                        self.root.deiconify()
                        self.root.lift()
                elif kind == "srv_ready":
                    self._service_ready = True
                    self.btn_config.configure(state="normal")
                    self.btn_start_srv.configure(text="打开字幕", state="normal", bg=PRIMARY, activebackground=PRIMARY_HOVER)
                    self.lbl_srv_dot.configure(text="●  字幕服务运行中", fg=SUCCESS)
                    self.lbl_srv_hint.configure(text="关闭启动器会同时停止字幕服务。", fg=MUTED)
                    if self._audio_source == "agent_mix":
                        self.btn_audio.pack(side="left", padx=(0, 8), after=self.btn_start_srv)
                        self.btn_audio.configure(text="开启收音", state="normal")
                        self._toggle_agent()
                    self._open_subtitle(True)
                elif kind == "srv_exit":
                    self._server_proc = None
                    self._stop_agent()
                    self._reset_service_ui(f"服务已退出（代码 {payload}），可展开运行详情。", failed=bool(payload))
                    self._continue_after_stop()
                    if self._quit_after_audio:
                        self.root.after_idle(self._close_window)
                elif kind == "agent_started" and not self._agent_stopping:
                    self.lbl_srv_hint.configure(
                        text="麦克风不可用，仅采集电脑声音。" if payload else "正在采集电脑声音与麦克风。关闭字幕页后仍会收音。",
                        fg=WARN if payload else MUTED)
                elif kind == "agent_exit":
                    expected = self._agent_stopping and payload == 0
                    self._agent_proc = None
                    self._agent_stopping = False
                    self.btn_audio.configure(text="开启收音", state="normal")
                    if self._stop_after_audio:
                        self._stop_server()
                        if self._quit_after_audio:
                            self.root.after_idle(self._close_window)
                    elif expected:
                        self.lbl_srv_hint.configure(text="桌面收音已停止，仍可查看与导出。", fg=MUTED)
                    else:
                        self.lbl_srv_hint.configure(text="收音中断，请检查设备及运行详情后重新开启。", fg=WARN)
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self._drain_ui_queue)

    def _on_close(self) -> None:
        if self._server_proc is not None and self._server_proc.poll() is None:
            if not messagebox.askyesno(
                APP_DISPLAY_NAME,
                "字幕服务正在运行，关闭软件将自动停止字幕。\n若需继续观看字幕，请点「否」并最小化本窗口。\n\n确定要退出吗？",
            ):
                return
            self._quit_after_audio = True
            self._stop_server()
            if self._agent_stopping:
                return
        else:
            self._stop_agent()
        self._close_window()

    def _close_window(self) -> None:
        terminate_active_setup_procs()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser(description=f"{APP_DISPLAY_NAME} 桌面程序")
    ap.add_argument("--setup", action="store_true", help="强制打开前置环境与模型配置界面")
    ap.add_argument("--install-dir", default="", help="指定安装目录")
    ap.add_argument("--check", action="store_true", help="仅检查当前配置是否完成并输出 JSON")
    args = ap.parse_args()

    if args.check:
        import json
        target = args.install_dir or str(recommended_default_install_dir())
        cfg = load_portable_config(target) or {}
        data = target if cfg.get("portable_mode", True) else cfg.get("data_dir") or target
        ready, missing = quick_check_installation(target, data)
        print(json.dumps({
            "install_dir": target,
            "configured": ready,
            "missing": missing,
        }, ensure_ascii=False, indent=2))
        if not ready:
            raise SystemExit(2)
        return

    app = DesktopApp(force_setup=args.setup, initial_dir=args.install_dir or None)
    app.run()


if __name__ == "__main__":
    main()
