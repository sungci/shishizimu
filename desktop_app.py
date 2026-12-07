"""「实时字幕 1.0」Windows 桌面客户端主程序（前置配置 + 一键确认进入字幕）。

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

from core.exporter import default_export_dir, open_directory
from core.hardware import detect
from core.portable import (
    APP_DISPLAY_NAME,
    AUDIO_SOURCE_CHOICES,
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
    migrate_host_asr_cache,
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

BG = "#0b0e14"
CARD = "#131924"
CARD_ALT = "#192231"
BORDER = "#243044"
FG = "#f1f5f9"
MUTED = "#94a3b8"
PRIMARY = "#2563eb"
PRIMARY_HOVER = "#1d4ed8"
SUCCESS = "#10b981"
WARN = "#f59e0b"
DANGER = "#ef4444"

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
        dev_desc = f"CUDA GPU 加速（{hw.gpu_name} / {hw.vram_gb:.1f} GB 显存 · {hw.ram_gb:.0f} GB 内存）"
    else:
        dev_desc = f"CPU 推理模式（{hw.cpu_cores} 核 · {hw.ram_gb:.0f} GB 内存）"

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
    src_param = "agent" if audio_source == "agent_mix" else audio_source
    if src_param not in ("mic", "tab", "mix", "agent"):
        src_param = "mic"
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
    """实时字幕 1.0 桌面端主窗口（前置配置界面 <-> 一键确认启动页）。"""

    def __init__(self, force_setup: bool = False, initial_dir: str | None = None) -> None:
        enable_windows_dpi_awareness()
        self.root = tk.Tk()
        self.root.title(APP_DISPLAY_NAME)
        self.root.geometry("860x680")
        self.root.minsize(760, 580)
        self.root.configure(bg=BG)
        self._apply_icon()
        self._configure_ttk_style()

        self._ui_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self._server_proc: subprocess.Popen | None = None
        self._agent_proc: subprocess.Popen | None = None
        self._service_ready = False
        self._busy = False
        self._probe_seq = 0
        self._setup_ready_flag = False
        self._sub_port = "8000"
        self._active_view = ""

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
            self.show_launcher(self.existing_cfg)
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
        for child in self.container.winfo_children():
            child.destroy()

    def _make_btn(self, parent, text: str, command, *, kind: str = "secondary", width: int = 0) -> tk.Button:
        bg_map = {
            "primary": (PRIMARY, "#ffffff", PRIMARY_HOVER),
            "success": ("#059669", "#ffffff", "#047857"),
            "danger": ("#b91c1c", "#ffffff", "#991b1b"),
            "secondary": ("#1e293b", FG, "#334155"),
        }
        bg, fg, active = bg_map.get(kind, bg_map["secondary"])
        kw = {
            "text": text,
            "command": command,
            "bg": bg,
            "fg": fg,
            "activebackground": active,
            "activeforeground": "#ffffff",
            "relief": "flat",
            "bd": 0,
            "padx": 16,
            "pady": 8,
            "cursor": "hand2",
            "font": ("Microsoft YaHei UI", 9, "bold" if kind in ("primary", "success") else "normal"),
        }
        if width:
            kw["width"] = width
        return tk.Button(parent, **kw)

    def _make_card(self, parent, title: str) -> tk.Frame:
        outer = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        outer.pack(fill="x", pady=(0, 10))
        hdr = tk.Label(
            outer, text=title, bg=CARD, fg="#93c5fd",
            font=("Microsoft YaHei UI", 10, "bold"), anchor="w",
        )
        hdr.pack(fill="x", padx=16, pady=(10, 6))
        body = tk.Frame(outer, bg=CARD)
        body.pack(fill="x", padx=16, pady=(0, 12))
        return body

    # ------------------------------------------------------------------
    # 前置配置界面（环境安装 + 语音/翻译/模型一次配齐）
    # ------------------------------------------------------------------
    def show_setup_wizard(self) -> None:
        self._clear_container()
        self._active_view = "setup"
        self._setup_ready_flag = False

        cfg = self.existing_cfg or {}
        default_inst = str(
            Path(cfg["install_dir"]) if cfg.get("install_dir") else recommended_default_install_dir()
        )
        env_vals = read_ui_env_settings(Path(default_inst))

        # 顶部栏 + 固定在底部的操作区，中间配置区自适应滚动（避免展开高级选项时进度条被挤出可视区）
        top = tk.Frame(self.container, bg=BG)
        top.pack(side="top", fill="x", pady=(0, 10))
        tk.Label(
            top, text=f"{APP_DISPLAY_NAME} · 环境与模型配置",
            bg=BG, fg=FG, font=("Microsoft YaHei UI", 15, "bold"),
        ).pack(side="left")
        if self.existing_cfg:
            self._make_btn(
                top, "返回确认页",
                lambda: self.show_launcher(self.existing_cfg),
            ).pack(side="right")

        foot_card = tk.Frame(self.container, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        foot_card.pack(side="bottom", fill="x", pady=(8, 0))
        f_inner = tk.Frame(foot_card, bg=CARD)
        f_inner.pack(fill="x", padx=16, pady=12)

        btn_bar = tk.Frame(f_inner, bg=CARD)
        btn_bar.pack(fill="x", pady=(0, 8))
        self.btn_install = self._make_btn(btn_bar, "一键完成配置", self._start_or_save_setup, kind="primary")
        self.btn_install.pack(side="left")
        self.btn_repair = self._make_btn(btn_bar, "重新修复依赖与模型", self._force_reinstall)
        self.btn_repair.pack(side="left", padx=(8, 0))
        self.lbl_prog = tk.Label(btn_bar, text="确认以上配置后点击左侧按钮", bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9))
        self.lbl_prog.pack(side="left", padx=12)

        self.progress_bar = ttk.Progressbar(f_inner, style="Dark.Horizontal.TProgressbar", maximum=100, value=0)
        self.progress_bar.pack(fill="x")

        scroll_wrap = tk.Frame(self.container, bg=BG)
        scroll_wrap.pack(side="top", fill="both", expand=True)
        canvas = tk.Canvas(scroll_wrap, bg=BG, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(scroll_wrap, orient="vertical", command=canvas.yview)
        body_parent = tk.Frame(canvas, bg=BG)
        win_id = canvas.create_window((0, 0), window=body_parent, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def _sync_scroll(_e=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _sync_width(ev):
            canvas.itemconfigure(win_id, width=ev.width)

        body_parent.bind("<Configure>", _sync_scroll)
        canvas.bind("<Configure>", _sync_width)

        # 1. 配置状态横幅（不暴露复杂硬件与工程参数，只告知完成或未完成）
        status_card = tk.Frame(body_parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        status_card.pack(fill="x", pady=(0, 10))
        st_inner = tk.Frame(status_card, bg=CARD)
        st_inner.pack(fill="x", padx=16, pady=12)
        self.lbl_setup_dot = tk.Label(
            st_inner, text="● 正在检查本机配置状态...",
            bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 11, "bold"),
        )
        self.lbl_setup_dot.pack(side="left")
        self.lbl_setup_desc = tk.Label(
            st_inner, text="正在确认必要运行组件与离线模型是否已就绪",
            bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9),
        )
        self.lbl_setup_desc.pack(side="left", padx=12)
        self.btn_rescan = self._make_btn(st_inner, "重新检查", self._trigger_setup_probe)
        self.btn_rescan.pack(side="right")

        # 2. 前置语音、翻译与模型配置卡片
        pref_card = self._make_card(body_parent, "语音与翻译配置（配置一次，后续点开即用）")

        cur_asr_lang = str(cfg.get("asr_lang") or env_vals["ASR_LANG"])
        cur_target = str(cfg.get("target_lang") or env_vals["TARGET_LANG"])
        raw_preset = str(cfg.get("quality_preset") or "balanced")
        cur_preset = "balanced" if raw_preset == "auto" else raw_preset
        cur_audio = str(cfg.get("audio_source") or "agent_mix")
        cur_denoise = bool(cfg.get("denoise", env_vals.get("AUDIO_DENOISE", "1") != "0"))
        cur_autolaunch = bool(cfg.get("auto_launch_subtitle", False))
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

        def _combo_cell(r: int, c: int, label_txt: str, var: tk.StringVar, values: tuple[str, ...]):
            tk.Label(grid, text=label_txt, bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9), anchor="w").grid(
                row=r, column=c * 2, sticky="w", pady=5, padx=(0, 6)
            )
            box = ttk.Combobox(grid, textvariable=var, values=values, state="readonly")
            box.grid(row=r, column=c * 2 + 1, sticky="ew", pady=5, padx=(0, 14 if c == 0 else 0))
            return box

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
            chk_row, text="以后打开快捷方式直接启动字幕",
            variable=self.var_autolaunch,
            bg=CARD, fg=FG, selectcolor="#0f1520", activebackground=CARD, activeforeground=FG,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left")

        # 模型与算力具体规格参考框（随配置项动态更新，方便参考与微调）
        spec_box = tk.Frame(pref_card, bg=CARD_ALT, padx=10, pady=8)
        spec_box.pack(fill="x", pady=(8, 0))
        tk.Label(
            spec_box, text="当前选择对应的具体模型规格与算力环境：",
            bg=CARD_ALT, fg=FG, anchor="w", font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(fill="x", pady=(0, 4))
        spec_grid = tk.Frame(spec_box, bg=CARD_ALT)
        spec_grid.pack(fill="x")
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
            val_lbl.grid(row=idx, column=1, sticky="w", pady=1)
            self._spec_labels[key] = val_lbl
        self.lbl_hw_tip = tk.Label(
            spec_box, text="", bg=CARD_ALT, fg=MUTED, anchor="w", justify="left",
            wraplength=580, font=("Microsoft YaHei UI", 8),
        )
        self.lbl_hw_tip.pack(fill="x", pady=(4, 0))

        # 条件化内置润色选项：仅当本机硬件支持双引擎并行时显现，无任何外部依赖
        self._pref_card_ref = pref_card
        self.refine_row = tk.Frame(pref_card, bg=CARD_ALT, padx=10, pady=8)
        tk.Label(self.refine_row, text="翻译前润色：", bg=CARD_ALT, fg=FG, font=("Microsoft YaHei UI", 9)).pack(side="left", padx=(0, 6))
        self.refine_box = ttk.Combobox(
            self.refine_row, textvariable=self.var_refine_zh,
            values=tuple(v for _, v in REFINE_CHOICES),
            width=34, state="readonly",
        )
        self.refine_box.pack(side="left", padx=(0, 10))
        self.refine_box.bind("<<ComboboxSelected>>", lambda _e: self._trigger_setup_probe())
        self.lbl_refine_hint = tk.Label(self.refine_row, text="", bg=CARD_ALT, fg=MUTED, font=("Microsoft YaHei UI", 8))
        self.lbl_refine_hint.pack(side="left", fill="x", expand=True)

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
            sub_row, text="绿色便携存放（全部文件保存在同一文件夹，可整夹迁移）",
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
        tk.Label(adv_r1, text="独立数据与模型目录：", bg=CARD_ALT, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        self._data_ent = tk.Entry(
            adv_r1, textvariable=self.var_data_dir, bg="#0f1520", fg=FG, insertbackground=FG,
            relief="flat", highlightbackground=BORDER, highlightthickness=1, font=("Consolas", 9),
        )
        self._data_ent.pack(side="left", fill="x", expand=True, ipady=4, padx=(6, 8))
        self._data_btn = self._make_btn(adv_r1, "浏览…", self._pick_data_dir)
        self._data_btn.pack(side="left")

        adv_r2a = tk.Frame(self.adv_frame, bg=CARD_ALT)
        adv_r2a.pack(fill="x", pady=(0, 6))
        tk.Label(adv_r2a, text="语音模型微调:", bg=CARD_ALT, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
        custom_asr_box = ttk.Combobox(
            adv_r2a, textvariable=self.var_custom_asr,
            values=("auto", "large-v3-turbo", "medium", "small", "base", "tiny"),
            width=14, state="readonly",
        )
        custom_asr_box.pack(side="left", padx=(4, 16))
        custom_asr_box.bind("<<ComboboxSelected>>", lambda _e: self._trigger_setup_probe())
        tk.Label(adv_r2a, text="翻译模型微调:", bg=CARD_ALT, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(side="left")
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
        refine_capable = True if self._refine_cap is None else self._refine_cap.capable
        raw_refine = _ZH_TO_REFINE.get(self.var_refine_zh.get(), "none")
        allowed = ("none", "1.5b", "3b") if self._refine_cap is None else self._refine_cap.choices
        refine_tier = raw_refine if (refine_capable and raw_refine in allowed) else "none"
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
        if self._active_view != "setup" or not hasattr(self, "lbl_setup_dot"):
            return
        self.btn_rescan.configure(state="normal")
        self._setup_ready_flag = bool(rep.is_runtime_ready)
        if rep.is_runtime_ready:
            self.lbl_setup_dot.configure(text="● 配置已完成", fg=SUCCESS)
            self.lbl_setup_desc.configure(text="运行组件与离线模型已就绪，保存设置后即可进入字幕", fg=MUTED)
            self.btn_install.configure(text="保存配置并进入")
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
            # 基于本机硬件实力显现内置润色下拉选择；不依赖任何第三方客户端
            if refine_cap.capable and len(refine_cap.choices) > 1:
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
        widget.see("end")

    def _force_reinstall(self) -> None:
        self._run_setup_worker(force_full=True)

    def _start_or_save_setup(self) -> None:
        self._run_setup_worker(force_full=not self._setup_ready_flag)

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

        # 若本机已就绪，先快速检查用户选定的质量预设对应模型是否也已就绪
        if not force_full:
            hw = detect()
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
                self.show_launcher(cfg)
                return

        self._busy = True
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
    def show_launcher(self, cfg: dict) -> None:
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
        self._audio_source = str(cfg.get("audio_source") or "agent_mix")
        auto_launch = bool(cfg.get("auto_launch_subtitle", False))
        refine_tier = _resolve_cfg_refine_tier(cfg, settings)

        ready, missing_items = quick_check_installation(
            self.install_dir,
            self.data_dir,
            asr_model=str(cfg.get("asr_model") or settings["ASR_MODEL"]),
            tier=str(cfg.get("tier") or "") if cfg.get("tier") in ("1.8b", "7b") else None,
            refine_tier=refine_tier,
        )

        # 顶部栏
        top = tk.Frame(self.container, bg=BG)
        top.pack(fill="x", pady=(0, 12))
        tk.Label(top, text=APP_DISPLAY_NAME, bg=BG, fg=FG, font=("Microsoft YaHei UI", 16, "bold")).pack(side="left")
        self._make_btn(top, "修改配置 / 环境修复", self.show_setup_wizard).pack(side="right")

        # 1. 状态与主操作卡片
        hero = tk.Frame(self.container, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        hero.pack(fill="x", pady=(0, 12))
        h_in = tk.Frame(hero, bg=CARD)
        h_in.pack(fill="x", padx=20, pady=18)

        status_line = tk.Frame(h_in, bg=CARD)
        status_line.pack(fill="x", pady=(0, 8))
        if ready:
            self.lbl_srv_dot = tk.Label(status_line, text="● 本机配置已完成", bg=CARD, fg=SUCCESS, font=("Microsoft YaHei UI", 12, "bold"))
            self.lbl_srv_hint = tk.Label(status_line, text="请确认下方配置无误后直接进入字幕窗口", bg=CARD, fg=MUTED, font=("Microsoft YaHei UI", 9))
        else:
            self.lbl_srv_dot = tk.Label(status_line, text="● 本机配置未完成", bg=CARD, fg=WARN, font=("Microsoft YaHei UI", 12, "bold"))
            hint_msg = f"当前缺少：{ '、'.join(missing_items) }，请先一键补齐配置"
            self.lbl_srv_hint = tk.Label(status_line, text=hint_msg, bg=CARD, fg=WARN, font=("Microsoft YaHei UI", 9))
        self.lbl_srv_dot.pack(side="left")
        self.lbl_srv_hint.pack(side="left", padx=12)

        cta_row = tk.Frame(h_in, bg=CARD)
        cta_row.pack(fill="x", pady=(6, 4))
        self._cta_row = cta_row
        self.btn_stop_srv = self._make_btn(cta_row, "停止字幕服务", self._stop_server, kind="danger")
        if ready:
            self.btn_start_srv = self._make_btn(cta_row, "确认配置并进入字幕窗口", self._on_launcher_primary, kind="primary")
            self.btn_start_srv.pack(side="left", padx=(0, 10))
        else:
            self.btn_start_srv = self._make_btn(cta_row, "前往完成配置", self.show_setup_wizard, kind="primary")
            self.btn_start_srv.pack(side="left", padx=(0, 10))

        self._make_btn(cta_row, "打开导出目录", self._open_exports).pack(side="left", padx=(0, 8))
        self.var_skip_confirm = tk.BooleanVar(value=auto_launch)
        tk.Checkbutton(
            cta_row, text="下次打开自动启动并进入字幕",
            variable=self.var_skip_confirm, command=self._persist_autolaunch_pref,
            bg=CARD, fg=MUTED, selectcolor="#0f1520", activebackground=CARD, activeforeground=FG,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="right")

        # 2. 当前配置确认摘要卡（兼顾选项说明与具体模型规格，便于核对调整）
        hw = detect()
        eff_asr, eff_tier = resolve_quality_preset(
            preset,
            hw,
            explicit_tier=(str(cfg.get("tier")) if cfg.get("tier") in ("1.8b", "7b") else None),
            explicit_asr=(str(cfg.get("asr_model") or settings["ASR_MODEL"]) or None),
        )
        spec_rows = build_model_specs_summary(
            hw,
            asr_model=eff_asr,
            tier=eff_tier,
            refine_tier=refine_tier,
            target_lang=target_lang,
        )
        summary = self._make_card(self.container, "当前生效配置与模型规格确认")
        rows = [
            ("识别与翻译方向：", f"{_ASR_LANG_TO_ZH.get(asr_lang, asr_lang)}  →  {_TARGET_TO_ZH.get(target_lang, target_lang)}"),
            ("方案与辅助开关：", f"{_PRESET_TO_ZH.get(preset, _PRESET_TO_ZH['balanced'])} | 智能降噪：{'开' if denoise else '关'} | {_REFINE_TO_ZH.get(refine_tier, REFINE_CHOICES[0][1])}"),
            *spec_rows,
            ("默认收音：", _AUDIO_TO_ZH.get(self._audio_source, "电脑声音 + 麦克风")),
            ("保存与导出位置：", str(self.data_dir / "exports")),
        ]
        s_grid = tk.Frame(summary, bg=CARD)
        s_grid.pack(fill="x")
        for idx, (k, v) in enumerate(rows):
            tk.Label(s_grid, text=k, bg=CARD, fg=MUTED, width=16, anchor="w", font=("Microsoft YaHei UI", 9)).grid(row=idx, column=0, sticky="w", pady=4)
            tk.Label(s_grid, text=v, bg=CARD, fg=FG, anchor="w", font=("Microsoft YaHei UI", 9)).grid(row=idx, column=1, sticky="w", pady=4)

        # 3. 底部快捷辅助 + 可折叠详情日志
        util_bar = tk.Frame(self.container, bg=BG)
        util_bar.pack(fill="x", pady=(0, 6))
        self._log_open = False
        self.btn_log_toggle = self._make_btn(util_bar, "▶ 查看运行详情", self._toggle_run_log)
        self.btn_log_toggle.pack(side="left")
        self._make_btn(util_bar, "打开软件目录", lambda: open_directory(self.install_dir)).pack(side="left", padx=8)
        self._make_btn(util_bar, "创建桌面快捷方式", self._recreate_shortcut).pack(side="left")

        self.run_log_card = tk.Frame(self.container, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        self.run_log = scrolledtext.ScrolledText(
            self.run_log_card, height=9, bg="#090d14", fg="#cbd5e1", relief="flat",
            highlightbackground=BORDER, highlightthickness=1, font=("Consolas", 9),
        )
        self.run_log.pack(fill="both", expand=True, padx=12, pady=10)
        self._append_log(self.run_log, f"[状态] 配置已完成，软件目录：{self.install_dir}")

        if ready and auto_launch:
            self.root.after(250, self._start_server)

    def _toggle_run_log(self) -> None:
        self._log_open = not self._log_open
        if self._log_open:
            self.run_log_card.pack(fill="both", expand=True)
            self.btn_log_toggle.configure(text="▼ 收起运行详情")
        else:
            self.run_log_card.pack_forget()
            self.btn_log_toggle.configure(text="▶ 查看运行详情")

    def _persist_autolaunch_pref(self) -> None:
        if self.existing_cfg is None:
            return
        self.existing_cfg["auto_launch_subtitle"] = bool(self.var_skip_confirm.get())
        save_portable_config(self.install_dir, self.existing_cfg)

    def _resolve_target_python(self) -> str:
        saved = (self.existing_cfg or {}).get("python_exe")
        if saved and Path(saved).is_file():
            return str(saved)
        py_exe, _, _ = find_best_python(self.install_dir)
        if py_exe:
            return py_exe
        raise RuntimeError("运行环境不完整，请点击右上角「修改配置 / 环境修复」。")

    def _service_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.update(read_env_dict(self.install_dir / ".env"))
        env["SHISHIZIMU_HOME"] = str(self.install_dir)
        env["PYTHONIOENCODING"] = "utf-8"
        if not env.get("MODELS_DIR"):
            env["MODELS_DIR"] = str(self.data_dir / "models")
        if not env.get("EXPORT_DIR"):
            env["EXPORT_DIR"] = str(self.data_dir / "exports")
        if not env.get("HF_HOME"):
            env["HF_HOME"] = str(self.data_dir / "models" / ".cache" / "huggingface")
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
        if self._server_proc is not None and self._server_proc.poll() is None or self._busy:
            return
        try:
            py_exe = self._resolve_target_python()
        except RuntimeError as exc:
            messagebox.showwarning(APP_DISPLAY_NAME, str(exc))
            return

        cfg = self.existing_cfg or {}
        settings = read_ui_env_settings(self.install_dir)
        hw = detect()
        raw_preset = str(cfg.get("quality_preset") or "balanced")
        preset = "balanced" if raw_preset == "auto" else raw_preset
        eff_asr, eff_tier = resolve_quality_preset(
            preset,
            hw,
            explicit_tier=(str(cfg.get("tier")) if cfg.get("tier") in ("1.8b", "7b") else None),
            explicit_asr=(str(cfg.get("asr_model") or settings["ASR_MODEL"]) or None),
        )
        refine_tier = _resolve_cfg_refine_tier(cfg, settings)

        # 启动服务前先检查当前档位所需模型是否已就绪；优先本地秒迁，真缺失则先用 6 线程直链补齐
        ready, missing = quick_check_installation(
            self.install_dir,
            self.data_dir,
            asr_model=eff_asr,
            tier=eff_tier,
            refine_tier=refine_tier,
        )
        missing_models = [m for m in missing if m in ("语音模型", "翻译模型", "润色模型")]
        if missing_models and "语音模型" in missing_models and migrate_host_asr_cache(self.data_dir, eff_asr):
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
            self.btn_start_srv.configure(text="正在准备缺失模型...", state="disabled", bg="#334155")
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

        self._launch_start_py(py_exe)

    def _launch_start_py(self, py_exe: str) -> None:
        self._service_ready = False
        self.btn_start_srv.configure(text="正在启动字幕窗口...", state="disabled", bg="#334155")
        if hasattr(self, "btn_stop_srv"):
            self.btn_stop_srv.pack(side="left", padx=(0, 10), after=self.btn_start_srv)
        self.lbl_srv_dot.configure(text="● 正在启动字幕服务...", fg=WARN)
        self.lbl_srv_hint.configure(text="正在启动引擎，就绪后自动打开字幕窗口…", fg=MUTED)

        env = self._service_env()
        self._sub_port = env.get("PORT", "8000")
        tier = (self.existing_cfg or {}).get("tier") or "auto"
        cmd = [py_exe, "-u", str(self.install_dir / "start.py"), "--replace"]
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
                    self._ui_queue.put(("run_log", line))
                    m = re.search(r"(?:http://localhost:|subtitle service on :)(\d+)", line)
                    if m:
                        self._ui_queue.put(("srv_port", m.group(1)))
                    if "=== READY ===" in line:
                        self._ui_queue.put(("srv_ready", None))
            rc = proc.wait()
            self._ui_queue.put(("srv_exit", rc))

        threading.Thread(target=_reader, args=(self._server_proc,), daemon=True).start()

    def _stop_server(self) -> None:
        self._stop_agent()
        terminate_process_tree(self._server_proc)
        self._server_proc = None
        self._service_ready = False
        if self._active_view == "launcher":
            self.btn_start_srv.configure(
                text="确认配置并进入字幕窗口", state="normal",
                bg=PRIMARY, activebackground=PRIMARY_HOVER,
            )
            if hasattr(self, "btn_stop_srv"):
                self.btn_stop_srv.pack_forget()
            self.lbl_srv_dot.configure(text="● 本机配置已完成", fg=SUCCESS)
            self.lbl_srv_hint.configure(text="服务已停止，可随时再次进入", fg=MUTED)

    def _start_agent_if_needed(self) -> None:
        if self._audio_source != "agent_mix":
            return
        if self._agent_proc is not None and self._agent_proc.poll() is None:
            return
        try:
            py_exe = self._resolve_target_python()
        except RuntimeError:
            return
        env = self._service_env()
        ws_url = f"ws://127.0.0.1:{self._sub_port}/asr?mode=full"
        cmd = [py_exe, "-u", str(self.install_dir / "audio_agent.py"), "--server", ws_url]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0
        self._agent_proc = subprocess.Popen(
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
                    self._ui_queue.put(("run_log", f"[音频] {line}"))
            rc = proc.wait()
            self._ui_queue.put(("agent_exit", rc))

        threading.Thread(target=_reader, args=(self._agent_proc,), daemon=True).start()

    def _stop_agent(self) -> None:
        if self._agent_proc is not None:
            terminate_process_tree(self._agent_proc)
            self._agent_proc = None

    def _open_subtitle(self, app_mode: bool = True) -> None:
        self._start_agent_if_needed()
        url = subtitle_page_url(self._sub_port, self._audio_source)
        open_subtitle_window(url, app_mode=app_mode)

    def _open_exports(self) -> None:
        os.environ["SHISHIZIMU_HOME"] = str(self.install_dir)
        exp_dir = self.data_dir / "exports"
        if not exp_dir.exists():
            exp_dir = default_export_dir()
        open_directory(exp_dir)

    def _recreate_shortcut(self) -> None:
        exe_path = self.install_dir / "实时字幕1.0.exe"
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
                if kind == "probe_done":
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
                        messagebox.showinfo(
                            APP_DISPLAY_NAME,
                            f"全部配置已完成！\n\n软件目录：{cfg['install_dir']}\n后续双击桌面「{APP_DISPLAY_NAME}」图标确认即可开始字幕。",
                        )
                        self.show_launcher(cfg)  # type: ignore[arg-type]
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
                            py_exe = self._resolve_target_python()
                            self._launch_start_py(py_exe)
                        except RuntimeError as exc:
                            messagebox.showwarning(APP_DISPLAY_NAME, str(exc))
                    else:
                        if self._active_view == "launcher" and hasattr(self, "btn_start_srv"):
                            self.btn_start_srv.configure(
                                text="确认配置并进入字幕窗口", state="normal",
                                bg=PRIMARY, activebackground=PRIMARY_HOVER,
                            )
                            self.lbl_srv_dot.configure(text="● 模型尚未下载完成", fg=WARN)
                            self.lbl_srv_hint.configure(text="部分模型下载失败，请检查网络或点下方「查看运行详情」", fg=WARN)
                elif kind == "srv_port":
                    self._sub_port = str(payload)
                elif kind == "srv_ready":
                    self._service_ready = True
                    if self._active_view == "launcher" and hasattr(self, "lbl_srv_dot"):
                        self.btn_start_srv.configure(
                            text="重新打开字幕窗口", state="normal",
                            bg="#059669", activebackground="#047857",
                        )
                        self.lbl_srv_dot.configure(text="● 字幕服务运行中", fg=SUCCESS)
                        self.lbl_srv_hint.configure(text="已打开独立字幕窗口；关闭本软件将停止后台服务", fg=MUTED)
                    self._open_subtitle(True)
                    try:
                        self.root.iconify()
                    except Exception:
                        pass
                elif kind == "srv_exit":
                    if self._server_proc is not None:
                        self._server_proc = None
                        self._service_ready = False
                        self._stop_agent()
                        if self._active_view == "launcher" and hasattr(self, "btn_start_srv"):
                            self.btn_start_srv.configure(
                                text="确认配置并进入字幕窗口", state="normal",
                                bg=PRIMARY, activebackground=PRIMARY_HOVER,
                            )
                            if hasattr(self, "btn_stop_srv"):
                                self.btn_stop_srv.pack_forget()
                            self.lbl_srv_dot.configure(text="● 本机配置已完成", fg=SUCCESS)
                            self.lbl_srv_hint.configure(text=f"服务已退出（代码 {payload}），如需查看请点下方「查看运行详情」", fg=MUTED)
                elif kind == "agent_exit":
                    self._agent_proc = None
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
            self._stop_server()
        else:
            self._stop_agent()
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
        ready, missing = quick_check_installation(target)
        print(json.dumps({
            "install_dir": target,
            "configured": ready,
            "missing": missing,
        }, ensure_ascii=False, indent=2))
        return

    app = DesktopApp(force_setup=args.setup, initial_dir=args.install_dir or None)
    app.run()


if __name__ == "__main__":
    main()
