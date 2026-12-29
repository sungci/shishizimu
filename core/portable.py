"""可移植运行时、PC 环境探测与一键自动部署/依赖安装引擎。

职责：
  1. 扫描本机运行环境（CPU/内存/GPU、Python 解释器、ffmpeg、llama-server、依赖库、离线模型、磁盘余量）
  2. 引导并持久化安装目录与数据/运行目录配置（portable.json + 本机引导索引）
  3. 同步程序运行时文件到安装目录，并在缺失时自动创建 .venv 或便携 Python 运行时
  4. 按需自动安装 Python 依赖、便携版 ffmpeg、llama-server 与离线模型
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from . import APP_DISPLAY_NAME, EXE_NAME, __version__, xasr
from .streamrevise import is_streamrevise
from .env import load_env
from .hardware import Hardware, detect
from .net_speed import normalize_download_source, race_endpoints, select_fastest_urls
from .paths import (
    BUNDLE_DIR,
    find_ffmpeg,
    find_gguf,
    find_llama_server,
    find_refine_gguf,
    hf_hub_cache_dir,
    hf_model_cached,
    hf_repo_dir_name,
    is_windows,
)

CONFIG_FILENAME = "portable.json"

# Windows CI run 51717132297. The same 2.0.4 version string also exists on
# older, leaking bindings, so pin the actual build and its complete manifest.
SHERPA_REVISION = "2fc80d54"
ORT_VERSION = "1.32.0"
NATIVE_MANIFEST_SHA256 = "0a1448d70beed0cbffed053bad9ca830af11d07dff8616cbe32b64f60274ebd6"

REQUIRED_MODULES: tuple[tuple[str, str], ...] = (
    ("sherpa_onnx", "sherpa-onnx"),
    ("onnxruntime", "onnxruntime"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("httpx", "httpx"),
    ("huggingface_hub", "huggingface_hub"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("soundcard", "soundcard"),
    ("websockets", "websockets"),
)

LIGHT_PKGS: tuple[str, ...] = (
    "fastapi", "httpx", "uvicorn", "huggingface_hub",
    "soundcard", "numpy", "scipy", "websockets",
)
HEAVY_PKGS: tuple[str, ...] = (
    "sherpa-onnx", "onnxruntime",
)

PYPI_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"
PYPI_OFFICIAL = "https://pypi.org/simple"
PYPI_INDEXES: tuple[tuple[str, str], ...] = (
    ("清华 PyPI 镜像", PYPI_MIRROR),
    ("PyPI 官方", PYPI_OFFICIAL),
    ("阿里云 PyPI 镜像", "https://mirrors.aliyun.com/pypi/simple"),
)
PYTORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu124"
PYTORCH_CUDA_INDEXES: tuple[str, ...] = (
    "https://mirrors.aliyun.com/pytorch-wheels/cu124",
    "https://mirror.sjtu.edu.cn/pytorch-wheels/cu124",
    PYTORCH_CUDA_INDEX,
)
PYTORCH_CUDA_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("阿里云 CUDA 镜像", PYTORCH_CUDA_INDEXES[0]),
    ("上交大 CUDA 镜像", PYTORCH_CUDA_INDEXES[1]),
    ("PyTorch 官方 cu124", PYTORCH_CUDA_INDEX),
)
HF_OFFICIAL = "https://huggingface.co"
HF_MIRROR = "https://hf-mirror.com"
VCREDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"

DOWNLOAD_SOURCE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "自动测速选最快通道（国内/海外通用，推荐）"),
    ("mirror", "优先国内高速镜像（清华/阿里云/HF-Mirror/魔搭）"),
    ("official", "优先海外官方直连（PyPI/PyTorch/HuggingFace）"),
)

REFINE_CHOICES: tuple[tuple[str, str], ...] = (
    ("none", "不开启（默认直译，响应最快）"),
    ("1.5b", "轻量润色 · Qwen2.5-1.5B（推荐，约 1.1 GB）"),
    ("3b", "高清润色 · Qwen2.5-3B（更精准，约 2.1 GB）"),
)

PYTHON_EMBED_URLS: tuple[str, ...] = (
    "https://mirrors.huaweicloud.com/python/3.12.9/python-3.12.9-embed-amd64.zip",
    "https://www.python.org/ftp/python/3.12.9/python-3.12.9-embed-amd64.zip",
)
FFMPEG_WIN_URLS: tuple[str, ...] = (
    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
)

LICENSE_FILES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_LICENSES.txt")
RUNTIME_FILES: tuple[str, ...] = (
    "03_server.py",
    "start.py",
    "bootstrap.py",
    "doctor.py",
    "download_model.py",
    "audio_agent.py",
    "menu.py",
    "subtitle.html",
    ".env.example",
    "使用说明.md",
    *LICENSE_FILES,
)
RUNTIME_DIRS: tuple[str, ...] = ("core", "assets", "glossaries", "native-runtime")

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]

_PROBE_LOCK = threading.Lock()
_SETUP_PROCS_LOCK = threading.Lock()
_ACTIVE_SETUP_PROCS: set[subprocess.Popen] = set()

QUALITY_PRESETS: tuple[tuple[str, str], ...] = (
    ("fast", "快速 · 优先低延迟"),
    ("balanced", "均衡 · 推荐"),
    ("accurate", "高精度 · 适合高配独显"),
)

AUDIO_SOURCE_CHOICES: tuple[tuple[str, str], ...] = (
    ("agent_mix", "电脑声音 + 麦克风（客户端会议）"),
    ("mic", "仅麦克风（现场会议）"),
    ("mix", "标签页 + 麦克风（网页会议）"),
)


def normalize_audio_source(raw: str | None) -> str:
    """规范化收音来源选项（兼容旧版 tab，默认电脑声音+麦克风）。"""
    val = str(raw or "").strip().lower()
    if val in ("agent_mix", "agent"):
        return "agent_mix"
    if val == "mic":
        return "mic"
    if val in ("mix", "tab"):
        return "mix"
    return "agent_mix"


def hf_repo_id_for_asr(model_size: str) -> str:
    """将 ASR 模型尺寸映射为 HuggingFace 仓库 ID。"""
    dir_name = hf_repo_dir_name(model_size)
    if dir_name.startswith("models--"):
        parts = dir_name[len("models--"):].split("--", 1)
        if len(parts) == 2:
            return f"{parts[0]}/{parts[1]}"
    return f"Systran/faster-whisper-{model_size}"


def resolve_quality_preset(
    preset: str,
    hw: Hardware | None = None,
    *,
    explicit_tier: str | None = None,
    explicit_asr: str | None = None,
) -> tuple[str, str]:
    """Choose a single CPU recognizer. Accelerator budget belongs to HY-MT."""
    asr = explicit_asr if explicit_asr in xasr.MODELS else xasr.DEFAULT
    if explicit_tier in ("1.8b", "7b"):
        return asr, explicit_tier
    hw_obj = hw or detect()
    large = preset == "accurate" and hw_obj.has_nvidia and hw_obj.vram_gb >= 8
    return asr, "7b" if large else "1.8b"


def _win_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0


def default_install_dir() -> Path:
    """建议默认安装目录（免管理员权限，位于 LocalAppData 下，或便携当前盘目录）。"""
    if is_windows():
        local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
        if local_app:
            return Path(local_app) / "RealtimeSubtitle" / __version__
    return Path.home() / "RealtimeSubtitle" / __version__


def pointer_file_path() -> Path:
    """记录最近安装位置的小型引导索引，避免从桌面/下载目录启动主程序时找不到已装目录。"""
    if is_windows():
        local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
        if local_app:
            return Path(local_app) / "RealtimeSubtitle" / __version__ / "install.json"
    return Path.home() / f".realtime_subtitle_install_{__version__}.json"


def config_path_for(install_dir: str | Path) -> Path:
    return Path(install_dir).expanduser().resolve() / CONFIG_FILENAME


def load_portable_config(install_dir: str | Path) -> dict[str, Any] | None:
    cfg = config_path_for(install_dir)
    if not cfg.is_file():
        return None
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def save_portable_config(install_dir: str | Path, payload: dict[str, Any]) -> Path:
    target_dir = Path(install_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    cfg = target_dir / CONFIG_FILENAME
    cfg.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 非完全 U 盘只读隔离需求下，同步记录到本机索引，便于用户重开下载包的 exe 时自动引导。
    ptr = pointer_file_path()
    try:
        ptr.parent.mkdir(parents=True, exist_ok=True)
        ptr.write_text(
            json.dumps(
                {
                    "install_dir": str(target_dir),
                    "data_dir": payload.get("data_dir", str(target_dir)),
                    "portable_mode": bool(payload.get("portable_mode", True)),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    return cfg


def detect_existing_installation(current_dir: Path | None = None) -> dict[str, Any] | None:
    """优先识别当前目录（便携免安装态），其次读取本机安装索引。"""
    cur = current_dir or (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parent.parent
    )
    local_cfg = load_portable_config(cur)
    if local_cfg and (local_cfg.get("portable_mode") or (cur / "03_server.py").is_file()):
        if local_cfg.get("portable_mode"):
            local_cfg.update(install_dir=str(cur.resolve()), data_dir=str(cur.resolve()))
        else:
            local_cfg.setdefault("install_dir", str(cur))
        return local_cfg

    # A new or incomplete portable folder owns its setup even before deployment.
    if config_path_for(cur).exists():
        return None

    ptr = pointer_file_path()
    if ptr.is_file():
        try:
            ptr_data = json.loads(ptr.read_text(encoding="utf-8"))
            inst = Path(ptr_data.get("install_dir", ""))
            cfg = load_portable_config(inst)
            if cfg and (inst / "03_server.py").is_file():
                cfg.setdefault("install_dir", str(inst))
                return cfg
        except (OSError, ValueError):
            pass
    return None


def _python_version_of(exe: Path) -> tuple[int, int, int] | None:
    if not exe.is_file():
        return None
    if "windowsapps" in str(exe).lower():
        return None
    try:
        out = subprocess.check_output(
            [str(exe), "-c", "import sys; print('.'.join(map(str, sys.version_info[:3])))"],
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_win_flags(),
            timeout=5,
        ).strip()
        parts = tuple(int(p) for p in out.split(".")[:3])
        return parts if len(parts) == 3 else None  # type: ignore[return-value]
    except Exception:
        return None


def _is_supported_python(ver: tuple[int, int, int] | None) -> bool:
    if not ver:
        return False
    return ver[0] == 3 and 11 <= ver[1] <= 14


def find_best_python(install_dir: str | Path | None = None) -> tuple[str | None, tuple[int, int, int] | None, str]:
    """按优先级探测可用的 Python 解释器。

    返回 (python_exe_path, (major, minor, micro), source_kind)，
    source_kind 为 'venv' | 'portable' | 'system' | 'missing'。
    """
    if install_dir:
        base = Path(install_dir).expanduser().resolve()
        venv_py = base / ".venv" / ("Scripts/python.exe" if is_windows() else "bin/python")
        ver = _python_version_of(venv_py)
        if _is_supported_python(ver):
            return str(venv_py), ver, "venv"
        rt_py = base / "runtime" / ("python.exe" if is_windows() else "bin/python")
        ver = _python_version_of(rt_py)
        if _is_supported_python(ver):
            return str(rt_py), ver, "portable"

    candidates: list[Path] = []
    if not getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable))

    for cmd in ("python", "python3", "python3.13", "python3.12", "python3.11"):
        found = shutil.which(cmd)
        if found:
            candidates.append(Path(found))

    if is_windows():
        py_launcher = shutil.which("py")
        if py_launcher:
            for tag in ("-3.13", "-3.12", "-3.11", "-3.14"):
                try:
                    out = subprocess.check_output(
                        [py_launcher, tag, "-c", "import sys; print(sys.executable)"],
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        stderr=subprocess.DEVNULL,
                        creationflags=_win_flags(),
                        timeout=4,
                    ).strip()
                    if out:
                        candidates.append(Path(out))
                except Exception:
                    pass
        local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData/Local"))
        for root in (local_app / "Programs" / "Python", Path("C:/"), Path("C:/Program Files")):
            if not root.is_dir():
                continue
            for sub in sorted(root.glob("Python31[1-4]*"), reverse=True):
                candidates.append(sub / "python.exe")

    seen: set[str] = set()
    accepted: list[tuple[int, str, tuple[int, int, int]]] = []
    for cand in candidates:
        try:
            key = str(cand.resolve()).lower()
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        ver = _python_version_of(cand)
        if _is_supported_python(ver) and ver is not None:
            # 优先 3.11~3.13（score=0），其次 3.14（score=1）
            score = 0 if ver[1] <= 13 else 1
            accepted.append((score, str(cand.resolve()), ver))

    if accepted:
        accepted.sort(key=lambda item: (item[0], -item[2][1], -item[2][2]))
        _, path_str, ver = accepted[0]
        return path_str, ver, "system"
    return None, None, "missing"


def probe_python_packages(python_exe: str | Path) -> dict[str, bool]:
    """在目标 Python 运行时内用 find_spec 检测包就绪情况（不真正 import torch 等重库）。"""
    mods = [m for m, _ in REQUIRED_MODULES]
    code = (
        "import importlib.util, json\n"
        f"mods={mods!r}\n"
        "packages={m: importlib.util.find_spec(m) is not None for m in mods}\n"
        "if packages['onnxruntime'] and " + repr(is_windows()) + ":\n"
        "    try:\n"
        "        import onnxruntime as ort\n"
        f"        packages['onnxruntime']=ort.__version__ == {ORT_VERSION!r}\n"
        "    except (ImportError, OSError, RuntimeError, AttributeError):\n"
        "        packages['onnxruntime']=False\n"
        "print(json.dumps(packages))"
    )
    try:
        out = subprocess.check_output(
            [str(python_exe), "-B", "-c", code],
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_win_flags(),
            timeout=15,
        ).strip()
        data = json.loads(out)
        if isinstance(data, dict):
            return {m: bool(data.get(m, False)) for m in mods}
    except Exception:
        pass
    return {m: False for m in mods}


def free_disk_gb(path: str | Path) -> float:
    """向上寻找存在的父目录并查询剩余磁盘空间（GB）。"""
    p = Path(path).expanduser().resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        usage = shutil.disk_usage(p)
        return round(usage.free / (1024 ** 3), 2)
    except OSError:
        return 0.0


@dataclass
class RefineCapability:
    """本机是否具备运行内置翻译前语句润色引擎的条件与可选档位。"""

    capable: bool
    reason: str
    choices: tuple[str, ...] = ("none",)
    recommended_tier: str = "none"


def detect_refine_capabilities(hw: Hardware | None = None) -> RefineCapability:
    """根据本机显存/内存余量，判断内置语句润色引擎可支持的档位（不依赖任何外部软件）。"""
    hw_obj = hw or detect()
    if (hw_obj.has_nvidia and hw_obj.vram_gb >= 7.5) or (not hw_obj.has_nvidia and hw_obj.ram_gb >= 24.0):
        return RefineCapability(
            capable=True,
            reason="本机资源充裕，可直接使用内置引擎运行轻量或高清语句润色模型。",
            choices=("none", "1.5b", "3b"),
            recommended_tier="1.5b",
        )
    if (hw_obj.has_nvidia and hw_obj.vram_gb >= 6.0) or (not hw_obj.has_nvidia and hw_obj.ram_gb >= 16.0):
        return RefineCapability(
            capable=True,
            reason="本机支持运行内置轻量语句润色模型（Qwen2.5-1.5B）。",
            choices=("none", "1.5b"),
            recommended_tier="1.5b",
        )
    return RefineCapability(
        capable=False,
        reason="当前设备显存/内存余量偏紧凑，已自动跳过润色模型以保障实时字幕流畅度。",
        choices=("none",),
        recommended_tier="none",
    )


@dataclass
class EnvironmentReport:
    hw: Hardware
    recommendation: dict[str, Any]
    python_exe: str | None
    python_version: tuple[int, int, int] | None
    python_kind: str
    packages: dict[str, bool] = field(default_factory=dict)
    ffmpeg_path: str | None = None
    llama_server_path: str | None = None
    gguf_path: str | None = None
    refine_gguf_path: str | None = None
    refine_required: bool = False
    asr_cached: bool = False
    install_free_gb: float = 0.0
    data_free_gb: float = 0.0

    @property
    def missing_packages(self) -> list[str]:
        return [pip_name for mod, pip_name in REQUIRED_MODULES if not self.packages.get(mod, False)]

    @property
    def is_runtime_ready(self) -> bool:
        return (
            self.python_exe is not None
            and not self.missing_packages
            and self.ffmpeg_path is not None
            and self.llama_server_path is not None
            and self.gguf_path is not None
            and self.asr_cached
            and (not self.refine_required or self.refine_gguf_path is not None)
        )


def _read_env_value(env_path: Path, key: str) -> str:
    if not env_path.is_file():
        return ""
    for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, _, v = s.partition("=")
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return ""


def _matching_gguf_in_dir(
    models_dir: Path,
    tier: str | None = None,
    *,
    refine: bool = False,
) -> str | None:
    if not models_dir.is_dir():
        return None
    files = sorted(models_dir.glob("*.gguf"))
    if not files:
        return None
    filtered = [
        f for f in files
        if (("qwen" in f.name.lower() or "refine" in f.name.lower()) and "hy-mt" not in f.name.lower()) is refine
    ]
    if not filtered:
        return None
    norm = (tier or "").strip().lower()
    if not refine and norm in ("", "auto", "1.8b"):
        return next((str(f) for f in filtered if f.is_file() and is_streamrevise(f)), None)
    if norm and norm not in ("auto", "none"):
        for f in filtered:
            if norm in f.name.lower():
                return str(f)
        return None
    return str(filtered[0])


def _asr_ready(inst: Path, models_dir: Path, cfg: dict, size: str) -> bool:
    if size in xasr.MODELS:
        return xasr.ready(models_dir, size)
    hub = models_dir / ".cache" / "huggingface" / "hub"
    isolated = bool(cfg.get("portable_mode", True)) or bool(_read_env_value(inst / ".env", "HF_HOME"))
    return hf_model_cached(size, cache_dir=hub) or (
        not isolated and hf_model_cached(size, cache_dir=hf_hub_cache_dir())
    )


def quick_check_installation(
    install_dir: str | Path,
    data_dir: str | Path | None = None,
    *,
    asr_model: str | None = None,
    tier: str | None = None,
    refine_tier: str | None = None,
) -> tuple[bool, list[str]]:
    """快速本地就绪校验（不启动任何子进程，用于快捷方式打开后秒级确认状态）。"""
    inst = Path(install_dir).expanduser().resolve()
    data = Path(data_dir).expanduser().resolve() if data_dir else inst
    missing: list[str] = []

    if not ((inst / "03_server.py").is_file() and (inst / "start.py").is_file() and (inst / "subtitle.html").is_file()):
        missing.append("应用程序文件")

    cfg = load_portable_config(inst) or {}
    saved_py = str(cfg.get("python_exe") or "").strip()
    venv_py = inst / ".venv" / ("Scripts/python.exe" if is_windows() else "bin/python")
    rt_py = inst / "runtime" / ("python.exe" if is_windows() else "bin/python")
    if not (venv_py.is_file() or rt_py.is_file() or (saved_py and Path(saved_py).is_file())):
        missing.append("运行环境")
    if is_windows():
        try:
            native_files(inst / "native-runtime")
        except ValueError:
            missing.append("语音识别运行库")

    local_ff = inst / "bin" / ("ffmpeg.exe" if is_windows() else "ffmpeg")
    if not (local_ff.is_file() or shutil.which("ffmpeg")):
        missing.append("音频组件")

    with _PROBE_LOCK:
        old_home = os.environ.get("SHISHIZIMU_HOME")
        os.environ["SHISHIZIMU_HOME"] = str(inst)
        try:
            llama_ok = (inst / "bin" / ("llama-server.exe" if is_windows() else "llama-server")).is_file() or find_llama_server() is not None
        finally:
            if old_home is None:
                os.environ.pop("SHISHIZIMU_HOME", None)
            else:
                os.environ["SHISHIZIMU_HOME"] = old_home
    if not llama_ok:
        missing.append("翻译引擎")

    target_tier = tier if tier in ("1.8b", "7b") else (str(cfg.get("tier") or "") if cfg.get("tier") in ("1.8b", "7b") else None)
    models_dir = data / "models"
    gguf_path = _matching_gguf_in_dir(models_dir, target_tier, refine=False)
    if not gguf_path and target_tier == "7b":
        found_gguf = find_gguf(target_tier)
        if found_gguf and target_tier in found_gguf.name.lower():
            gguf_path = str(found_gguf)
    if not gguf_path:
        missing.append("翻译模型")

    eff_refine = refine_tier if refine_tier in ("none", "1.5b", "3b") else (
        str(cfg.get("refine_tier") or _read_env_value(inst / ".env", "REFINE_TIER") or ("1.5b" if cfg.get("asr_refine") else "none"))
    )
    if eff_refine in ("1.5b", "3b"):
        ref_path = _matching_gguf_in_dir(models_dir, eff_refine, refine=True)
        if not ref_path:
            with _PROBE_LOCK:
                old_m = os.environ.get("MODELS_DIR")
                os.environ["MODELS_DIR"] = str(models_dir)
                try:
                    found_ref = find_refine_gguf(eff_refine)
                finally:
                    if old_m is None:
                        os.environ.pop("MODELS_DIR", None)
                    else:
                        os.environ["MODELS_DIR"] = old_m
                ref_path = str(found_ref) if found_ref else None
        if not ref_path:
            missing.append("润色模型")

    target_asr = asr_model or cfg.get("asr_model") or xasr.DEFAULT
    asr_ok = _asr_ready(inst, models_dir, cfg, target_asr)
    if not asr_ok:
        missing.append("语音模型")

    return len(missing) == 0, missing


def _exe_seed_bin_dir() -> Path | None:
    """当以冻结 exe 运行时，返回同目录下自带的预置 bin/ 目录（用于随包分发引擎的免下载探测）。"""
    if getattr(sys, "frozen", False):
        cand = Path(sys.executable).resolve().parent / "bin"
        if cand.is_dir():
            return cand
    return None


def _resolve_real_ffmpeg(path_str: str | None) -> str | None:
    """跳过 Chocolatey 392KB shim，尽量解析出可直接拷贝分发的真实静态 ffmpeg.exe。"""
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    if is_windows() and "chocolatey" in str(p).lower() and p.stat().st_size < 1_000_000:
        choco_lib = p.parent.parent / "lib"
        if choco_lib.is_dir():
            for cand in choco_lib.rglob("ffmpeg.exe"):
                if cand.is_file() and cand.stat().st_size > 5_000_000:
                    return str(cand)
    return str(p)


def probe_environment(
    install_dir: str | Path,
    data_dir: str | Path | None = None,
    *,
    asr_model: str | None = None,
    tier: str | None = None,
    refine_tier: str | None = None,
) -> EnvironmentReport:
    """全面扫描目标 PC 与指定目录环境。"""
    inst = Path(install_dir).expanduser().resolve()
    data = Path(data_dir).expanduser().resolve() if data_dir else inst

    with _PROBE_LOCK:
        old_home = os.environ.get("SHISHIZIMU_HOME")
        old_models = os.environ.get("MODELS_DIR")
        os.environ["SHISHIZIMU_HOME"] = str(inst)
        os.environ["MODELS_DIR"] = str(data / "models")
        try:
            hw = detect()
            rec = hw.recommend()
            py_exe, py_ver, py_kind = find_best_python(inst)
            pkgs = probe_python_packages(py_exe) if py_exe else {m: False for m, _ in REQUIRED_MODULES}

            if is_windows() and py_exe:
                pkgs["sherpa_onnx"] = _bundled_sherpa(inst, py_exe)
            seed_bin = _exe_seed_bin_dir()
            ff_name = "ffmpeg.exe" if is_windows() else "ffmpeg"
            local_ffmpeg = inst / "bin" / ff_name
            seed_ffmpeg = (seed_bin / ff_name) if seed_bin else None
            if local_ffmpeg.is_file():
                ff = str(local_ffmpeg)
            elif seed_ffmpeg and seed_ffmpeg.is_file():
                ff = str(seed_ffmpeg)
            else:
                ff = _resolve_real_ffmpeg(find_ffmpeg()) or find_ffmpeg()

            ll_name = "llama-server.exe" if is_windows() else "llama-server"
            local_llama = inst / "bin" / ll_name
            seed_llama = (seed_bin / ll_name) if seed_bin else None
            if local_llama.is_file():
                llama = str(local_llama)
            elif seed_llama and seed_llama.is_file():
                llama = str(seed_llama)
            else:
                llama = find_llama_server()

            cfg = load_portable_config(inst) or {}
            target_tier = tier if tier in ("1.8b", "7b") else (str(cfg.get("tier") or "") if cfg.get("tier") in ("1.8b", "7b") else None)
            models_dir = data / "models"
            gguf = _matching_gguf_in_dir(models_dir, target_tier, refine=False)
            if not gguf and target_tier == "7b":
                found_gguf = find_gguf(target_tier)
                if found_gguf and target_tier in found_gguf.name.lower():
                    gguf = str(found_gguf)

            eff_refine = refine_tier if refine_tier in ("none", "1.5b", "3b") else (
                str(cfg.get("refine_tier") or _read_env_value(inst / ".env", "REFINE_TIER") or "none")
            )
            refine_required = eff_refine in ("1.5b", "3b")
            refine_gguf: str | None = None
            if refine_required:
                refine_gguf = _matching_gguf_in_dir(models_dir, eff_refine, refine=True)
                if not refine_gguf:
                    found_ref = find_refine_gguf(eff_refine)
                    refine_gguf = str(found_ref) if found_ref else None

            target_asr = asr_model or cfg.get("asr_model") or xasr.DEFAULT
            asr_ok = _asr_ready(inst, models_dir, cfg, target_asr)

            return EnvironmentReport(
                hw=hw,
                recommendation=rec,
                python_exe=py_exe,
                python_version=py_ver,
                python_kind=py_kind,
                packages=pkgs,
                ffmpeg_path=ff,
                llama_server_path=llama,
                gguf_path=gguf,
                refine_gguf_path=refine_gguf,
                refine_required=refine_required,
                asr_cached=asr_ok,
                install_free_gb=free_disk_gb(inst),
                data_free_gb=free_disk_gb(data),
            )
        finally:
            if old_home is None:
                os.environ.pop("SHISHIZIMU_HOME", None)
            else:
                os.environ["SHISHIZIMU_HOME"] = old_home
            if old_models is None:
                os.environ.pop("MODELS_DIR", None)
            else:
                os.environ["MODELS_DIR"] = old_models


def terminate_active_setup_procs() -> int:
    """关闭向导或退出应用时强制清理仍在进行的后台下载/安装子进程树，防止残留占用 .lock。"""
    with _SETUP_PROCS_LOCK:
        procs = list(_ACTIVE_SETUP_PROCS)
        _ACTIVE_SETUP_PROCS.clear()
    killed = 0
    for proc in procs:
        if proc.poll() is not None:
            continue
        killed += 1
        try:
            if is_windows():
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=_win_flags(),
                    timeout=6,
                )
            else:
                proc.terminate()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    return killed


def _cleanup_orphan_download_procs(install_dir: Path, data_dir: Path, log: LogFn) -> int:
    """清理同一目录下因旧窗口强制关闭留下的孤儿 download_model.py 进程及其过期 .lock。"""
    if not is_windows():
        return 0
    killed = 0
    inst_low = str(install_dir.resolve()).lower()
    try:
        out = subprocess.check_output(
            [
                "powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                "ForEach-Object { \"$($_.ProcessId)|$($_.ParentProcessId)|$($_.CommandLine)\" }",
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
            creationflags=_win_flags(),
            timeout=6,
        )
        live_pids: set[int] = set()
        dl_rows: list[tuple[int, int, str]] = []
        for raw in out.splitlines():
            parts = raw.split("|", 2)
            if len(parts) != 3 or not parts[0].strip().isdigit():
                continue
            pid = int(parts[0].strip())
            ppid = int(parts[1].strip()) if parts[1].strip().isdigit() else 0
            cmd = parts[2].strip()
            live_pids.add(pid)
            if "download_model.py" in cmd.lower() and inst_low in cmd.lower() and pid != os.getpid():
                dl_rows.append((pid, ppid, cmd))
        # 同时检查所有本版本启动器进程，避免误杀仍在正常前台运行的其他进程
        exe_out = subprocess.check_output(
            [
                "powershell", "-NoProfile", "-Command",
                f"Get-CimInstance Win32_Process -Filter \"Name='{EXE_NAME}'\" | ForEach-Object {{ $_.ProcessId }}",
            ],
            text=True, encoding="utf-8", errors="replace", stderr=subprocess.DEVNULL, creationflags=_win_flags(), timeout=5,
        )
        for tok in exe_out.split():
            if tok.strip().isdigit():
                live_pids.add(int(tok.strip()))
        for pid, ppid, _cmd in dl_rows:
            if ppid not in live_pids:
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=_win_flags(), timeout=5,
                )
                killed += 1
    except Exception:
        return killed
    if killed:
        log(f"[清理] 已结束 {killed} 个上次异常退出遗留的模型下载进程。")
        dl_cache = data_dir / "models" / ".cache" / "huggingface" / "download"
        for lock_f in dl_cache.glob("*.lock") if dl_cache.is_dir() else ():
            try:
                lock_f.unlink(missing_ok=True)
            except OSError:
                pass
    return killed


def _stream_cmd(cmd: Sequence[str], log: LogFn, env: dict[str, str] | None = None, cwd: Path | None = None) -> int:
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=str(cwd) if cwd else None,
        creationflags=_win_flags(),
    )
    with _SETUP_PROCS_LOCK:
        _ACTIVE_SETUP_PROCS.add(proc)
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                log(line)
        return proc.wait()
    finally:
        with _SETUP_PROCS_LOCK:
            _ACTIVE_SETUP_PROCS.discard(proc)


def _download_file(urls: Sequence[str], dest: Path, log: LogFn) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        log(f"[下载] {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": f"RealtimeSubtitle-Installer/{__version__}"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_pct = -10
                while True:
                    chunk = resp.read(1024 * 128)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = int(done * 100 / total)
                        if pct >= last_pct + 20:
                            last_pct = pct
                            log(f"       已下载 {pct}% ({done // (1024 * 1024)} MB / {total // (1024 * 1024)} MB)")
            if dest.exists() and dest.stat().st_size > 0:
                return True
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            log(f"[重试] 下载失败（{exc}），尝试备用地址...")
    return False


def _copy_tree_merge(src: Path, dst: Path, *, keep_existing: bool = False) -> None:
    if not src.exists():
        return
    if src.resolve() == dst.resolve():
        return
    if src.resolve() in dst.resolve().parents:
        raise ValueError("目标目录不能位于待复制的源目录内。")
    def copy_item(source, target):
        if keep_existing and Path(target).exists():
            return str(target)
        return shutil.copy2(source, target)
    shutil.copytree(src, dst, dirs_exist_ok=True, copy_function=copy_item,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def _refine_env_updates(refine_tier: str) -> tuple[bool, str, dict[str, str]]:
    norm = (refine_tier or "none").strip().lower()
    if norm not in ("1.5b", "3b"):
        return False, "none", {
            "ASR_REFINE": "0",
            "REFINE_TIER": "none",
            "REFINE_URL": "",
            "REFINE_MODEL": "",
        }
    model_name = f"qwen2.5-{norm}-instruct"
    return True, norm, {
        "ASR_REFINE": "1",
        "REFINE_TIER": norm,
        "REFINE_URL": "",
        "REFINE_MODEL": model_name,
    }


def deploy_app_files(
    install_dir: str | Path,
    data_dir: str | Path,
    *,
    portable_mode: bool = True,
    tier: str = "auto",
    asr_model: str = xasr.DEFAULT,
    asr_lang: str = "auto",
    target_lang: str = "简体中文",
    denoise: bool = True,
    refine_tier: str = "none",
    log: LogFn = lambda _m: None,
) -> Path:
    """将应用源码/资源与配置同步到目标安装目录，并返回安装目录内的可执行路径或标识路径。"""
    inst = Path(install_dir).expanduser().resolve()
    data = Path(data_dir).expanduser().resolve()
    inst.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    (data / "models").mkdir(parents=True, exist_ok=True)
    (data / "exports").mkdir(parents=True, exist_ok=True)
    (inst / "bin").mkdir(parents=True, exist_ok=True)

    bundle = BUNDLE_DIR.resolve()
    exe_origin_dir = (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else bundle
    )

    for rel in RUNTIME_FILES:
        src = bundle / rel
        if not src.is_file() and (exe_origin_dir / rel).is_file():
            src = exe_origin_dir / rel
        dst = inst / rel
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    for dname in RUNTIME_DIRS:
        src_d = bundle / dname
        if not src_d.is_dir() and (exe_origin_dir / dname).is_dir():
            src_d = exe_origin_dir / dname
        if src_d.is_dir():
            _copy_tree_merge(src_d, inst / dname, keep_existing=dname == "glossaries")

    # 若随便携安装包附带了 models/ 或 bin/ 离线资源，一并复制到运行目录避免重复下载
    if exe_origin_dir != inst:
        seed_models = exe_origin_dir / "models"
        if seed_models.is_dir() and any(seed_models.glob("*.gguf")):
            log("[文件] 检测到同目录预置翻译模型，正在迁移到数据目录...")
            _copy_tree_merge(seed_models, data / "models", keep_existing=True)
        seed_bin = exe_origin_dir / "bin"
        if seed_bin.is_dir() and any(seed_bin.iterdir()):
            log("[文件] 检测到同目录预置工具，正在迁移到 bin 目录...")
            _copy_tree_merge(seed_bin, inst / "bin")

    # 写入/补全 .env（若尚未存在则从 .env.example 生成并写入目录配置）
    env_file = inst / ".env"
    example_file = inst / ".env.example"
    if not env_file.is_file():
        base_text = example_file.read_text(encoding="utf-8") if example_file.is_file() else ""
        env_file.write_text(base_text, encoding="utf-8")

    _, _, ref_env = _refine_env_updates(refine_tier)
    _upsert_env_keys(
        env_file,
        {
            "MODELS_DIR": "" if portable_mode and data == inst else str(data / "models"),
            "EXPORT_DIR": "" if portable_mode and data == inst else str(data / "exports"),
            "HF_HOME": str(data / "models" / ".cache" / "huggingface"),
            "ASR_MODEL": asr_model,
            "ASR_LANG": asr_lang,
            "TARGET_LANG": target_lang,
            "SOURCE_LANG": target_lang,
            "AUDIO_DENOISE": "1" if denoise else "0",
            "AUDIO_AGC": "1" if denoise else "0",
            **ref_env,
        },
    )

    # 若当前以冻结 exe 启动且不在 install_dir 中，将自身 exe 复制到 install_dir
    if getattr(sys, "frozen", False):
        cur_exe = Path(sys.executable).resolve()
        dst_exe = inst / EXE_NAME
        if cur_exe != dst_exe:
            try:
                shutil.copy2(cur_exe, dst_exe)
                log(f"[程序] 已部署桌面主程序：{dst_exe}")
            except OSError as exc:
                log(f"[警告] 复制主程序到安装目录失败（可手动拷贝）：{exc}")
        return dst_exe if dst_exe.is_file() else cur_exe

    return inst / EXE_NAME


def _upsert_env_keys(
    env_path: Path,
    updates: dict[str, str],
    only_if_missing_keys: Sequence[str] = (),
) -> None:
    lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines() if env_path.is_file() else []
    existing_keys: dict[str, int] = {}
    for idx, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k = s.partition("=")[0].strip()
        if k:
            existing_keys[k] = idx

    for k, v in updates.items():
        if k in existing_keys and k in only_if_missing_keys:
            continue
        if not v:
            # 空值表示清理覆盖，回归相对路径便携行为
            if k in existing_keys:
                lines[existing_keys[k]] = f"# {k}="
            continue
        rendered = f"{k}={v}"
        if k in existing_keys:
            lines[existing_keys[k]] = rendered
        else:
            lines.append(rendered)
    env_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def ensure_python_runtime(
    install_dir: str | Path,
    *,
    mirror_mode: str = "auto",
    log: LogFn = lambda _m: None,
) -> str:
    """确保安装目录拥有可用的隔离 Python 运行时（优先复用或新建 .venv，其次便携运行时）。"""
    inst = Path(install_dir).expanduser().resolve()
    py_exe, ver, kind = find_best_python(inst)
    if kind in ("venv", "portable") and py_exe:
        log(f"[Python] 使用已有隔离环境：{py_exe} ({ver[0]}.{ver[1]}.{ver[2]})")
        return py_exe

    venv_dir = inst / ".venv"
    venv_py = venv_dir / ("Scripts/python.exe" if is_windows() else "bin/python")
    if kind == "system" and py_exe:
        log(f"[Python] 检测到系统 Python {ver[0]}.{ver[1]}.{ver[2]} ({py_exe})，正在创建独立虚拟环境 .venv ...")
        rc = _stream_cmd([py_exe, "-m", "venv", str(venv_dir)], log, cwd=inst)
        if rc == 0 and venv_py.is_file():
            return str(venv_py)
        log("[警告] venv 创建失败，尝试部署独立便携 Python 运行时...")

    # 若本机没有安装 Python，尝试 winget（若可用），失败则自动下载官方 Windows 便携包
    if is_windows() and shutil.which("winget"):
        log("[Python] 本机未检测到可用 Python，尝试通过 winget 安装 Python 3.12 ...")
        rc = _stream_cmd(
            [
                "winget", "install", "-e", "--id", "Python.Python.3.12",
                "--silent", "--accept-package-agreements", "--accept-source-agreements",
            ],
            log,
        )
        if rc == 0:
            py_exe2, ver2, kind2 = find_best_python(inst)
            if kind2 == "system" and py_exe2:
                rc2 = _stream_cmd([py_exe2, "-m", "venv", str(venv_dir)], log, cwd=inst)
                if rc2 == 0 and venv_py.is_file():
                    return str(venv_py)

    # 免管理员便携方案：Python 3.12 embeddable + pip
    rt_dir = inst / "runtime"
    rt_py = rt_dir / "python.exe"
    if not rt_py.is_file():
        log("[Python] 正在下载免安装便携版 Python 3.12 运行时（无需管理员权限）...")
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "python-embed.zip"
            embed_urls = select_fastest_urls(
                [("华为云 Python 镜像", PYTHON_EMBED_URLS[0]), ("Python 官方", PYTHON_EMBED_URLS[1])],
                mode=mirror_mode,
                log=log,
            ) or list(PYTHON_EMBED_URLS)
            if not _download_file(embed_urls, zip_path, log):
                raise RuntimeError("未能获取 Python 运行时；请检查网络或手动安装 Python 3.12。")
            rt_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(rt_dir)

    # 启用 import site 让 pip 第三方包可导入
    for pth in rt_dir.glob("python*._pth"):
        txt = pth.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^\s*#\s*import\s+site", txt, flags=re.MULTILINE):
            txt = re.sub(r"^\s*#\s*(import\s+site)", r"\1", txt, flags=re.MULTILINE)
            if str(inst) not in txt:
                txt = f"{inst}\n{txt}"
            pth.write_text(txt, encoding="utf-8")

    # 安装 pip 到便携 Python（优先官方 get-pip，若海外受阻自动改从清华 PyPI 镜像抽取 pip wheel 自举）
    pip_check = subprocess.run(
        [str(rt_py), "-m", "pip", "--version"],
        capture_output=True,
        creationflags=_win_flags(),
    )
    if pip_check.returncode != 0:
        log("[Python] 正在为便携运行时初始化 pip ...")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            get_pip = tmp_dir / "get-pip.py"
            fast_pypi = (select_fastest_urls(PYPI_INDEXES, mode=mirror_mode, log=log) or [PYPI_MIRROR])[0]
            if _download_file(("https://bootstrap.pypa.io/get-pip.py",), get_pip, log):
                cmd = [str(rt_py), str(get_pip), "-i", fast_pypi]
                if _stream_cmd(cmd, log, cwd=rt_dir) == 0:
                    return str(rt_py)
            if not _bootstrap_pip_from_mirror(rt_py, tmp_dir, log, index_url=fast_pypi):
                raise RuntimeError("便携 Python pip 初始化失败，请检查网络连接。")
    return str(rt_py)


def _bootstrap_pip_from_mirror(rt_py: Path, tmp_dir: Path, log: LogFn, *, index_url: str = PYPI_MIRROR) -> bool:
    """当 bootstrap.pypa.io 不可达时，直接从 PyPI 镜像或官方索引解析并安装 pip wheel。"""
    import html as _html
    from urllib.parse import urljoin

    pip_index = f"{index_url.rstrip('/')}/pip/"
    log(f"[Python] 尝试从 PyPI 索引自举 pip：{pip_index}")
    try:
        req = urllib.request.Request(pip_index, headers={"User-Agent": f"RealtimeSubtitle-Installer/{__version__}"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        hrefs = re.findall(r'href=["\']([^"\']*pip-[^"\']+-py3-none-any\.whl[^"\']*)["\']', body)
        if not hrefs:
            return False
        whl_url = urljoin(pip_index, _html.unescape(hrefs[-1]).split("#", 1)[0])
        whl_path = tmp_dir / "pip-py3-none-any.whl"
        if not _download_file((whl_url,), whl_path, log):
            return False
        env = os.environ.copy()
        env["PYTHONPATH"] = str(whl_path)
        env["PYTHONIOENCODING"] = "utf-8"
        rc = _stream_cmd(
            [str(rt_py), "-m", "pip", "install", "--no-input", "pip", "setuptools", "wheel", "-i", index_url],
            log,
            env=env,
            cwd=tmp_dir,
        )
        return rc == 0
    except Exception as exc:
        log(f"[警告] 国内镜像自举 pip 失败：{exc}")
        return False


def vcredist_available() -> bool:
    """检查 Windows 系统是否已具备 VC++ 2015-2022 (x64) 核心运行库 DLL。"""
    if not is_windows():
        return True
    import ctypes

    sys32 = Path(os.environ.get("SystemRoot") or "C:/Windows") / "System32"
    if (sys32 / "vcruntime140_1.dll").is_file() and (sys32 / "msvcp140.dll").is_file():
        return True
    for dll in ("vcruntime140_1.dll", "msvcp140.dll"):
        try:
            ctypes.WinDLL(dll)
        except OSError:
            return False
    return True


def ensure_vcredist_installed(*, log: LogFn = lambda _m: None) -> bool:
    """针对全新 Windows PC 自动探测并补齐 Microsoft VC++ 2015-2022 (x64) 运行库。"""
    if vcredist_available():
        log("[系统运行库] Microsoft VC++ 运行库已就绪。")
        return True
    log("[系统运行库] 未检测到 VC++ 2015-2022 运行库（全新系统常见），正在尝试自动安装...")
    if shutil.which("winget"):
        _stream_cmd(
            [
                "winget", "install", "-e", "--id", "Microsoft.VCRedist.2015+.x64",
                "--silent", "--accept-package-agreements", "--accept-source-agreements",
            ],
            log,
        )
        if vcredist_available():
            log("[系统运行库] 已通过 winget 完成 VC++ 运行库安装。")
            return True
    with tempfile.TemporaryDirectory() as tmp:
        installer = Path(tmp) / "vc_redist.x64.exe"
        if _download_file((VCREDIST_URL,), installer, log):
            rc = _stream_cmd([str(installer), "/install", "/quiet", "/norestart"], log)
            if rc in (0, 3010) and vcredist_available():
                log("[系统运行库] 已完成 VC++ 运行库静默安装。")
                return True
    log("[警告] VC++ 运行库未自动完成安装；若后续启动报错缺少 vcruntime140_1.dll，请安装 VC_redist.x64.exe。")
    return vcredist_available()


def native_files(root: Path) -> dict[str, str]:
    """Validate the exact release bundle, including all four ABIs, before use."""
    manifest = root / "checksums.json"
    try:
        if xasr.digest(manifest) != NATIVE_MANIFEST_SHA256:
            raise ValueError("native-runtime 清单与发布版本不符")
        files = json.loads(manifest.read_text("utf8"))["files"]
        files["checksums.json"] = NATIVE_MANIFEST_SHA256
        for name, expected in files.items():
            path = root / name
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or xasr.digest(path) != expected:
                raise ValueError(f"native-runtime 校验失败 {name}")
    except OSError as exc:
        raise ValueError(f"无法读取 native-runtime 文件 {exc.filename}") from exc
    return files


def _bundled_sherpa(inst: Path, python_exe) -> bool:
    """The target interpreter must load the patched binding, not a user install."""
    native = inst / "native-runtime"
    code = (
        "import pathlib,sys; root=pathlib.Path(sys.argv[1]).resolve(); "
        "sys.path.insert(0,str(root)); "
        "from sherpa_onnx.lib import _sherpa_onnx as binding; "
        "p=pathlib.Path(binding.__file__).resolve(); "
        "abi=f'cp{sys.version_info.major}{sys.version_info.minor}'; "
        "expected=root/'sherpa_onnx'/'lib'/f'_sherpa_onnx.{abi}-win_amd64.pyd'; "
        "print(int(p==expected and binding.git_sha1==sys.argv[2]))"
    )
    try:
        native_files(native)
        return subprocess.check_output(
            [str(python_exe), "-B", "-c", code, str(native), SHERPA_REVISION],
            timeout=15, creationflags=_win_flags(), stderr=subprocess.PIPE,
        ).strip() == b"1"
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def install_python_dependencies(
    python_exe: str,
    install_dir: str | Path,
    *,
    mirror: bool = True,
    mirror_mode: str | None = None,
    hw: Hardware | None = None,
    log: LogFn = lambda _m: None,
) -> None:
    """Install CPU streaming dependencies only in the selected application environment."""
    inst = Path(install_dir).expanduser().resolve()
    pkgs = probe_python_packages(python_exe)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    eff_mode = normalize_download_source(mirror_mode if mirror_mode is not None else mirror)

    if eff_mode == "auto":
        pypi_order = select_fastest_urls(PYPI_INDEXES, mode="auto", log=log) or [PYPI_MIRROR, PYPI_OFFICIAL]
    elif eff_mode == "mirror":
        pypi_order = [PYPI_MIRROR, PYPI_OFFICIAL]
    else:
        pypi_order = [PYPI_OFFICIAL, PYPI_MIRROR]

    def _run_pip(batch: Sequence[str], label: str) -> None:
        missing = [pip_n for mod_n, pip_n in REQUIRED_MODULES if pip_n in batch and not pkgs.get(mod_n, False)]
        if not missing:
            log(f"{label} 已全部安装，跳过。")
            return
        if is_windows():
            missing = [f"onnxruntime=={ORT_VERSION}" if name == "onnxruntime" else name for name in missing]
        log(f"{label} 正在安装：{' '.join(missing)}")
        rc = 1
        for idx_i, idx_url in enumerate(pypi_order):
            cmd = [python_exe, "-m", "pip", "install", "--no-input", *missing, "-i", idx_url]
            rc = _stream_cmd(cmd, log, env=env, cwd=inst)
            if rc == 0:
                break
            if idx_i + 1 < len(pypi_order):
                log(f"[重试] 切换备用 PyPI 通道：{pypi_order[idx_i + 1]}")
        if rc != 0:
            raise RuntimeError(f"{label} 安装失败（退出码 {rc}），请查看上方日志。")

    _run_pip(LIGHT_PKGS, "[依赖 1/2] 轻量核心库")

    if is_windows():
        if not _bundled_sherpa(inst, python_exe):
            raise RuntimeError("请用完整的 3.0 发行包修复 native-runtime，并确认使用 64 位 Python 3.11–3.14。")
        _run_pip(("onnxruntime",), "[依赖 2/2] 声纹")
        if not pkgs.get("onnxruntime") and not probe_python_packages(python_exe).get("onnxruntime"):
            raise RuntimeError(f"无法加载 ONNX Runtime {ORT_VERSION}，请检查运行环境。")
    else:
        _run_pip(HEAVY_PKGS, "[依赖 2/2] 流式识别与声纹")


def _install_ffmpeg_from_pypi_wheel(
    python_exe: str | None,
    bin_dir: Path,
    *,
    mirror: bool = True,
    mirror_mode: str | None = None,
    log: LogFn = lambda _m: None,
) -> str | None:
    """从最快 PyPI 通道下载 imageio-ffmpeg 轮子并提取静态 ffmpeg.exe。"""
    if not python_exe or not Path(python_exe).is_file():
        return None
    local = bin_dir / ("ffmpeg.exe" if is_windows() else "ffmpeg")
    log("[FFmpeg] 尝试从 PyPI 通道提取静态 ffmpeg 运行文件...")
    env = os.environ.copy()
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    eff_mode = normalize_download_source(mirror_mode if mirror_mode is not None else mirror)
    pypi_order = (
        select_fastest_urls(PYPI_INDEXES, mode="auto", log=log)
        if eff_mode == "auto"
        else ([PYPI_MIRROR, PYPI_OFFICIAL] if eff_mode == "mirror" else [PYPI_OFFICIAL, PYPI_MIRROR])
    )
    with tempfile.TemporaryDirectory() as tmp:
        pkg_dir = Path(tmp) / "pkg"
        pkg_dir.mkdir(parents=True, exist_ok=True)
        for idx_url in pypi_order or [PYPI_MIRROR, PYPI_OFFICIAL]:
            cmd = [
                python_exe, "-m", "pip", "install", "--no-input", "--no-deps",
                "--target", str(pkg_dir), "imageio-ffmpeg", "-i", idx_url,
            ]
            if _stream_cmd(cmd, log, env=env) == 0:
                break
        pattern = "ffmpeg*.exe" if is_windows() else "ffmpeg*"
        candidates = [p for p in pkg_dir.rglob(pattern) if p.is_file() and p.stat().st_size > 1_000_000]
        if candidates:
            best = max(candidates, key=lambda p: p.stat().st_size)
            bin_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best, local)
            if not is_windows():
                os.chmod(local, 0o755)
            log(f"[FFmpeg] 镜像静默提取成功：{local}")
            return str(local)
    return None


def ensure_portable_ffmpeg(
    install_dir: str | Path,
    *,
    python_exe: str | None = None,
    mirror: bool = True,
    mirror_mode: str | None = None,
    log: LogFn = lambda _m: None,
) -> str | None:
    """确保安装目录 bin/ 或系统 PATH 中存在 ffmpeg。"""
    inst = Path(install_dir).expanduser().resolve()
    bin_dir = inst / "bin"
    local = bin_dir / ("ffmpeg.exe" if is_windows() else "ffmpeg")
    if local.is_file():
        log(f"[FFmpeg] 使用便携版：{local}")
        return str(local)
    seed_bin = _exe_seed_bin_dir()
    if seed_bin and seed_bin.resolve() != bin_dir.resolve():
        seed_ff = seed_bin / local.name
        if seed_ff.is_file():
            bin_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(seed_ff, local)
            log(f"[FFmpeg] 已从随包工具目录复制：{local}")
            return str(local)
    existing = _resolve_real_ffmpeg(shutil.which("ffmpeg"))
    if existing:
        log(f"[FFmpeg] 使用系统已安装：{existing}")
        return existing

    if not is_windows():
        return _install_ffmpeg_from_pypi_wheel(python_exe, bin_dir, mirror=mirror, mirror_mode=mirror_mode, log=log)

    log("[FFmpeg] 未检测到 ffmpeg，正在下载便携版至 bin/ 目录...")
    eff_mode = normalize_download_source(mirror_mode if mirror_mode is not None else mirror)
    ff_urls = select_fastest_urls(
        [("Gyan.dev", FFMPEG_WIN_URLS[0]), ("GitHub BtbN", FFMPEG_WIN_URLS[1])],
        mode=eff_mode,
        log=log,
    ) or list(FFMPEG_WIN_URLS)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "ffmpeg.zip"
        if _download_file(ff_urls, zip_path, log):
            try:
                bin_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for member in zf.namelist():
                        base = os.path.basename(member)
                        if base.lower() in ("ffmpeg.exe", "ffprobe.exe"):
                            with zf.open(member) as src, open(bin_dir / base, "wb") as dst:
                                shutil.copyfileobj(src, dst)
                if local.is_file():
                    log(f"[FFmpeg] 便携版已就绪：{local}")
                    return str(local)
            except Exception as exc:
                log(f"[警告] 解压 ffmpeg 失败：{exc}")

    if shutil.which("winget"):
        log("[FFmpeg] 尝试通过 winget 安装 Gyan.FFmpeg ...")
        _stream_cmd(
            ["winget", "install", "-e", "--id", "Gyan.FFmpeg", "--silent", "--accept-package-agreements", "--accept-source-agreements"],
            log,
        )
        found = shutil.which("ffmpeg")
        if found:
            return found

    return _install_ffmpeg_from_pypi_wheel(python_exe, bin_dir, mirror=mirror, mirror_mode=mirror_mode, log=log)


def _pick_llama_asset(
    assets: Sequence[dict[str, Any]],
    has_nvidia: bool,
    preferred_mode: str = "auto",
) -> dict[str, Any] | None:
    """按目标硬件或打包模式从 llama.cpp 发布资源中选择匹配的 Windows x64 压缩包。"""
    zips = [
        a for a in assets
        if str(a.get("name", "")).lower().endswith(".zip")
        and "win" in str(a.get("name", "")).lower()
        and "arm64" not in str(a.get("name", "")).lower()
        and not str(a.get("name", "")).lower().startswith("cudart-")
    ]
    if not zips:
        return None
    mode = (preferred_mode or "auto").strip().lower()
    if mode == "cuda" or (mode == "auto" and has_nvidia):
        for kw in ("bin-win-cuda-12", "cuda-12", "cuda"):
            for a in zips:
                if kw in a["name"].lower():
                    return a
    if mode == "cpu":
        order = ("bin-win-cpu-x64", "bin-win-avx2-x64", "cpu-x64", "avx2")
    else:
        order = ("bin-win-vulkan-x64", "bin-win-cpu-x64", "bin-win-avx2-x64", "vulkan", "cpu-x64", "avx2")
    for kw in order:
        for a in zips:
            if kw in a["name"].lower():
                return a
    return zips[0]


def _pick_llama_cudart_asset(assets: Sequence[dict[str, Any]], main_asset_name: str) -> dict[str, Any] | None:
    """为 CUDA 版 llama-server 匹配对应的 cudart/cublas 伴随运行库压缩包。"""
    low_main = main_asset_name.lower()
    if "cuda" not in low_main:
        return None
    cuda_ver = ""
    m = re.search(r"cuda-(\d+\.\d+)", low_main)
    if m:
        cuda_ver = m.group(1)
    cudarts = [
        a for a in assets
        if str(a.get("name", "")).lower().startswith("cudart-")
        and "win" in str(a.get("name", "")).lower()
        and "x64" in str(a.get("name", "")).lower()
        and str(a.get("name", "")).lower().endswith(".zip")
    ]
    if cuda_ver:
        for a in cudarts:
            if cuda_ver in a["name"].lower():
                return a
    return cudarts[0] if cudarts else None


def _extract_llama_zip(zip_path: Path, bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            base = os.path.basename(member)
            if not base:
                continue
            low = base.lower()
            if low in ("llama-server.exe", "llama-cli.exe", "com.docker.llama-server.exe") or low.endswith(".dll"):
                with zf.open(member) as src, open(bin_dir / base, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def ensure_portable_llama_server(
    install_dir: str | Path,
    hw: Hardware,
    *,
    preferred_mode: str = "auto",
    force_local: bool = False,
    log: LogFn = lambda _m: None,
) -> str | None:
    """确保安装目录 bin/ 或系统中存在 llama-server.exe。"""
    inst = Path(install_dir).expanduser().resolve()
    bin_dir = inst / "bin"
    local = bin_dir / ("llama-server.exe" if is_windows() else "llama-server")
    if local.is_file():
        log(f"[翻译引擎] 使用便携版：{local}")
        return str(local)

    seed_bin = _exe_seed_bin_dir()
    if seed_bin and seed_bin.resolve() != bin_dir.resolve() and (seed_bin / local.name).is_file():
        bin_dir.mkdir(parents=True, exist_ok=True)
        for item in seed_bin.iterdir():
            if item.is_file() and (item.suffix.lower() == ".dll" or item.name.lower() in ("llama-server.exe", "llama-cli.exe", "com.docker.llama-server.exe")):
                shutil.copy2(item, bin_dir / item.name)
        if local.is_file():
            log(f"[翻译引擎] 已从随包工具目录复制：{local}")
            return str(local)

    if not force_local and preferred_mode == "auto":
        old_home = os.environ.get("SHISHIZIMU_HOME")
        os.environ["SHISHIZIMU_HOME"] = str(inst)
        try:
            found = find_llama_server()
        finally:
            if old_home is None:
                os.environ.pop("SHISHIZIMU_HOME", None)
            else:
                os.environ["SHISHIZIMU_HOME"] = old_home
        if found:
            log(f"[翻译引擎] 已定位：{found}")
            return found

    if not is_windows():
        return None

    log("[翻译引擎] 未检测到 llama-server.exe，尝试获取最新版便携推理引擎...")
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5",
            headers={"User-Agent": f"RealtimeSubtitle-Installer/{__version__}", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            releases = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(releases, dict):
            releases = [releases]
        asset = None
        chosen_assets: Sequence[dict[str, Any]] = ()
        for rel in releases:
            cand_assets = rel.get("assets") or []
            cand = _pick_llama_asset(cand_assets, hw.has_nvidia, preferred_mode=preferred_mode)
            if cand and cand.get("browser_download_url"):
                asset = cand
                chosen_assets = cand_assets
                break
        if asset and asset.get("browser_download_url"):
            dl_url = str(asset["browser_download_url"])
            with tempfile.TemporaryDirectory() as tmp:
                zip_path = Path(tmp) / str(asset["name"])
                if _download_file((dl_url,), zip_path, log):
                    _extract_llama_zip(zip_path, bin_dir)
                    cudart_asset = _pick_llama_cudart_asset(chosen_assets, str(asset["name"]))
                    if cudart_asset and cudart_asset.get("browser_download_url"):
                        cudart_zip = Path(tmp) / str(cudart_asset["name"])
                        if _download_file((str(cudart_asset["browser_download_url"]),), cudart_zip, log):
                            _extract_llama_zip(cudart_zip, bin_dir)
                    if local.is_file():
                        log(f"[翻译引擎] 已部署至：{local}")
                        return str(local)
    except Exception as exc:
        log(f"[警告] 自动下载 llama-server 失败（{exc}）。")
        log("       若本机已安装 Docker Desktop 会自动使用，或可稍后手动解压到 bin/ 目录。")
    return None


def migrate_host_asr_cache(
    data_dir: str | Path,
    asr_model: str,
    *,
    log: LogFn = lambda _m: None,
) -> bool:
    """若目标数据目录缺少该 ASR 模型但本机默认 HF 缓存已有，立即本地迁移复用（免重下）。"""
    data = Path(data_dir).expanduser().resolve()
    if asr_model in xasr.MODELS:
        return xasr.ready(data / "models", asr_model)
    hub_dir = data / "models" / ".cache" / "huggingface" / "hub"
    if hf_model_cached(asr_model, cache_dir=hub_dir):
        return True

    with _PROBE_LOCK:
        old_home = os.environ.pop("HF_HOME", None)
        old_cache = os.environ.pop("HF_HUB_CACHE", None)
        try:
            host_hub = hf_hub_cache_dir()
        finally:
            if old_home is not None:
                os.environ["HF_HOME"] = old_home
            if old_cache is not None:
                os.environ["HF_HUB_CACHE"] = old_cache

    repo_dir = hf_repo_dir_name(asr_model)
    if host_hub != hub_dir and hf_model_cached(asr_model, cache_dir=host_hub):
        try:
            log(f"[语音模型] 检测到本机已有缓存，正在迁移到数据目录 ({asr_model})...")
            hub_dir.mkdir(parents=True, exist_ok=True)
            _copy_tree_merge(host_hub / repo_dir, hub_dir / repo_dir)
            if hf_model_cached(asr_model, cache_dir=hub_dir):
                return True
        except OSError as exc:
            log(f"[提示] 迁移已有缓存失败，尝试在线获取：{exc}")
    return False


def ensure_asr_model_cached(
    python_exe: str,
    install_dir: str | Path,
    data_dir: str | Path,
    asr_model: str,
    *,
    mirror: bool = True,
    mirror_mode: str | None = None,
    log: LogFn = lambda _m: None,
) -> bool:
    """确保语音识别模型已在本地缓存（优先复用本机已有缓存，否则按国内外最快源 6 线程并发下载）。"""
    inst = Path(install_dir).expanduser().resolve()
    data = Path(data_dir).expanduser().resolve()
    if asr_model in xasr.MODELS:
        xasr.ensure(data / "models", asr_model, log=log)
        return True
    hf_home = data / "models" / ".cache" / "huggingface"
    hub_dir = hf_home / "hub"
    if hf_model_cached(asr_model, cache_dir=hub_dir):
        log(f"[语音模型] 已就绪：{asr_model}")
        return True

    if migrate_host_asr_cache(data, asr_model, log=log):
        return True

    repo_id = hf_repo_id_for_asr(asr_model)
    log(f"[语音模型] 正在下载语音识别模型 ({asr_model} -> {repo_id})...")
    env = os.environ.copy()
    env["HF_HOME"] = str(hf_home)
    env["HF_HUB_CACHE"] = str(hub_dir)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(inst)
    env["SHISHIZIMU_HOME"] = str(inst)
    env["MODELS_DIR"] = str(data / "models")
    eff_mode = normalize_download_source(mirror_mode if mirror_mode is not None else mirror)
    env["DOWNLOAD_SOURCE"] = eff_mode
    if eff_mode == "auto":
        raced = race_endpoints(
            [
                ("HF-Mirror 国内镜像", f"{HF_MIRROR}/{repo_id}/resolve/main/model.bin"),
                ("HuggingFace 官方", f"{HF_OFFICIAL}/{repo_id}/resolve/main/model.bin"),
            ],
            mode="auto",
            probe_throughput=True,
            timeout=7.0,
            log=log,
        )
        winner_url = raced[0].url if raced and raced[0].ok else HF_MIRROR
        env["HF_ENDPOINT"] = HF_MIRROR if winner_url.startswith(HF_MIRROR) else HF_OFFICIAL
    elif eff_mode == "mirror":
        env["HF_ENDPOINT"] = HF_MIRROR
    else:
        env["HF_ENDPOINT"] = HF_OFFICIAL

    dl_script = inst / "download_model.py"
    if dl_script.is_file():
        cmd = [python_exe, "-u", str(dl_script), "--asr", asr_model, "--source", eff_mode]
    else:
        code = (
            "from huggingface_hub import snapshot_download\n"
            "try:\n"
            "    from download_model import make_progress_tqdm_class\n"
            f"    cls = make_progress_tqdm_class({asr_model!r})\n"
            "except Exception:\n"
            "    cls = None\n"
            "kw = {'tqdm_class': cls} if cls is not None else {}\n"
            "try:\n"
            f"    snapshot_download({repo_id!r}, **kw)\n"
            "except TypeError:\n"
            f"    snapshot_download({repo_id!r})\n"
        )
        cmd = [python_exe, "-u", "-c", code]
    rc = _stream_cmd(cmd, log, env=env, cwd=inst)
    return rc == 0 and hf_model_cached(asr_model, cache_dir=hub_dir)


def ensure_speaker_model_cached(
    python_exe: str,
    install_dir: str | Path,
    data_dir: str | Path,
    *,
    mirror_mode: str = "auto",
    log: LogFn = lambda _m: None,
) -> Path | None:
    """尽最大努力缓存轻量声纹 ONNX（约 27MB）；离线/失败时自动降级纯声学特征而不阻塞配置。"""
    from .speaker import SPEAKER_MODEL_FILENAME

    inst = Path(install_dir).expanduser().resolve()
    data = Path(data_dir).expanduser().resolve()
    target = data / "models" / SPEAKER_MODEL_FILENAME
    if target.is_file() and target.stat().st_size > 1024 * 1024:
        log(f"[声纹模型] 已就绪：{target.name}")
        return target

    eff_mode = normalize_download_source(mirror_mode)
    env = os.environ.copy()
    env["SHISHIZIMU_HOME"] = str(inst)
    env["MODELS_DIR"] = str(data / "models")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["DOWNLOAD_SOURCE"] = eff_mode
    rc = _stream_cmd([python_exe, "-u", str(inst / "download_model.py"), "--speaker", "--source", eff_mode], log, env=env, cwd=inst)
    if rc == 0 and target.is_file() and target.stat().st_size > 1024 * 1024:
        return target
    log("[提示] 轻量声纹 ONNX 模型暂未获取到，已自动降级为内置纯声学特征分辨发言人（不影响字幕与翻译）。")
    return None


def _make_download_log_forwarder(
    base_pct: float,
    span: float,
    prefix: str,
    progress: ProgressFn,
    log: LogFn,
) -> LogFn:
    """将子进程打印的 `[下载进度] ... (xx%) ...` 实时转发到安装向导进度条与文案。"""
    def _forward(msg: str) -> None:
        log(msg)
        if msg.startswith("[下载进度] "):
            detail = msg[len("[下载进度] "):].strip()
            m = re.search(r"\((\d+(?:\.\d+)?)%\)", detail)
            sub = (min(100.0, float(m.group(1))) / 100.0) if m else 0.0
            progress(min(0.99, base_pct + span * sub), f"{prefix}{detail}")
        elif msg.startswith("[测速] "):
            progress(base_pct, msg)
        elif msg.startswith("[*] 使用通道 ") or msg.startswith("[*] 尝试") or msg.startswith("[等待] "):
            clean_msg = msg[4:].strip() if msg.startswith("[*] ") else msg
            progress(base_pct, clean_msg)

    return _forward


def save_user_preferences(
    install_dir: str | Path,
    data_dir: str | Path,
    *,
    portable_mode: bool = True,
    quality_preset: str = "balanced",
    tier: str = "auto",
    asr_model: str = xasr.DEFAULT,
    asr_lang: str = "auto",
    target_lang: str = "简体中文",
    denoise: bool = True,
    audio_source: str = "agent_mix",
    channel_mode: str = "auto",
    refine_tier: str = "none",
    mirror: bool = True,
    download_source: str | None = None,
    auto_launch_subtitle: bool = True,
    custom_asr: str = "auto",
    custom_tier: str = "auto",
) -> dict[str, Any]:
    """仅保存用户的语音/翻译/收音与目录偏好（更新 .env 与 portable.json）。"""
    inst = Path(install_dir).expanduser().resolve()
    data = inst if portable_mode else Path(data_dir).expanduser().resolve()
    audio_source = normalize_audio_source(audio_source)
    eff_source = normalize_download_source(download_source if download_source is not None else mirror)
    env_file = inst / ".env"
    enabled_ref, norm_ref, ref_env = _refine_env_updates(refine_tier)
    _upsert_env_keys(
        env_file,
        {
            "MODELS_DIR": "" if portable_mode and data == inst else str(data / "models"),
            "EXPORT_DIR": "" if portable_mode and data == inst else str(data / "exports"),
            "HF_HOME": str(data / "models" / ".cache" / "huggingface"),
            "ASR_MODEL": asr_model,
            "ASR_LANG": asr_lang,
            "TARGET_LANG": target_lang,
            "SOURCE_LANG": target_lang,
            "AUDIO_DENOISE": "1" if denoise else "0",
            "AUDIO_AGC": "1" if denoise else "0",
            **ref_env,
        },
    )
    cfg = load_portable_config(inst) or {}
    cfg.update({
        "version": __version__,
        "install_dir": str(inst),
        "data_dir": str(data),
        "portable_mode": bool(portable_mode),
        "mirror": eff_source != "official",
        "download_source": eff_source,
        "quality_preset": quality_preset,
        "tier": tier,
        "asr_model": asr_model,
        "custom_asr": str(custom_asr or "auto"),
        "custom_tier": str(custom_tier or "auto"),
        "asr_lang": asr_lang,
        "target_lang": target_lang,
        "denoise": bool(denoise),
        "audio_source": audio_source,
        "channel_mode": channel_mode,
        "asr_refine": enabled_ref,
        "refine_tier": norm_ref,
        "refine_model": ref_env["REFINE_MODEL"],
        "auto_launch_subtitle": bool(auto_launch_subtitle),
    })
    save_portable_config(inst, cfg)
    migrate_host_asr_cache(data, asr_model)
    return cfg


def _precompile_startup(inst: Path, python_exe: str, log: LogFn) -> None:
    """Keep the cache local to the bundled interpreter. Other environments manage their own."""
    if Path(python_exe).parent != inst / "runtime" or not (inst / "core/precompile.py").is_file():
        return
    log("[Python] 正在预编译便携版启动依赖...")
    try:
        rc = _stream_cmd([python_exe, "-I", "-B", "-X", "utf8", "core/precompile.py"], log, cwd=inst)
    except OSError as exc:
        log(f"[警告] 未能运行启动预编译，保留源码加载方式（{type(exc).__name__}）")
        return
    if rc:
        log(f"[警告] 启动预编译未完成，缺少的缓存将从源码加载（退出码 {rc}）")


def run_auto_setup(
    *,
    install_dir: str | Path,
    data_dir: str | Path,
    portable_mode: bool = True,
    mirror: bool | None = None,
    download_source: str = "auto",
    tier: str = "auto",
    asr_model: str | None = None,
    quality_preset: str = "balanced",
    asr_lang: str = "auto",
    target_lang: str = "简体中文",
    denoise: bool = True,
    audio_source: str = "agent_mix",
    channel_mode: str = "auto",
    refine_tier: str = "none",
    auto_launch_subtitle: bool = True,
    create_desktop_shortcut: bool = False,
    log: LogFn = lambda _m: None,
    progress: ProgressFn = lambda _pct, _msg: None,
) -> dict[str, Any]:
    """执行端到端无人值守安装与环境/模型配置。"""
    from .shortcut import create_shortcut

    inst = Path(install_dir).expanduser().resolve()
    data = inst if portable_mode else Path(data_dir).expanduser().resolve()
    audio_source = normalize_audio_source(audio_source)
    eff_source = normalize_download_source(mirror if mirror is not None else download_source)

    progress(0.05, "1/5 正在适配本机配置...")
    hw = detect()
    resolved_asr, resolved_tier = resolve_quality_preset(
        quality_preset,
        hw,
        explicit_tier=(None if tier == "auto" else tier),
        explicit_asr=asr_model,
    )
    enabled_ref, norm_ref, ref_env = _refine_env_updates(refine_tier)
    log(
        f"[配置] 识别={asr_lang} | 翻译={target_lang} | 档位={quality_preset} ({resolved_asr}/{resolved_tier})"
        f" | 收音={audio_source} | 润色={'开(' + norm_ref + ')' if enabled_ref else '关'}"
    )

    progress(0.15, "1/5 正在部署程序与保存设置...")
    target_exe = deploy_app_files(
        inst, data,
        portable_mode=portable_mode,
        tier=resolved_tier,
        asr_model=resolved_asr,
        asr_lang=asr_lang,
        target_lang=target_lang,
        denoise=denoise,
        refine_tier=norm_ref,
        log=log,
    )

    progress(0.24, "2/5 正在检查系统运行库与 Python 环境...")
    if not ensure_vcredist_installed(log=log):
        log("[警告] 未能自动安装 Microsoft Visual C++ 运行库；若后续启动报错缺少 vcruntime140_1.dll，请安装最新 VC++ x64 运行库。")
    python_exe = ensure_python_runtime(inst, mirror_mode=eff_source, log=log)

    progress(0.42, "2/5 正在安装所需依赖组件（首次约需数分钟）...")
    install_python_dependencies(python_exe, inst, mirror=(eff_source != "official"), mirror_mode=eff_source, hw=hw, log=log)

    _precompile_startup(inst, python_exe, log)

    progress(0.62, "2/5 正在准备音频与翻译运行组件...")
    if not ensure_portable_ffmpeg(inst, python_exe=python_exe, mirror=(eff_source != "official"), mirror_mode=eff_source, log=log):
        log("[警告] ffmpeg 暂未就绪，稍后可检查网络重试补齐。")
    if not ensure_portable_llama_server(inst, hw, log=log):
        log("[警告] 离线翻译引擎 (llama-server) 暂未就绪，请检查网络或放入 bin/ 目录后重试。")

    _cleanup_orphan_download_procs(inst, data, log)

    progress(0.72, "3/5 正在准备离线翻译模型...")
    env = os.environ.copy()
    load_env(inst / ".env")
    env["SHISHIZIMU_HOME"] = str(inst)
    env["MODELS_DIR"] = str(data / "models")
    env["HF_HOME"] = str(data / "models" / ".cache" / "huggingface")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["DOWNLOAD_SOURCE"] = eff_source
    if eff_source == "mirror":
        env["HF_ENDPOINT"] = HF_MIRROR
    elif eff_source == "official":
        env["HF_ENDPOINT"] = HF_OFFICIAL
    mt_log = _make_download_log_forwarder(0.72, 0.07, "3/5 正在下载翻译模型：", progress, log)
    rc = _stream_cmd([python_exe, "-u", str(inst / "download_model.py"), "--model", resolved_tier, "--source", eff_source], mt_log, env=env, cwd=inst)
    if rc != 0:
        log("[警告] 翻译模型暂未完成下载，可稍后重新点击安装补全。")

    if enabled_ref:
        progress(0.79, f"3/5 正在准备内置润色模型 ({norm_ref})...")
        ref_log = _make_download_log_forwarder(0.79, 0.05, "3/5 正在下载润色模型：", progress, log)
        rc_ref = _stream_cmd(
            [python_exe, "-u", str(inst / "download_model.py"), "--refine", norm_ref, "--source", eff_source],
            ref_log, env=env, cwd=inst,
        )
        if rc_ref != 0:
            log(f"[警告] 内置润色模型 ({norm_ref}) 暂未完成下载，可稍后重新点击配置补全。")

    progress(0.84, "4/5 正在准备语音识别模型...")
    asr_log = _make_download_log_forwarder(0.84, 0.08, "4/5 正在下载语音模型：", progress, log)
    if not ensure_asr_model_cached(python_exe, inst, data, resolved_asr, mirror=(eff_source != "official"), mirror_mode=eff_source, log=asr_log):
        log("[警告] 语音模型暂未完成缓存，首次启动字幕时会自动重试获取。")

    progress(0.92, "4/5 正在准备轻量说话人声纹组件...")
    spk_log = _make_download_log_forwarder(0.92, 0.02, "4/5 正在下载声纹模型：", progress, log)
    ensure_speaker_model_cached(python_exe, inst, data, mirror_mode=eff_source, log=spk_log)

    shortcut_file = ""
    if create_desktop_shortcut and is_windows():
        progress(0.94, "5/5 正在创建桌面快捷方式...")
        icon_file = inst / "assets" / "app_icon.ico"
        try:
            lnk = create_shortcut(
                target_exe if target_exe.exists() else Path(sys.executable).resolve(),
                name=APP_DISPLAY_NAME,
                working_dir=inst,
                icon_path=icon_file if icon_file.is_file() else None,
            )
            shortcut_file = str(lnk)
            log(f"[快捷方式] 已创建桌面快捷方式：{lnk}")
        except OSError as exc:
            log(f"[警告] 创建桌面快捷方式失败：{exc}")

    cfg = {
        **(load_portable_config(inst) or {}),
        "version": __version__,
        "install_dir": str(inst),
        "data_dir": str(data),
        "portable_mode": bool(portable_mode),
        "python_exe": python_exe,
        "mirror": eff_source != "official",
        "download_source": eff_source,
        "quality_preset": quality_preset,
        "tier": resolved_tier,
        "asr_model": resolved_asr,
        "custom_asr": str(asr_model or "auto"),
        "custom_tier": str(tier or "auto"),
        "asr_lang": asr_lang,
        "target_lang": target_lang,
        "denoise": bool(denoise),
        "audio_source": audio_source,
        "channel_mode": channel_mode,
        "asr_refine": enabled_ref,
        "refine_tier": norm_ref,
        "refine_model": ref_env["REFINE_MODEL"],
        "auto_launch_subtitle": bool(auto_launch_subtitle),
        "shortcut": shortcut_file,
    }
    save_portable_config(inst, cfg)
    setup_ready, missing_items = quick_check_installation(
        inst, data, asr_model=resolved_asr, tier=resolved_tier, refine_tier=norm_ref
    )
    cfg["setup_ready"] = bool(setup_ready)
    cfg["missing_items"] = list(missing_items)
    save_portable_config(inst, cfg)
    if setup_ready:
        progress(1.0, "配置全部完成！")
    else:
        missing_txt = "、".join(missing_items)
        log(f"[校验] 安装尚未完整就绪，仍缺少：{missing_txt}")
        progress(1.0, f"部分组件待补全（缺少：{missing_txt}）")
    return cfg
