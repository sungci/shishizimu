"""Portable path resolution: everything is relative to the app directory."""
import ctypes
import os
import shutil
import sys
from pathlib import Path

from .streamrevise import MODEL_FILE

def _resolve_bundle_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def _resolve_app_dir() -> Path:
    override = (os.environ.get("SHISHIZIMU_HOME") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


BUNDLE_DIR = _resolve_bundle_dir()
APP_DIR = _resolve_app_dir()
MODELS_DIR = APP_DIR / "models"
BIN_DIR = APP_DIR / "bin"


def is_windows() -> bool:
    return sys.platform.startswith("win")


def is_macos() -> bool:
    return sys.platform == "darwin"


def default_glossaries_dir() -> str:
    """Return path to the embedded glossaries folder."""
    return str(APP_DIR / "glossaries")


def default_terms_path() -> str:
    """Return path to the default embedded glossary file."""
    return str(APP_DIR / "glossaries" / "交通工程.txt")


def model_dir() -> Path:
    """Honour MODELS_DIR env var for external model storage (e.g. large disk)."""
    override = os.environ.get("MODELS_DIR")
    return Path(override).expanduser().resolve() if override else MODELS_DIR


def _is_refine_gguf_name(name: str) -> bool:
    low = name.lower()
    return ("qwen" in low or "refine" in low) and "hy-mt" not in low


def find_gguf(model_name: str | None = None) -> Path | None:
    """Resolve a requested tier or explicit filename without changing model family."""
    d = model_dir()
    key = (model_name or "").strip().casefold()
    if key in ("", "auto", "1.8b"):
        key = MODEL_FILE.casefold()
    for f in sorted(d.glob("*.gguf")):
        if not f.is_file() or _is_refine_gguf_name(f.name):
            continue
        name = f.name.casefold()
        if name == key or (key == "7b" and "7b" in name and "1.8b" not in name):
            return f
    return None


def find_refine_gguf(refine_tier: str | None = None) -> Path | None:
    """Locate a built-in refine LLM GGUF file (REFINE_GGUF env or Qwen2.5 in models/)."""
    norm = (refine_tier or "").strip().lower()
    if norm == "none":
        return None
    env = (os.environ.get("REFINE_GGUF") or "").strip()
    if env and Path(env).is_file():
        return Path(env)
    d = model_dir()
    if not d.exists():
        return None
    files = sorted(f for f in d.glob("*.gguf") if _is_refine_gguf_name(f.name))
    if not files:
        return None
    if norm:
        for f in files:
            if norm in f.name.lower():
                return f
        return None
    for f in files:
        if "1.5b" in f.name.lower():
            return f
    return files[0]


def find_llama_server() -> str | None:
    """Locate llama-server binary across platforms without hardcoded paths.

    Search order: LLAMA_SERVER env var -> PATH -> ./bin -> common install dirs
    (Windows 额外探测 Docker Desktop 的 ~/.docker/bin/inference/)。
    """
    env = os.environ.get("LLAMA_SERVER")
    if env and Path(env).exists():
        return env

    name = "llama-server.exe" if is_windows() else "llama-server"
    on_path = shutil.which("llama-server") or shutil.which(name)
    if on_path:
        return on_path

    local = BIN_DIR / name
    if local.exists():
        return str(local)

    candidates = []
    if is_windows():
        # Docker Desktop 自带的推理引擎已包含 CUDA 运行库，开箱可用；
        # 优先级排在 PATH 与 ./bin 之后、其余常见安装目录之前。
        candidates.append(Path.home() / ".docker" / "bin" / "inference" / name)
        for base in (Path.home() / "llama-cpp", Path("C:/llama-cpp"), APP_DIR / "llama.cpp"):
            candidates.append(base / name)
    elif is_macos():
        candidates += [Path("/opt/homebrew/bin/llama-server"), Path("/usr/local/bin/llama-server")]
    else:
        candidates += [Path("/usr/local/bin/llama-server"), Path("/usr/bin/llama-server")]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def install_hint() -> str:
    """Platform-specific llama.cpp install guidance."""
    if is_windows():
        return ("Windows: download the CUDA/win zip from "
                "https://github.com/ggml-org/llama.cpp/releases, unzip into ./bin/, "
                "or set LLAMA_SERVER=<path to llama-server.exe>；"
                "若已安装 Docker Desktop，可直接设置 "
                "LLAMA_SERVER=%USERPROFILE%\\.docker\\bin\\inference\\llama-server.exe"
                "（程序也会自动探测该路径）")
    if is_macos():
        return "macOS: brew install llama.cpp  (adds llama-server to PATH)"
    return "Linux: build llama.cpp from source or install a package that provides llama-server"


def find_ffmpeg() -> str | None:
    """Locate ffmpeg binary across FFMPEG_PATH env, ./bin, and PATH."""
    env = (os.environ.get("FFMPEG_PATH") or "").strip()
    if env and Path(env).exists():
        return env
    name = "ffmpeg.exe" if is_windows() else "ffmpeg"
    local = BIN_DIR / name
    if local.exists():
        return str(local)
    return shutil.which("ffmpeg") or shutil.which(name)


def prepend_bin_to_path(bin_dir: Path | None = None) -> bool:
    """Prepend ./bin (if present) onto PATH so portable ffmpeg/llama-server work directly."""
    target = bin_dir if bin_dir is not None else BIN_DIR
    if not target.is_dir():
        return False
    target_str = str(target)
    cur = os.environ.get("PATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    if target_str not in parts:
        os.environ["PATH"] = os.pathsep.join([target_str, *parts])
    return True


def _can_load_dll(dll_name: str) -> bool:
    if not is_windows():
        return True
    try:
        ctypes.WinDLL(dll_name)
        return True
    except OSError:
        return False


_dll_handles: dict[str, object] = {}


def ensure_cuda_dll_dirs() -> list[str]:
    """On Windows, expose CUDA 12 runtime DLL dirs (e.g. from llama-server) to ctranslate2."""
    if not is_windows() or _can_load_dll("cublas64_12.dll"):
        return []
    candidates: list[Path] = []
    server = find_llama_server()
    if server:
        candidates.append(Path(server).resolve().parent)
    candidates.append(BIN_DIR)
    candidates.append(Path.home() / ".docker" / "bin" / "inference")
    for base in (Path(sys.prefix), *map(Path, sys.path)):
        for sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin"):
            candidates.append(base / sub)

    added: list[str] = []
    seen: set[str] = set()
    cur_path = os.environ.get("PATH", "")
    path_parts = [p for p in cur_path.split(os.pathsep) if p]
    for cand in candidates:
        key = str(cand)
        if key in seen or not cand.is_dir():
            continue
        seen.add(key)
        if not ((cand / "cublas64_12.dll").is_file() or (cand / "cudnn64_9.dll").is_file()):
            continue
        if hasattr(os, "add_dll_directory") and key not in _dll_handles:
            try:
                _dll_handles[key] = os.add_dll_directory(key)
            except OSError:
                pass
        if key not in path_parts:
            path_parts.insert(0, key)
        added.append(key)
    if added:
        os.environ["PATH"] = os.pathsep.join(path_parts)
    return added


def cublas12_available() -> bool:
    """Return True if CUDA 12 cuBLAS is loadable (always True on non-Windows)."""
    ensure_cuda_dll_dirs()
    return _can_load_dll("cublas64_12.dll")


def hf_hub_cache_dir() -> Path:
    """Return HuggingFace Hub cache dir respecting HF_HUB_CACHE/HF_HOME/XDG_CACHE_HOME."""
    cache = os.environ.get("HF_HUB_CACHE")
    if cache:
        return Path(cache).expanduser()
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home).expanduser() / "hub"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "huggingface" / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def hf_repo_dir_name(model_size: str) -> str:
    """Return HuggingFace cache directory name matching faster_whisper.utils._MODELS."""
    special = {
        "large-v3-turbo": "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo",
        "turbo": "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo",
        "distil-large-v3.5": "models--distil-whisper--distil-large-v3.5-ct2",
    }
    if model_size in special:
        return special[model_size]
    if model_size == "large":
        return "models--Systran--faster-whisper-large-v3"
    return f"models--Systran--faster-whisper-{model_size}"


def hf_model_cached(model_size: str, cache_dir: Path | None = None) -> bool:
    """Require a usable offline snapshot, including its tokenizer and revision."""
    hub = cache_dir if cache_dir is not None else hf_hub_cache_dir()
    repo = hub / hf_repo_dir_name(model_size)
    try:
        # Hub looks up refs/main before resolving cached files offline. An
        # unrelated older snapshot cannot repair a broken current revision.
        rev = (repo / "refs" / "main").read_text(encoding="utf-8").strip()
        if not rev or rev in (".", "..") or Path(rev).name != rev:
            return False
        snap = repo / "snapshots" / rev
        return all(p.is_file() and p.stat().st_size > 0
                   for p in (snap / "model.bin", snap / "config.json", snap / "tokenizer.json"))
    except (OSError, ValueError):
        return False
