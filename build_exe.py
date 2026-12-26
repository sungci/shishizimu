"""将「实时字幕」打包为可移植 Windows 桌面端 exe（PyInstaller 单文件 + 便携目录）。

用法：
    python build_exe.py                         # 生成单文件 exe 与轻量便携目录
    python build_exe.py --include-bin           # 自动备齐 ffmpeg 与通用版 llama-server 并打包为独立 .zip
    python build_exe.py --include-bin --bin-mode cuda  # 附带 NVIDIA CUDA 加速版 llama-server
    python build_exe.py --include-models        # 同时携带本地 models/ 与 bin/，可完全离线开箱运行
    python build_exe.py --prepare-bin           # 仅预先在 build/portable_bin/ 备齐并校验二进制工具
    python build_exe.py --icon-only             # 仅重新生成应用图标
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from build_offline import portable_config, release_native_files, verify_launcher
from core import EXE_NAME, __version__, streamrevise

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
ICON_PATH = ASSETS_DIR / "app_icon.ico"
DIST_DIR = ROOT / "dist"
PORTABLE_DIR = DIST_DIR / f"实时字幕{__version__}-便携版"
BIN_CACHE_ROOT = ROOT / "build" / "portable_bin"
APP_EXE_NAME = EXE_NAME
PORTABLE_EXTRAS = ("使用说明.md", f"REVIEW_{__version__}.md", ".env.example")


def check_output_folder(folder: Path, marker: str) -> None:
    """A reused output folder must never contribute local data to a release."""
    if not folder.exists():
        return
    allowed = {APP_EXE_NAME, *PORTABLE_EXTRAS, "portable.json"}
    for p in folder.iterdir():
        if (p.name not in allowed or p.is_symlink() or not p.is_file()
                or (p.name == "portable.json" and p.read_text("utf8") != marker)):
            raise FileExistsError(f"输出目录含本地文件，请选择新的输出位置：{folder}")


def _verify_binary(exe: Path, flag: str) -> bool:
    if not exe.is_file():
        return False
    try:
        res = subprocess.run(
            [str(exe), flag],
            capture_output=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        return res.returncode == 0
    except Exception:
        return False


def _find_local_real_ffmpeg() -> Path | None:
    """查找本机可直接拷贝的真实静态 ffmpeg.exe（跳过 <1MB 的 Chocolatey shim）。"""
    from core.portable import _resolve_real_ffmpeg

    candidates: list[Path] = []
    local_root = ROOT / "bin" / "ffmpeg.exe"
    if local_root.is_file():
        candidates.append(local_root)
    choco_lib = Path("C:/ProgramData/chocolatey/lib")
    if choco_lib.is_dir():
        for cand in sorted(choco_lib.glob("ffmpeg*/tools/**/ffmpeg.exe")):
            candidates.append(cand)
    on_path = _resolve_real_ffmpeg(shutil.which("ffmpeg"))
    if on_path:
        candidates.append(Path(on_path))

    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 5_000_000 and _verify_binary(cand, "-version"):
            return cand
    return None


def _copy_docker_inference_subset(bin_dir: Path, *, include_cuda: bool) -> bool:
    """若 GitHub 下载受阻，回退使用本机 Docker Desktop 自带的独立 llama-server 二进制集。"""
    src_dir = Path.home() / ".docker" / "bin" / "inference"
    if not (src_dir / "llama-server.exe").is_file():
        return False
    bin_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if not item.is_file() or item.suffix.lower() not in (".exe", ".dll"):
            continue
        low = item.name.lower()
        if not include_cuda and ("cuda" in low or "cublas" in low):
            continue
        shutil.copy2(item, bin_dir / item.name)
    return _verify_binary(bin_dir / "llama-server.exe", "--version")


def _dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024 * 1024)


def prepare_portable_bin(
    *,
    bin_mode: str = "vulkan",
    refresh: bool = False,
    log=print,
) -> Path:
    """准备并通过冒烟校验用于随包分发的独立 bin/（真实 ffmpeg.exe + llama-server.exe）。"""
    from core.hardware import Hardware
    from core.portable import ensure_portable_ffmpeg, ensure_portable_llama_server

    manual_bin = ROOT / "bin"
    if (
        not refresh
        and (manual_bin / "ffmpeg.exe").is_file()
        and (manual_bin / "ffmpeg.exe").stat().st_size > 5_000_000
        and _verify_binary(manual_bin / "ffmpeg.exe", "-version")
        and _verify_binary(manual_bin / "llama-server.exe", "--version")
    ):
        log(f"[bin] 使用项目已有 bin/ ({_dir_size_mb(manual_bin):.1f} MB)")
        return manual_bin

    mode = (bin_mode or "vulkan").strip().lower()
    stage_root = BIN_CACHE_ROOT / mode
    bin_dir = stage_root / "bin"
    if refresh and stage_root.exists():
        shutil.rmtree(stage_root, ignore_errors=True)
    bin_dir.mkdir(parents=True, exist_ok=True)

    ff_dst = bin_dir / "ffmpeg.exe"
    if not (ff_dst.is_file() and ff_dst.stat().st_size > 5_000_000 and _verify_binary(ff_dst, "-version")):
        real_ff = _find_local_real_ffmpeg()
        if real_ff is not None:
            log(f"[bin] 复用本机静态 ffmpeg：{real_ff}")
            shutil.copy2(real_ff, ff_dst)
            for sibling in ("ffprobe.exe",):
                sib = real_ff.parent / sibling
                if sib.is_file() and sib.stat().st_size > 5_000_000:
                    shutil.copy2(sib, bin_dir / sibling)
        else:
            log("[bin] 本机未发现独立静态 ffmpeg，正在拉取便携版...")
            ensure_portable_ffmpeg(stage_root, python_exe=sys.executable, mirror=True, log=log)

    ll_dst = bin_dir / "llama-server.exe"
    if not _verify_binary(ll_dst, "--version"):
        hw_stub = Hardware(
            ram_gb=16.0,
            gpu_name="NVIDIA" if mode == "cuda" else "",
            vram_gb=8.0 if mode == "cuda" else 0.0,
            cpu_cores=8,
            platform=sys.platform,
        )
        log(f"[bin] 正在准备 {mode} 版独立 llama-server ...")
        got = ensure_portable_llama_server(
            stage_root, hw_stub, preferred_mode=mode, force_local=True, log=log
        )
        if not got or not _verify_binary(ll_dst, "--version"):
            log("[bin] GitHub 获取未成功，尝试从本机推理运行时提取对应架构组件...")
            if not _copy_docker_inference_subset(bin_dir, include_cuda=(mode == "cuda")):
                raise RuntimeError("未能准备可用 llama-server.exe，请手动将其放入 bin/ 后重试。")

    if not (_verify_binary(ff_dst, "-version") and ff_dst.stat().st_size > 5_000_000):
        raise RuntimeError(f"ffmpeg 校验失败或体积异常（疑似 shim）：{ff_dst}")
    if not _verify_binary(ll_dst, "--version"):
        raise RuntimeError(f"llama-server 校验失败：{ll_dst}")

    log(f"[bin] 便携引擎已校验就绪（模式={mode}，共 {_dir_size_mb(bin_dir):.1f} MB）：{bin_dir}")
    return bin_dir


def generate_icon(out_path: Path = ICON_PATH) -> Path:
    """用 Pillow 生成多尺寸高清 Windows .ico 图标（16~256px）。"""
    from PIL import Image, ImageDraw  # type: ignore[import-not-found]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 圆角深海蓝底板
    draw.rounded_rectangle((12, 12, 244, 244), radius=54, fill=(15, 23, 42, 255), outline=(59, 130, 246, 255), width=8)
    # 内部高光卡片
    draw.rounded_rectangle((28, 28, 228, 228), radius=42, fill=(23, 37, 84, 255))

    # 音频波形柱（对称节奏感）
    bars = [
        (56, 98, 72, 146, (56, 189, 248, 255)),
        (86, 68, 102, 146, (96, 165, 250, 255)),
        (116, 52, 134, 146, (52, 211, 153, 255)),
        (148, 76, 164, 146, (96, 165, 250, 255)),
        (178, 94, 194, 146, (56, 189, 248, 255)),
    ]
    for x0, y0, x1, y1, color in bars:
        draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill=color)

    # 双语字幕条（白+青双条代表「原文 + 译文」）
    draw.rounded_rectangle((52, 164, 204, 180), radius=8, fill=(241, 245, 249, 255))
    draw.rounded_rectangle((68, 192, 188, 206), radius=7, fill=(56, 189, 248, 255))

    sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
    img.save(out_path, format="ICO", sizes=sizes)
    return out_path


def build_exe(
    *,
    include_models: bool = False,
    include_bin: bool = False,
    bin_mode: str = "vulkan",
    create_zip: bool | None = None,
    refresh_bin: bool = False,
    native_runtime: Path | None = None,
) -> Path:
    native = (native_runtime or ROOT / "native-runtime").resolve()
    native_payload = release_native_files(native)
    if include_models and not streamrevise.verify_model(ROOT / "models" / streamrevise.MODEL_FILE):
        raise ValueError(f"需要已校验的 {streamrevise.MODEL_FILE}")
    icon = ICON_PATH if ICON_PATH.is_file() else generate_icon()
    marker = json.dumps(portable_config(), ensure_ascii=False, indent=2)
    check_output_folder(PORTABLE_DIR, marker)
    add_data_sep = ";" if os.name == "nt" else ":"

    data_items = [
        "03_server.py",
        "start.py",
        "bootstrap.py",
        "doctor.py",
        "download_model.py",
        "audio_agent.py",
        "menu.py",
        "subtitle.html",
        "glossaries",
        ".env.example",
        "使用说明.md",
    ]
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--onefile",
        "--noupx",
        "--windowed",
        "--name", Path(EXE_NAME).stem,
        "--icon", str(icon),
        "--distpath", str(DIST_DIR),
        "--workpath", str(ROOT / "build" / "pyinstaller"),
        "--specpath", str(ROOT / "build"),
    ]
    for f in data_items:
        src = ROOT / f
        if src.is_file():
            cmd.extend(["--add-data", f"{src}{add_data_sep}."])
    # Keep every ABI in its package directory rather than importing the builder's installed wheel.
    for name in native_payload:
        target = Path("native-runtime") / Path(name).parent
        cmd.extend(["--add-data", f"{native / name}{add_data_sep}{target}"])
    # Only ship the runtime source. Local bytecode caches may contain stale modules.
    for module in sorted((ROOT / "core").glob("*.py")):
        cmd.extend(["--add-data", f"{module}{add_data_sep}core"])
    for d in ("assets", "glossaries"):
        src_d = ROOT / d
        if src_d.is_dir():
            cmd.extend(["--add-data", f"{src_d}{add_data_sep}{d}"])

    # 排除重型 ML/Web 运行库，保持启动器 exe 轻量并由安装向导在目标 PC .venv 安装匹配版本
    for mod in (
        "torch", "torchaudio", "torchvision", "faster_whisper", "whisperlivekit",
        "ctranslate2", "numpy", "scipy", "fastapi", "uvicorn", "starlette",
        "httpx", "soundcard", "PIL", "cv2", "matplotlib", "pytest", "sherpa_onnx", "onnxruntime",
    ):
        cmd.extend(["--exclude-module", mod])

    cmd.append(str(ROOT / "desktop_app.py"))

    prepared_bin: Path | None = None
    if include_models or include_bin:
        prepared_bin = prepare_portable_bin(bin_mode=bin_mode, refresh=refresh_bin)

    print("[build] 运行 PyInstaller 打包桌面端 exe ...")
    subprocess.check_call(cmd, cwd=str(ROOT))

    built_exe = DIST_DIR / APP_EXE_NAME
    if not built_exe.is_file():
        raise FileNotFoundError(f"打包未生成目标 exe：{built_exe}")

    verify_launcher(built_exe, native)
    # 组装开箱即用的便携发布文件夹
    PORTABLE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_exe, PORTABLE_DIR / APP_EXE_NAME)
    (PORTABLE_DIR / "portable.json").write_text(marker, encoding="utf8")
    for extra in PORTABLE_EXTRAS:
        p = ROOT / extra
        if p.is_file():
            shutil.copy2(p, PORTABLE_DIR / extra)

    if include_models and (ROOT / "models").is_dir():
        print("[build] 正在拷贝预置 models/ 到便携发布目录（离线包）...")
        shutil.copytree(ROOT / "models", PORTABLE_DIR / "models", dirs_exist_ok=True)
    if prepared_bin is not None:
        print(f"[build] 正在拷贝已校验 bin/ 到便携发布目录 ({_dir_size_mb(prepared_bin):.1f} MB)...")
        shutil.copytree(prepared_bin, PORTABLE_DIR / "bin", dirs_exist_ok=True)

    should_zip = bool(include_models or include_bin) if create_zip is None else bool(create_zip)
    if should_zip:
        zip_base = DIST_DIR / PORTABLE_DIR.name
        print("[build] 正在生成便携发布压缩包 (.zip) ...")
        out_zip = Path(shutil.make_archive(str(zip_base), "zip", root_dir=DIST_DIR, base_dir=PORTABLE_DIR.name))
        print(f"[done] 便携压缩包：{out_zip} ({out_zip.stat().st_size / (1024 * 1024):.1f} MB)")

    print(f"[done] 单文件 exe：{built_exe} ({built_exe.stat().st_size // (1024 * 1024)} MB)")
    print(f"[done] 便携发布目录：{PORTABLE_DIR} ({_dir_size_mb(PORTABLE_DIR):.1f} MB)")
    return built_exe


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Build portable desktop exe for 实时字幕 {__version__}")
    ap.add_argument("--native-runtime", type=Path, help="verified native-runtime directory for CPython 3.11–3.14")
    ap.add_argument("--icon-only", action="store_true", help="only regenerate app_icon.ico")
    ap.add_argument("--prepare-bin", action="store_true", help="prepare and verify portable bin/ (ffmpeg + llama-server) without building exe")
    ap.add_argument("--include-models", action="store_true", help="bundle local models/ & verified bin/ into portable folder")
    ap.add_argument("--include-bin", action="store_true", help="auto-prepare verified bin/ (ffmpeg + llama-server) into portable folder")
    ap.add_argument("--bin-mode", choices=("vulkan", "cpu", "cuda"), default="vulkan", help="llama-server flavor for --include-bin/--prepare-bin (default: vulkan)")
    ap.add_argument("--refresh-bin", action="store_true", help="re-download/rebuild portable bin/ cache instead of reusing")
    ap.add_argument("--zip", dest="zip_flag", action="store_true", default=None, help=f"also pack dist/实时字幕{__version__}-便携版.zip")
    ap.add_argument("--no-zip", dest="zip_flag", action="store_false", help="skip generating .zip archive")
    args = ap.parse_args()

    if args.icon_only:
        icon = generate_icon()
        print(f"[done] icon generated: {icon}")
        return
    if args.prepare_bin:
        prepare_portable_bin(bin_mode=args.bin_mode, refresh=args.refresh_bin)
        return
    build_exe(
        include_models=args.include_models,
        include_bin=args.include_bin,
        bin_mode=args.bin_mode,
        create_zip=args.zip_flag,
        refresh_bin=args.refresh_bin,
        native_runtime=args.native_runtime,
    )


if __name__ == "__main__":
    main()
