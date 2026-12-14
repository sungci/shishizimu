"""Build the Windows x64 offline edition without copying a user's Python profile."""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from packaging.requirements import Requirement
from core import EXE_NAME, __version__, xasr
from core.portable import RUNTIME_FILES, REQUIRED_MODULES

ROOT = Path(__file__).resolve().parent
EDITION = ROOT / "dist" / f"实时字幕{__version__}-离线版"


def portable_config():
    return dict(version=__version__, install_dir=".", data_dir=".", portable_mode=True,
                quality_preset="fast", tier="1.8b", custom_tier="1.8b",
                asr_model=xasr.DEFAULT, custom_asr="auto", asr_lang="auto",
                target_lang="简体中文", denoise=True, audio_source="agent_mix",
                refine_tier="none", asr_refine=False, auto_launch_subtitle=True)


def runtime_paths():
    # Windows ._pth isolation disables the registry, user site and PYTHONPATH.
    return ["Lib", "DLLs", ".", "Lib/site-packages", "../native-runtime", ".."]


def dependencies():
    pending = [pkg for mod, pkg in REQUIRED_MODULES if mod != "sherpa_onnx"]
    seen = {}
    while pending:
        req = Requirement(pending.pop())
        if req.marker and not req.marker.evaluate():
            continue
        dist = metadata.distribution(req.name)
        if dist.name in seen:
            continue
        seen[dist.name] = dist
        pending.extend(dist.requires or ())
    return seen


def bundle_runtime(out):
    if sys.platform != "win32" or sys.maxsize < 2**32:
        raise RuntimeError("请用 Windows x64 Python 构建。")
    base = Path(sys.base_prefix)
    abi = f"python{sys.version_info.major}{sys.version_info.minor}"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("python.exe", "python3.dll", abi + ".dll", "LICENSE.txt",
                 "vcruntime140.dll", "vcruntime140_1.dll"):
        shutil.copyfile(base / name, out / name)
    for folder in ("DLLs", "Lib", "tcl"):
        shutil.copytree(base / folder, out / folder, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc",
                                                      "test", "tests", "idlelib", "ensurepip"))
    packages = dependencies()
    site = out / "Lib/site-packages"
    for dist in packages.values():
        if not dist.files:
            raise ValueError(f"{dist.name} 缺少安装清单")
        for item in dist.files:
            if (item.is_absolute() or ".." in item.parts or "__pycache__" in item.parts
                    or item.suffix in (".pyc", ".pth", ".whl") or item.name == "direct_url.json"):
                continue
            path = site / item
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dist.locate_file(item), path)
    (out / (abi + "._pth")).write_text("\n".join(runtime_paths()) + "\n", "ascii")
    (out / "packages.json").write_text(json.dumps({k:v.version for k,v in packages.items()},
                                                  indent=2, sort_keys=True), "utf8")


def stage(root, seed):
    root.mkdir(parents=True, exist_ok=False)
    for folder in ("bin", "native-runtime"):
        shutil.copytree(seed / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for profile in xasr.MODELS:
        if not xasr.ready(seed / "models", profile, verify=True):
            raise ValueError(f"无效模型 {profile}")
        dst = root / "models" / profile
        dst.mkdir(parents=True)
        for name in (*xasr.FILES, "README.md"):
            src = seed / "models" / profile / name
            if src.is_file():
                shutil.copyfile(src, dst / name)
    for name in ("speaker-campplus.onnx", "Hy-MT3-1.8B-Q4_K_M.gguf"):
        shutil.copyfile(seed / "models" / name, root / "models" / name)
    if (seed / "模型来源.txt").is_file():
        shutil.copyfile(seed / "模型来源.txt", root / "模型来源.txt")
    bundle_runtime(root / "runtime")
    (root / "portable.json").write_text(json.dumps(portable_config(), ensure_ascii=False, indent=2), "utf8")


def verify_launcher(exe):
    # The controller serves the page from its PyInstaller archive.
    from PyInstaller.archive.readers import CArchiveReader
    if CArchiveReader(str(exe)).extract("subtitle.html") != (ROOT / "subtitle.html").read_bytes():
        raise ValueError("启动器内嵌页面与当前源码不一致，请先重新运行 build_exe.py。")


def complete(root, launcher=None):
    launcher = launcher or ROOT / "dist" / EXE_NAME
    verify_launcher(launcher)
    if not (root / "runtime/packages.json").exists() or any((root / f).exists() for f in
            ("exports", ".env", ".running_pids.json")):
        raise ValueError("请使用独立的离线构建目录，不能写入使用中的安装。")
    for name in (*RUNTIME_FILES, "desktop_app.py"):
        if not name.startswith("."):
            shutil.copyfile(ROOT / name, root / name)
    for folder in ("core", "glossaries", "assets"):
        shutil.copytree(ROOT / folder, root / folder, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    report = ROOT / f"REVIEW_{__version__}.md"
    if report.is_file():
        shutil.copyfile(report, root / report.name)
    shutil.copyfile(launcher, root / EXE_NAME)
    subprocess.run([str(root / EXE_NAME), "--check", "--install-dir", str(root)], cwd=root,
                   creationflags=subprocess.CREATE_NO_WINDOW, timeout=60, check=True)
    subprocess.run([str(root / "runtime/python.exe"), "-B", "doctor.py", "--quiet"], cwd=root,
                   creationflags=subprocess.CREATE_NO_WINDOW, timeout=60, check=True)


def archive(root):
    if (root / "portable.json").read_text("utf8") != json.dumps(portable_config(), ensure_ascii=False, indent=2):
        raise ValueError("配置已修改，请在新目录重新构建。")
    zip_path = Path(str(root) + ".zip")
    with zipfile.ZipFile(zip_path, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as out:
        for f in sorted(root.rglob("*")):
            if not f.is_file():
                continue
            parts = f.relative_to(root).parts
            if "__pycache__" in parts or f.suffix in (".whl", ".pyc"):
                continue
            if ("exports" in parts or f.name in (".env", ".running_pids.json", "direct_url.json")
                    or f.suffix in (".log", ".jsonl", ".pcm")):
                raise ValueError(f"非分发文件 {f.name}")
            compression = zipfile.ZIP_STORED if parts[0] == "models" else zipfile.ZIP_DEFLATED
            out.write(f, f.relative_to(root.parent), compress_type=compression)
    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() is not None:
            raise ValueError("压缩文件 CRC 错误")
    Path(str(zip_path) + ".sha256").write_text(xasr.digest(zip_path) + "  " + zip_path.name + "\n", "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path, help="已校验 bin、模型和 native-runtime 的目录")
    args = parser.parse_args()
    stage(EDITION, args.seed)
    complete(EDITION)
    archive(EDITION)
