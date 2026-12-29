"""Build the Windows x64 offline edition without copying a user's Python profile."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from packaging.requirements import Requirement
from core import EXE_NAME, __version__, xasr, streamrevise
from core.portable import ORT_VERSION, RUNTIME_FILES, REQUIRED_MODULES, native_files

ROOT = Path(__file__).resolve().parent
EDITION = ROOT / "dist" / f"实时字幕{__version__}-离线版"
SPEAKER_SHA256 = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"
NATIVE_LICENSES = {
    "NOTICE.txt": "ba19cf4caecb83e2847fcf1d2cdb2be8e84bcc5c84493537f25e26c5a6126856",
    "ONNX-Runtime-LICENSE.txt": "c250d6278f0b47a6439fb7592b08b58a55eb9f535aa49a1db63211c3f982b674",
    "ONNX-Runtime-ThirdPartyNotices.txt": "bf8073fd6a112ac2a656bb60799652127e881689e51d37ad20df446cd5188b2d",
}


def release_native_files(native: Path):
    """Explicit list only. Never ship other binaries or cache files from a seed."""
    files = native_files(native)
    for name, expected in NATIVE_LICENSES.items():
        path = native / name
        if path.is_symlink() or not path.is_file() or xasr.digest(path) != expected:
            raise ValueError(f"native-runtime 许可文件不符 {name}")
    return files | NATIVE_LICENSES


def portable_config():
    return dict(version=__version__, install_dir=".", data_dir=".", portable_mode=True,
                quality_preset="fast", tier="1.8b", custom_tier="1.8b",
                asr_model=xasr.DEFAULT, custom_asr="auto", asr_lang="auto",
                target_lang="简体中文", denoise=True, audio_source="agent_mix",
                refine_tier="none", asr_refine=False, auto_launch_subtitle=True)


def runtime_paths():
    # Windows ._pth isolation disables the registry, user site and PYTHONPATH.
    return ["Lib", "DLLs", ".", "../native-runtime", "Lib/site-packages", ".."]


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
    if seen["onnxruntime"].version != ORT_VERSION:
        raise ValueError(f"声纹模型需要 onnxruntime=={ORT_VERSION}")
    return seen


def bundle_runtime(out):
    if sys.platform != "win32" or sys.maxsize < 2**32 or not (3, 11) <= sys.version_info[:2] <= (3, 14):
        raise RuntimeError("请用 Windows x64 Python 3.11–3.14 构建。")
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


def stage(root, seed, native=None):
    native = native or seed / "native-runtime"
    allowed = release_native_files(native)
    if not streamrevise.verify_model(seed / "models" / streamrevise.MODEL_FILE):
        raise ValueError(f"需要已校验的 {streamrevise.MODEL_FILE}")
    if xasr.digest(seed / "models/speaker-campplus.onnx") != SPEAKER_SHA256:
        raise ValueError("说话人模型校验失败")
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(seed / "bin", root / "bin", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in allowed:
        dest = root / "native-runtime" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(native / name, dest)
    for profile in xasr.MODELS:
        if not xasr.ready(seed / "models", profile, verify=True):
            raise ValueError(f"无效模型 {profile}")
        dst = root / "models" / profile
        dst.mkdir(parents=True)
        for name in (*xasr.FILES, "README.md"):
            src = seed / "models" / profile / name
            if src.is_file():
                shutil.copyfile(src, dst / name)
    for name in ("speaker-campplus.onnx", streamrevise.MODEL_FILE):
        shutil.copyfile(seed / "models" / name, root / "models" / name)
    (root / "模型来源.txt").write_text(
        f"实时字幕 {__version__} · Windows x64\n"
        f"{streamrevise.MODEL_FILE}\n{streamrevise.MODEL_URL}\nSHA-256 {streamrevise.MODEL_SHA256}\n"
        "X-ASR-zh-en 流式识别 160 / 480 ms INT8\n"
        "https://huggingface.co/GilgameshWind/X-ASR-zh-en\n"
        "https://k2-fsa.github.io/sherpa/onnx/x-asr/index.html\n"
        "各档位压缩包及 SHA-256 见 core/xasr.py。\n"
        f"声纹识别 CAMP++ SHA-256 {SPEAKER_SHA256}\n"
        "sherpa-onnx 及 ONNX Runtime 许可声明见 native-runtime/。\n"
        "包含 FFmpeg 和 llama-server，请遵循各组件的授权条件。\n", "utf8")
    bundle_runtime(root / "runtime")
    (root / "portable.json").write_text(json.dumps(portable_config(), ensure_ascii=False, indent=2), "utf8")


def runtime_source(name: str) -> Path:
    """Generated dependency notices belong in the build tree, not the source tree."""
    return (ROOT / "build" if name == "THIRD_PARTY_LICENSES.txt" else ROOT) / name


def verify_launcher(exe, native):
    """Check both the deployed files and the bytes inside the one-file archive."""
    from PyInstaller.archive.readers import CArchiveReader
    exe_archive = CArchiveReader(str(exe))
    expected = {f"native-runtime/{name}": digest for name, digest in release_native_files(native).items()}
    expected.update({name: xasr.digest(runtime_source(name)) for name in RUNTIME_FILES})
    for path in [ROOT / "assets/app_icon.ico", ROOT / "assets/app_icon.svg", *(ROOT / "core").glob("*.py")]:
        expected[path.relative_to(ROOT).as_posix()] = xasr.digest(path)
    for rel, digest in expected.items():
        name = str(Path(rel))
        if name not in exe_archive.toc or hashlib.sha256(exe_archive.extract(name)).hexdigest() != digest:
            raise ValueError(f"启动器内嵌文件与当前版本不一致 {rel}，请重新运行 build_exe.py。")


def complete(root, launcher=None):
    launcher = launcher or ROOT / "dist" / EXE_NAME
    verify_launcher(launcher, root / "native-runtime")
    if not (root / "runtime/packages.json").exists() or any((root / f).exists() for f in
            ("exports", ".env", ".running_pids.json")):
        raise ValueError("请使用独立的离线构建目录，不能写入使用中的安装。")
    for name in (*RUNTIME_FILES, "desktop_app.py"):
        if not name.startswith("."):
            shutil.copyfile(runtime_source(name), root / name)
    for folder in ("core", "glossaries", "assets"):
        shutil.copytree(ROOT / folder, root / folder, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copyfile(launcher, root / EXE_NAME)
    # Only bytecode generated by this exact, isolated target interpreter is shippable.
    result = subprocess.run([str(root / "runtime/python.exe"), "-B", "-X", "utf8",
                             "core/precompile.py", "--list"], cwd=root, stdout=subprocess.PIPE,
                            creationflags=subprocess.CREATE_NO_WINDOW, timeout=300, check=True)
    startup_cache = set(json.loads(result.stdout))
    subprocess.run([str(root / EXE_NAME), "--check", "--install-dir", str(root)], cwd=root,
                   creationflags=subprocess.CREATE_NO_WINDOW, timeout=60, check=True)
    subprocess.run([str(root / "runtime/python.exe"), "-B", "doctor.py", "--quiet"], cwd=root,
                   creationflags=subprocess.CREATE_NO_WINDOW, timeout=60, check=True)
    return startup_cache


def archive(root, startup_cache=()):
    if (root / "portable.json").read_text("utf8") != json.dumps(portable_config(), ensure_ascii=False, indent=2):
        raise ValueError("配置已修改，请在新目录重新构建。")
    zip_path = Path(str(root) + ".zip")
    with zipfile.ZipFile(zip_path, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as out:
        for f in sorted(root.rglob("*")):
            if not f.is_file():
                continue
            parts = f.relative_to(root).parts
            if f.suffix == ".whl":
                continue
            if "__pycache__" in parts or f.suffix == ".pyc":
                if f.relative_to(root).as_posix() not in startup_cache:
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
    parser.add_argument("--native-runtime", type=Path, help="覆盖 seed 下的 native-runtime")
    parser.add_argument("--output-dir", type=Path, default=EDITION, help="新建的离线包目录")
    parser.add_argument("--launcher", type=Path, help="配套的单文件启动器")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    stage(output, args.seed.resolve(), args.native_runtime)
    startup_cache = complete(output, args.launcher)
    archive(output, startup_cache)
