"""Cross-platform environment bootstrap (replaces 01_setup.bat).

Does four things:
  1. detect hardware and recommend a model tier
  2. install Python dependencies in two batches (light first, heavy last)
  3. download the GGUF model
  4. check ffmpeg + locate llama-server

Never installs system packages automatically -- prints platform-specific hints.

安装分两批：先装轻量核心包（秒级完成，给用户即时正反馈），
再装会触发 PyTorch 等大体积依赖的重型语音包，并在重型批次前给出中文预期提示，
避免用户把「大包解压导致进度条长时间不动」误判为卡死而按 Ctrl+C。
失败时用镜像重试一次；Ctrl+C 给出中文提示而非裸 traceback。

Usage:
    python bootstrap.py
    python bootstrap.py --skip-model
    python bootstrap.py --mirror            # use hf-mirror.com + pip mirror
"""
import argparse
import importlib.metadata
import os
import shutil
import subprocess
import sys
from typing import Sequence

from core.env import load_env
from core.hardware import detect, describe
from core.paths import find_ffmpeg, find_llama_server, install_hint

# 轻量核心包：wheel 很小，数秒内完成。
LIGHT_PKGS = [
    # fastapi 由 03_server.py 直接 import，显式安装而不依赖传递依赖。
    "fastapi", "httpx", "uvicorn", "huggingface_hub",
    "soundcard", "numpy", "scipy", "websockets",
]

HEAVY_PKGS = ["sherpa-onnx", "onnxruntime"]

# 保留 PKGS 全量清单：既是历史调用入口，也便于测试统一校验依赖完整性。
PKGS = LIGHT_PKGS + HEAVY_PKGS

PIP_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"

# pip 通用参数：禁止任何交互提示、保持进度条可见（不缓冲输出）。
PIP_COMMON_FLAGS = ["--no-input", "--progress-bar", "on"]

# 重型批次前的醒目前置提示：说明耗时、解释进度条假死、告知可续装。
HEAVY_INSTALL_HINT = (
    "[提示] 接下来安装中英流式识别依赖 sherpa-onnx 和 onnxruntime，"
    "可能需要 3-10 分钟。进度条长时间不动属正常现象，"
    "请勿关闭窗口或按 Ctrl+C。已下载的包会保留在 pip 缓存中，"
    "中断后重跑菜单 [1] 即可从缓存续装。"
)

INTERRUPT_HINT = (
    "[中断] 安装已中止。已下载的包会保留在 pip 缓存中，"
    "直接重跑菜单 [1] 即可从缓存继续，不会重新下载全部依赖。"
)


def pip_command(packages: Sequence[str], mirror: bool = False) -> list[str]:
    """生成基础 pip 安装命令（纯函数，保持既有测试契约不变）。"""
    cmd = [sys.executable, "-m", "pip", "install", *packages]
    if mirror:
        cmd.extend(["-i", PIP_MIRROR])
    return cmd


def install_command(packages: Sequence[str], mirror: bool = False) -> list[str]:
    """生成实际安装命令：通用参数放在 install 之后、包列表之前。"""
    cmd = pip_command(packages, mirror)
    cmd[4:4] = PIP_COMMON_FLAGS   # index 4 = 'install' 之后
    return cmd


def pip_upgrade_command(mirror: bool = False) -> list[str]:
    """生成升级 pip 命令，仅在失败重试时调用，避免每次安装都耗时升级。"""
    return pip_command(["--upgrade", "pip"], mirror)


def is_installed(package: str) -> bool:
    """按 pip 分发名检测包是否已安装（兼容 '-' 与 '_' 名称归一化）。"""
    try:
        importlib.metadata.distribution(package)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def split_installed(packages: Sequence[str]) -> tuple[list[str], list[str]]:
    """把包列表拆成 (待安装, 已跳过)，用于给出 [跳过] 反馈。"""
    pending: list[str] = []
    skipped: list[str] = []
    for package in packages:
        if is_installed(package):
            skipped.append(package)
        else:
            pending.append(package)
    return pending, skipped


def pip_install(
    packages: Sequence[str] | None = None,
    mirror: bool = False,
    retry: bool = False,
    label: str = "",
) -> bool:
    """安装指定的一批依赖；失败时用镜像重试一次。

    Args:
        packages: 本批待安装的包；None 表示全量 PKGS（兼容旧调用）。
        mirror: 是否使用国内镜像源。
        retry: 是否处于失败重试分支（仅此时升级 pip）。
        label: 批次进度标签，例如 "[1/2] 轻量核心包"。

    pip install 本身幂等：已安装的包给出 [跳过] 反馈，
    中断后重跑会从 pip 缓存继续，不重复下载。
    """
    target = list(PKGS) if packages is None else list(packages)
    pending, skipped = split_installed(target)

    prefix = f"{label} " if label else ""
    if skipped:
        print(f"{prefix}[跳过] 已安装：{' '.join(skipped)}", flush=True)
    if not pending:
        print(f"{prefix}[完成] 无需安装（全部已就绪）", flush=True)
        return True
    print(f"{prefix}[安装] 待安装：{' '.join(pending)}", flush=True)

    if retry:
        # 仅在失败重试时升级 pip，首次安装不重复这一长耗时步骤。
        try:
            subprocess.check_call(pip_upgrade_command(mirror))
        except subprocess.CalledProcessError as exc:
            print(f"[!] pip 升级失败，继续尝试安装：{exc}")
        except KeyboardInterrupt:
            print(INTERRUPT_HINT, flush=True)
            raise SystemExit(130)

    try:
        subprocess.check_call(install_command(pending, mirror))
        return True
    except KeyboardInterrupt:
        print(INTERRUPT_HINT, flush=True)
        raise SystemExit(130)
    except subprocess.CalledProcessError as exc:
        print(f"[!] pip install failed: {exc}")
        if not mirror:
            print("[*] Retrying with mirror ...")
            return pip_install(pending, mirror=True, retry=True, label=label)
        return False


def check_ffmpeg() -> bool:
    ok = (shutil.which("ffmpeg") or find_ffmpeg()) is not None
    if not ok:
        print("[!] ffmpeg not found. Check the bundled audio tools.")
        if sys.platform.startswith("win"):
            print("    winget install Gyan.FFmpeg")
        elif sys.platform == "darwin":
            print("    brew install ffmpeg")
        else:
            print("    sudo apt install ffmpeg  (or your distro package)")
    return ok


def main():
    n = load_env()
    if n:
        print(f"[env] loaded {n} keys from .env", flush=True)
    ap = argparse.ArgumentParser(description="Bootstrap Hy MT3 subtitle app")
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--skip-pip", action="store_true")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--tier", choices=["auto", "1.8b", "7b"], default="auto")
    args = ap.parse_args()

    hw = detect()
    rec = hw.recommend()
    tier = rec["tier"] if args.tier == "auto" else args.tier
    print("=== hardware & recommendation ===")
    print(describe(hw, rec))
    print(f"\n[plan] target tier = {tier}\n")

    if not args.skip_pip:
        print("[1/4] installing Python dependencies ...")
        # 第一批：轻量包，几秒内完成，先给用户可见进展。
        if not pip_install(LIGHT_PKGS, args.mirror, label="[1/2] 轻量核心包"):
            print("[error] dependency install failed; see messages above.")
            sys.exit(2)

        # 第二批：重型包。仅当确实有待装项时才打印耗时预期提示。
        heavy_pending, _ = split_installed(HEAVY_PKGS)
        if heavy_pending:
            print(f"\n{HEAVY_INSTALL_HINT}\n", flush=True)
        if not pip_install(HEAVY_PKGS, args.mirror, label="[2/2] 重型语音依赖"):
            print("[error] dependency install failed; see messages above.")
            sys.exit(2)
    else:
        print("[1/4] skipped pip (--skip-pip)")

    if not args.skip_model:
        print(f"\n[2/4] downloading model tier={tier} ...")
        env = os.environ.copy()
        if args.mirror:
            env["HF_ENDPOINT"] = "https://hf-mirror.com"
        cmd = [sys.executable, "download_model.py", "--model", tier]
        rc = subprocess.call(cmd, env=env)
        if rc != 0:
            print("[!] model download failed; you can retry later.")
        from core import xasr
        selected = env.get("ASR_MODEL")
        selected = selected if selected in xasr.MODELS else xasr.DEFAULT
        if subprocess.call([sys.executable, "download_model.py", "--asr", selected], env=env):
            print(f"[!] 语音模型未就绪，可重试 python download_model.py --asr {selected}")
    else:
        print("\n[2/4] skipped model (--skip-model)")

    print("\n[3/4] checking ffmpeg ...")
    check_ffmpeg()

    print("\n[4/4] locating llama-server ...")
    engine = find_llama_server()
    if engine:
        print(f"[ok] {engine}")
    else:
        print(f"[!] not found.\n    {install_hint()}")

    print("\n=== next ===")
    print("  python start.py")
    print("  then open  http://localhost:8000/subtitle")


if __name__ == "__main__":
    main()
