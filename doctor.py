"""实时字幕 环境自检（跨平台、零第三方依赖）。

逐项检查 Python 版本、依赖包、ffmpeg、llama-server、GGUF 模型、资源文件、
端口占用与 .env 配置，并给出可执行的修复建议。

项目运行环境支持 Python 3.11 ~ 3.14。3.14 的兼容性提示不阻断启动。

用法：
    python doctor.py              # 人类可读报告
    python doctor.py --json       # 结构化 JSON（供测试/脚本使用）
    python doctor.py --quiet      # 只输出异常项，退出码 0=就绪 / 2=有缺失

退出码：0 表示可以直接启动；2 表示存在阻断性缺失。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import socket
import sys
from pathlib import Path
from typing import Any, Sequence

from core import APP_DISPLAY_NAME, xasr
from core.term_context import SCENES
from core.paths import APP_DIR, find_ffmpeg, find_gguf, find_llama_server, install_hint, model_dir

OK = "OK"
MISSING = "缺失"
WARN = "警告"

# (import 名, pip 安装名)。fastapi 显式列出：03_server.py 直接 import 它，
DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("sherpa_onnx", "sherpa-onnx"),
    ("onnxruntime", "onnxruntime"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("httpx", "httpx"),
    ("huggingface_hub", "huggingface_hub"),
    ("numpy", "numpy"),
    ("soundcard", "soundcard"),
    ("websockets", "websockets"),
)

PIP_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"
REQUIRED_FILES: tuple[str, ...] = (
    *(f"glossaries/{scene}.txt" for scene in SCENES), "subtitle.html", "03_server.py", "start.py",
)
CHECK_PORTS: tuple[int, ...] = (8000, 8080)

# Python 版本策略：3.11~3.13 官方支持，3.14 可用但仅警告、不阻断启动。
PYTHON_MIN_MINOR = 11
PYTHON_OFFICIAL_MAX_MINOR = 13
PYTHON_ACCEPTED_MAX_MINOR = 14


# ---------------------------------------------------------------------------
# 纯函数（可独立单元测试）
# ---------------------------------------------------------------------------
def make_check(check_id: str, name: str, status: str, detail: str,
               fix: str = "") -> dict[str, str]:
    """构造一条检查结果。"""
    return {"id": check_id, "name": name, "status": status,
            "detail": detail, "fix": fix}


def pip_command(packages: Sequence[str], mirror: bool = False) -> str:
    """生成可直接复制执行的 pip 安装命令。"""
    parts: list[str] = []
    for pkg in packages:
        parts.append(f'"{pkg}"' if ("[" in pkg or " " in pkg) else pkg)
    cmd = "python -m pip install " + " ".join(parts)
    return f"{cmd} -i {PIP_MIRROR}" if mirror and parts else cmd


def parse_env_file(path: str | Path) -> dict[str, str]:
    """只读解析 .env（不修改 os.environ），跳过注释/空值/非法行。"""
    p = Path(path)
    if not p.exists():
        return {}
    result: dict[str, str] = {}
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and val:
            result[key] = val
    return result


def python_version_status(version: Sequence[int]) -> tuple[str, str, str]:
    """判定 Python 版本：返回 (status, detail, fix)，可注入版本元组便于测试。

    3.11 ~ 3.13 为官方支持（OK）；3.14 视为可用但给出兼容性警告（WARN），
    不进入 blockers，因此不会阻断启动；其余版本判为 MISSING。
    """
    parts = list(version)
    major = parts[0] if len(parts) > 0 else 0
    minor = parts[1] if len(parts) > 1 else 0
    micro = parts[2] if len(parts) > 2 else 0
    text = f"{major}.{minor}.{micro}"
    supported = (major == 3
                 and PYTHON_MIN_MINOR <= minor <= PYTHON_ACCEPTED_MAX_MINOR)
    if not supported:
        return (
            MISSING,
            f"当前 {text}（要求 3.11 ~ 3.14）",
            "安装 Python 3.11 ~ 3.14，并在安装时勾选 Add Python to PATH",
        )
    if minor > PYTHON_OFFICIAL_MAX_MINOR:
        return (
            WARN,
            f"当前 {text}（可用范围 3.11 ~ 3.14；官方支持 3.11 ~ 3.13，"
            "3.14 可能有依赖兼容风险）",
            "如遇依赖安装报错，建议改用 Python 3.13",
        )
    return (OK, f"当前 {text}（官方支持 3.11 ~ 3.13）", "")


def summarize(checks: Sequence[dict[str, str]]) -> dict[str, Any]:
    """汇总结论：是否可启动、阻断项、警告项与去重后的下一步建议。"""
    blockers = [c for c in checks if c["status"] == MISSING]
    warnings = [c for c in checks if c["status"] == WARN]
    steps: list[str] = []
    for check in blockers:
        fix = (check.get("fix") or "").strip()
        if fix and fix not in steps:
            steps.append(fix)
    if steps:
        steps.append("修复后运行 python doctor.py 复查，再执行 python start.py")
    else:
        steps.append("运行 python start.py，然后打开 http://localhost:8000/subtitle")
    return {
        "ready": not blockers,
        "blockers": [c["id"] for c in blockers],
        "warnings": [c["id"] for c in warnings],
        "next_steps": steps,
    }


def format_report(checks: Sequence[dict[str, str]], summary: dict[str, Any]) -> str:
    """生成人类可读的完整报告。"""
    lines = [f"=== {APP_DISPLAY_NAME} 环境自检 ===", ""]
    for check in checks:
        lines.append(f"[{check['status']}] {check['name']}：{check['detail']}")
        if check.get("fix"):
            lines.append(f"       建议：{check['fix']}")
    lines.append("")
    if summary["ready"]:
        lines.append("[结论] 环境就绪，可以直接启动。")
    else:
        lines.append(
            f"[结论] 环境未就绪，缺失 {len(summary['blockers'])} 项："
            + "、".join(summary["blockers"]))
    lines.append("[下一步]")
    for index, step in enumerate(summary["next_steps"], 1):
        lines.append(f"  {index}. {step}")
    return "\n".join(lines)


def format_quiet(checks: Sequence[dict[str, str]], summary: dict[str, Any]) -> str:
    """生成启动前的简短报告：只列异常项与最终结论。"""
    lines: list[str] = []
    for check in checks:
        if check["status"] == OK:
            continue
        lines.append(f"[{check['status']}] {check['name']}：{check['detail']}")
        if check.get("fix"):
            lines.append(f"       建议：{check['fix']}")
    if summary["ready"]:
        lines.append("[结论] 环境就绪。")
    else:
        lines.append("[结论] 环境未就绪，请先选 [1] 安装环境，或选 [5] 查看自检详情。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 环境探测
# ---------------------------------------------------------------------------
def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """先用 connect 探测监听者，再用 bind 探测已绑定未监听的端口。"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.3)
            if probe.connect_ex((host, port)) == 0:
                return True
    except OSError:
        return True
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, port))
        return False
    except OSError:
        return True


def recommended_tier() -> str:
    """读取硬件推荐档位；探测失败时安全回落到 1.8b。"""
    try:
        from core.hardware import detect

        return str(detect().recommend()["tier"])
    except Exception:  # noqa: BLE001 - 自检不能因探测失败而中断
        return "1.8b"


def _package_installed(module_name: str) -> bool:
    """用 find_spec 检测包是否存在，绝不真正 import 第三方模块。"""
    try:
        if module_name == "sherpa_onnx":
            from importlib.machinery import EXTENSION_SUFFIXES
            lib = Path(__file__).resolve().parent / "native-runtime" / "sherpa_onnx" / "lib"
            if any((lib / ("_sherpa_onnx" + s)).is_file() for s in EXTENSION_SUFFIXES):
                return True
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _ffmpeg_fix() -> str:
    if sys.platform.startswith("win"):
        return "winget install Gyan.FFmpeg  （或 choco install ffmpeg）"
    if sys.platform == "darwin":
        return "brew install ffmpeg"
    return "sudo apt install ffmpeg  （或发行版对应包管理器）"


def run_checks() -> list[dict[str, str]]:
    """执行全部检查项，返回结构化结果列表。"""
    checks: list[dict[str, str]] = []

    # 1. Python 版本（3.14 仅警告，不阻断）
    version_status, version_detail, version_fix = python_version_status(sys.version_info)
    checks.append(make_check(
        "python", "Python 版本", version_status, version_detail, version_fix))

    # 2. 依赖包（find_spec，不触发 import）
    missing_pips: list[str] = []
    for module_name, pip_name in DEPENDENCIES:
        installed = _package_installed(module_name)
        detail = "已安装" if installed else f"未安装（pip 包名：{pip_name}）"
        checks.append(make_check(
            f"dep.{module_name}", f"依赖 {module_name}", OK if installed else MISSING,
            detail))
        if not installed:
            missing_pips.append(pip_name)
    if missing_pips:
        install_cmd = pip_command(missing_pips, mirror=True)
        for check in checks:
            if check["id"].startswith("dep.") and check["status"] == MISSING:
                check["fix"] = install_cmd

    # 3. ffmpeg
    ffmpeg_path = shutil.which("ffmpeg") or find_ffmpeg()
    checks.append(make_check(
        "ffmpeg", "ffmpeg", OK if ffmpeg_path else MISSING,
        ffmpeg_path or "未找到随包音频工具或 PATH 中的 ffmpeg",
        "" if ffmpeg_path else _ffmpeg_fix()))

    # 4. llama-server
    server = find_llama_server()
    checks.append(make_check(
        "llama_server", "llama-server 翻译引擎", OK if server else MISSING,
        server or "未定位到（使用 --no-mt 外接翻译服务时可忽略）",
        "" if server else install_hint()))

    # 5. GGUF 模型
    gguf = find_gguf() or find_gguf("7b")
    tier = recommended_tier()
    checks.append(make_check(
        "gguf", "GGUF 翻译模型", OK if gguf else MISSING,
        str(gguf) if gguf else f"models/ 下未找到 GGUF（推荐档位 {tier}）",
        "" if gguf else f"python download_model.py --model {tier}；"
                        "国内网络可先 set HF_ENDPOINT=https://hf-mirror.com（Linux/macOS 用 export）"))

    # Only the selected decoder is required. A second profile is optional.
    cfg_path = APP_DIR / "portable.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}
    selected = next((v for v in (cfg.get("custom_asr"), cfg.get("asr_model"), os.getenv("ASR_MODEL"))
                     if v in xasr.MODELS), xasr.DEFAULT)
    root = APP_DIR / "models" if cfg.get("portable_mode") else model_dir()
    if cfg.get("portable_mode") is False and isinstance(cfg.get("data_dir"), str) and cfg["data_dir"]:
        root = Path(cfg["data_dir"]) / "models"
    asr_ready = xasr.ready(root, selected, verify=True)
    checks.append(make_check(
        "xasr", "X-ASR 中英流式模型", OK if asr_ready else MISSING,
        f"{selected} 校验通过" if asr_ready else f"{selected} 缺失或校验失败",
        "" if asr_ready else "请在启动配置中修复语音模型"))

    # 6. 关键资源文件
    for name in REQUIRED_FILES:
        path = APP_DIR / name
        exists = path.is_file()
        checks.append(make_check(
            f"file.{name}", f"资源 {name}", OK if exists else MISSING,
            str(path) if exists else "文件不存在",
            "" if exists else f"从项目目录恢复 {name}"))

    # 7. 端口占用
    for port in CHECK_PORTS:
        busy = port_in_use(port)
        hint = ("如为本程序已在运行可忽略；若为 Windows 系统保留端口（Hyper-V/Docker），"
                "start.py 启动时会自动切换空闲端口；否则可修改 .env 中的 "
                + ("PORT" if port == 8000 else "MT_URL 端口"))
        checks.append(make_check(
            f"port.{port}", f"端口 {port}", WARN if busy else OK,
            "已被占用或系统保留" if busy else "空闲可用",
            hint if busy else ""))

    # 8. .env 配置
    env_path = APP_DIR / ".env"
    if env_path.is_file():
        data = parse_env_file(env_path)
        checks.append(make_check(
            "env", ".env 配置", OK,
            f"已启用（{len(data)} 个有效键），start.py / bootstrap.py 会自动加载"))
    else:
        checks.append(make_check(
            "env", ".env 配置", WARN, "未创建，使用内置默认值",
            "复制 .env.example 为 .env 后按需修改（可选）"))

    return checks


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口。返回进程退出码。"""
    parser = argparse.ArgumentParser(description=f"{APP_DISPLAY_NAME} 环境自检")
    parser.add_argument("--json", action="store_true", help="输出结构化 JSON")
    parser.add_argument("--quiet", action="store_true", help="只输出异常项（启动前快速检查）")
    args = parser.parse_args(argv)

    checks = run_checks()
    summary = summarize(checks)

    if args.json:
        print(json.dumps({
            "ready": summary["ready"],
            "blockers": summary["blockers"],
            "warnings": summary["warnings"],
            "next_steps": summary["next_steps"],
            "checks": checks,
        }, ensure_ascii=False, indent=2))
    elif args.quiet:
        print(format_quiet(checks, summary))
    else:
        print(format_report(checks, summary))
    return 0 if summary["ready"] else 2


if __name__ == "__main__":
    sys.exit(main())
