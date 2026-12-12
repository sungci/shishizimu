"""实时字幕 中文交互式主菜单（由纯 ASCII 启动器调用）。

bat 启动器只负责设置 UTF-8 代码页与定位工作目录，所有中文交互提示都在这里
由 Python 输出，从根上避免 cmd 按 CP936 解析 UTF-8 bat 字节流造成的乱码。

用法：
    python menu.py             # 交互式主菜单
    python menu.py --mirror    # 额外参数原样转发给 bootstrap.py / start.py / doctor.py

兼容 Python 3.11 ~ 3.14。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Sequence

import doctor
from core import APP_DISPLAY_NAME
from core.hardware import detect, describe
from core.paths import APP_DIR, find_llama_server

# 菜单选项：(序号, 文案)。与下方 ACTION_KEYS 一一对应。
MENU_OPTIONS: tuple[tuple[str, str], ...] = (
    ("1", "首次安装 / 检查运行环境"),
    ("2", "启动实时字幕            <-- 日常使用选这个"),
    ("3", "打开字幕页面说明"),
    ("4", "查看本机硬件与配置建议"),
    ("5", "环境自检"),
    ("0", "退出"),
)

ACTION_KEYS: dict[str, str] = {
    "1": "install",
    "2": "start",
    "3": "docs",
    "4": "info",
    "5": "doctor",
    "0": "quit",
}

INSTALL_TEXT = """\
============================================================
  首次安装 / 检查运行环境
============================================================

这一步会：探测硬件 -> 安装 Python 依赖 -> 下载翻译模型 ->
          检查 ffmpeg -> 定位翻译引擎。
首次运行需要下载约 1.35 GB 模型，请耐心等待。
"""

DOCS_TEXT = """\
============================================================
  字幕页面说明
============================================================

服务启动后，在浏览器打开：

   http://localhost:8000/subtitle   <-- 推荐：大字双语页
   http://localhost:8000/           （官方字幕界面）

使用步骤：
  1. 在页面顶部「音频来源」中选择：
     - 麦克风：本机发言 / 线下会议
     - 浏览器标签页：网页版会议对方声音（共享时勾选"分享标签页音频"）
     - 麦克风 + 标签页：双方字幕
     - 本地采集代理：腾讯会议/Zoom 等桌面客户端（另运行 audio_agent.py）
  2. 点击「开始字幕」并授权音频权限。
  3. 约 1-2 秒后显示「原文 + 译文」双语字幕。

详细方案与故障排查请阅读 README.md。
"""


def configure_stdout() -> None:
    """Windows 下把标准流统一为 UTF-8，避免 chcp 与 Python 默认编码不一致。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def format_menu() -> str:
    """生成主菜单文本（纯函数，便于测试）。"""
    lines = [
        "",
        " " + "=" * 60,
        f"                    {APP_DISPLAY_NAME}",
        "             Realtime Bilingual Subtitle (Local)",
        " " + "=" * 60,
        "",
        "   本机语音实时转写 + 双语字幕，数据全程本地处理，不上传。",
        "",
        " " + "-" * 60,
    ]
    for key, label in MENU_OPTIONS:
        lines.append(f"    [{key}]  {label}")
    lines.extend([" " + "-" * 60, ""])
    return "\n".join(lines)


def resolve_action(choice: str) -> str | None:
    """把用户输入的序号映射为动作名；非法输入返回 None。"""
    return ACTION_KEYS.get(choice.strip())


def run_script(script_name: str, extra_args: Sequence[str] = ()) -> int:
    """用当前解释器执行项目内脚本，返回子进程退出码。"""
    command = [sys.executable, str(APP_DIR / script_name), *extra_args]
    try:
        return subprocess.call(command, cwd=str(APP_DIR))
    except OSError as exc:
        print(f"  [错误] 无法执行 {script_name}：{exc}")
        return 1


def environment_ready(checks: Sequence[dict[str, str]] | None = None) -> tuple[bool, str]:
    """启动前拦截：返回 (是否就绪, 异常项报告)。checks 可注入以便测试。"""
    if checks is None:
        checks = doctor.run_checks()
    summary = doctor.summarize(checks)
    if summary["ready"]:
        return True, ""
    return False, doctor.format_quiet(checks, summary)


def handle_install(extra_args: Sequence[str]) -> int:
    """执行环境安装 / 检查分支。"""
    print(INSTALL_TEXT)
    return run_script("bootstrap.py", extra_args)


def handle_start(extra_args: Sequence[str]) -> int:
    """执行实时字幕启动分支；依赖缺失时先拦截，端口被旧服务占用时提示自动重启。"""
    ready, detail = environment_ready()
    if not ready:
        print("\n  [环境未就绪] 请先选 [1] 安装环境；需要查看详情可选 [5] 环境自检。")
        if detail:
            print(detail)
        return 0
    print("  [ OK ] 环境自检通过。")
    args_to_pass = list(extra_args)
    if "--replace" not in args_to_pass and (doctor.port_in_use(8000) or doctor.port_in_use(8080)):
        print("  [提示] 检测到旧服务仍在运行（8000 或 8080 端口被占用）。")
        if sys.stdin.isatty():
            ans = input("  是否自动关闭旧服务并用最新配置重启？[Y/n]: ").strip().lower()
            if ans in ("", "y", "yes"):
                args_to_pass.append("--replace")
            else:
                print("  已取消启动。请先关闭旧窗口后再启动。")
                return 0
        else:
            args_to_pass.append("--replace")
    print("  正在启动服务，请稍候；出现 \"=== READY ===\" 后按提示打开字幕页面。")
    print("  按 Ctrl + C 可停止全部服务。\n")
    return run_script("start.py", args_to_pass)


def handle_info() -> int:
    """直接调用 core.hardware 输出本机硬件与配置建议。"""
    hardware = detect()
    recommendation = hardware.recommend()
    print(describe(hardware, recommendation))
    print("llama-server:", find_llama_server() or "NOT FOUND")
    print("subtitle page: http://localhost:8000/subtitle")
    return 0


def clear_screen() -> None:
    """仅在真实终端清屏，避免管道/重定向时输出控制字符。"""
    if not sys.stdout.isatty():
        return
    os.system("cls" if sys.platform.startswith("win") else "clear")


def pause() -> None:
    """仅在交互终端等待回车；非交互场景直接返回，避免被脚本调用时挂起。"""
    if not sys.stdin.isatty():
        return
    try:
        input("\n  按回车键返回主菜单...")
    except (EOFError, KeyboardInterrupt):
        pass


def main(argv: Sequence[str] | None = None) -> int:
    """主循环；正常退出返回 0。"""
    configure_stdout()
    extra_args = list(sys.argv[1:] if argv is None else argv)
    while True:
        clear_screen()
        print(format_menu())
        try:
            choice = input("  请输入序号后回车 [0-5]: ")
        except (EOFError, KeyboardInterrupt):
            print("\n  已退出「实时字幕」。")
            return 0

        action = resolve_action(choice)
        if action is None:
            print("  [提示] 无效输入，请重新选择。")
            if sys.stdin.isatty():
                time.sleep(2)
            continue
        if action == "quit":
            print("\n  已退出「实时字幕」。\n")
            return 0

        try:
            if action == "install":
                handle_install(extra_args)
            elif action == "start":
                handle_start(extra_args)
            elif action == "docs":
                print(DOCS_TEXT)
            elif action == "info":
                handle_info()
            elif action == "doctor":
                run_script("doctor.py", extra_args)
        except KeyboardInterrupt:
            print("\n  [提示] 操作已中断，返回主菜单。")
        except EOFError:
            print("\n  [提示] 输入结束，返回主菜单。")
        except Exception as exc:  # noqa: BLE001 - 单个分支失败不应让整个菜单崩溃
            print(f"  [错误] 操作失败：{exc}")
        pause()


if __name__ == "__main__":
    sys.exit(main())
