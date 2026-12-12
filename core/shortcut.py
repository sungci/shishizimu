"""Windows 桌面与开始菜单快捷方式创建工具（零第三方依赖）。

通过 PowerShell UTF-16LE Base64 -EncodedCommand 调用 WScript.Shell COM 创建 .lnk，
彻底规避中文路径（如「桌面」「实时字幕 1.0.lnk」）在命令行传参或 GBK/UTF-8 混用时的乱码问题。
"""
from __future__ import annotations

import base64
import os
import subprocess
from pathlib import Path

from . import APP_DISPLAY_NAME
from .paths import is_windows

DEFAULT_SHORTCUT_NAME = APP_DISPLAY_NAME


def resolve_desktop_dir() -> Path:
    """解析当前用户的真实桌面目录（兼容 OneDrive 重定向桌面）。"""
    if is_windows():
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders",
            ) as key:
                raw, _ = winreg.QueryValueEx(key, "Desktop")
                expanded = os.path.expandvars(str(raw))
                p = Path(expanded).expanduser()
                if p.is_dir():
                    return p
        except OSError:
            pass
    return Path.home() / "Desktop"


def resolve_start_menu_dir() -> Path:
    """解析当前用户「开始菜单 -> 程序」目录。"""
    if is_windows():
        appdata = (os.environ.get("APPDATA") or "").strip()
        if appdata:
            return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    return Path.home() / ".local" / "share" / "applications"


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _build_ps_shortcut_script(
    lnk_path: Path,
    target_path: Path,
    working_dir: Path,
    arguments: str = "",
    icon_location: str = "",
    description: str = "",
) -> str:
    lines = [
        "$ws = New-Object -ComObject WScript.Shell",
        f"$sc = $ws.CreateShortcut({_ps_quote(str(lnk_path))})",
        f"$sc.TargetPath = {_ps_quote(str(target_path))}",
        f"$sc.WorkingDirectory = {_ps_quote(str(working_dir))}",
    ]
    if arguments:
        lines.append(f"$sc.Arguments = {_ps_quote(arguments)}")
    if icon_location:
        lines.append(f"$sc.IconLocation = {_ps_quote(icon_location)}")
    if description:
        lines.append(f"$sc.Description = {_ps_quote(description)}")
    lines.append("$sc.Save()")
    return "\n".join(lines)


def create_shortcut(
    target_path: str | Path,
    *,
    name: str = DEFAULT_SHORTCUT_NAME,
    directory: str | Path | None = None,
    working_dir: str | Path | None = None,
    arguments: str = "",
    icon_path: str | Path | None = None,
    description: str = f"{APP_DISPLAY_NAME} - 本地双语实时字幕与会议记录",
) -> Path:
    """创建桌面快捷方式（Windows 下生成 .lnk，非 Windows 返回预期路径仅做兜底）。"""
    target = Path(target_path).expanduser().resolve()
    dest_dir = Path(directory).expanduser().resolve() if directory else resolve_desktop_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = name[:-4] if name.lower().endswith(".lnk") else name
    lnk = dest_dir / f"{safe_name}.lnk"
    work = Path(working_dir).expanduser().resolve() if working_dir else target.parent

    icon_loc = str(Path(icon_path).expanduser().resolve()) if icon_path else f"{target},0"
    if not is_windows():
        raise OSError("仅 Windows 支持生成 .lnk 桌面快捷方式")

    script = _build_ps_shortcut_script(
        lnk_path=lnk,
        target_path=target,
        working_dir=work,
        arguments=arguments,
        icon_location=icon_loc,
        description=description,
    )
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
        timeout=20,
    )
    if res.returncode != 0 or not lnk.exists():
        detail = (res.stderr or res.stdout or "").strip()
        raise OSError(f"创建快捷方式失败（exit={res.returncode}）：{detail}")
    return lnk
