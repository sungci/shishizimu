"""本机 Web 设置的表单边界与安装流程。耗时探测和安装由调用方放到工作线程。"""
from __future__ import annotations

import os
import re
from pathlib import Path

from . import portable


# 表单只接受用户可以选择的取值。解析后的模型、解释器和其他内部配置不经过浏览器。
_ASR_MODELS = ("tiny", "base", "small", "medium", "large-v3-turbo")
_TIERS = ("1.8b", "7b")
_OPTIONS = {
    "quality_preset": ("质量档位", "balanced", tuple(dict(portable.QUALITY_PRESETS))),
    "custom_asr": ("识别模型", "auto", ("auto", *_ASR_MODELS)),
    "custom_tier": ("翻译模型", "auto", ("auto", *_TIERS)),
    "asr_lang": ("识别语言", "auto", ("auto", "zh", "en")),
    "target_lang": ("翻译语言", "双语互译", ("双语互译", "简体中文", "英语", "不翻译")),
    "audio_source": ("音源", "agent_mix", tuple(dict(portable.AUDIO_SOURCE_CHOICES))),
    "refine_tier": ("润色模型", "none", tuple(dict(portable.REFINE_CHOICES))),
    "download_source": ("下载通道", "auto", tuple(dict(portable.DOWNLOAD_SOURCE_CHOICES))),
}
_FIELDS = _OPTIONS.keys() | {"install_dir", "data_dir", "portable_mode", "denoise"}
_ENV_KEYS = {"ASR_MODEL", "ASR_LANG", "TARGET_LANG", "AUDIO_DENOISE", "ASR_REFINE", "REFINE_TIER"}
_UNSAFE_PATH = re.compile(r'[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff<>:"|?*;]')
_DEVICE = re.compile(r"(?:CON|AUX|PRN|NUL|CONIN\$|CONOUT\$|(?:LPT|COM)[0-9¹²³]) *(?:\.|$)", re.I)


def _local_path(raw: str, label: str) -> Path:
    """在访问磁盘前排除网络共享、设备路径及环境变量注入。"""
    invalid = f"{label}请填写本机绝对路径，并选择磁盘根目录下的文件夹。"
    if not isinstance(raw, str) or not raw or len(raw) > 32767 or raw != raw.strip():
        raise ValueError(invalid)
    if raw.replace("\\", "/").startswith("//"):
        raise ValueError(invalid)
    path = Path(raw)
    if not path.is_absolute() or path == path.parent:
        raise ValueError(invalid)
    for part in path.parts[1:]:
        if len(part) > 255 or part.endswith((".", " ")) or _UNSAFE_PATH.search(part) or _DEVICE.match(part):
            raise ValueError(invalid)
    if os.name == "nt":
        import ctypes

        if ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 4:  # DRIVE_REMOTE
            raise ValueError(invalid)
    return path


def _directory(raw: str, label: str) -> str:
    """允许尚未创建的目录，检查解析后的实际位置和最近的已有父目录。"""
    path = _local_path(raw, label)
    try:
        resolved = path.resolve()
        if resolved != path:
            _local_path(str(resolved), label)
        parent = resolved
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if not parent.is_dir():
            raise ValueError(f"{label}不可用，请选择其他文件夹。")
    except (OSError, RuntimeError):
        raise ValueError(f"无法访问{label}，请检查磁盘和目录权限。") from None
    return str(resolved)


def pick_folder(raw: str, default: Path) -> str:
    """Show the OS picker only on request. A frozen EXE cannot run Python via -c."""
    import tkinter
    from tkinter import filedialog

    try:
        start = Path(_directory(raw, "目录"))
    except ValueError:
        start = default
    while start != start.parent and not start.is_dir():
        start = start.parent
    root = tkinter.Tk()
    try:
        root.withdraw()
        return filedialog.askdirectory(parent=root, initialdir=str(start), title="选择本地文件夹") or ""
    finally:
        root.destroy()


def read_env_dict(env_file: Path) -> dict[str, str]:
    """Read launcher settings without mutating the process environment."""
    try:
        lines = env_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return {}
    values = {}
    for line in lines:
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and not key.startswith("#") and value:
            values[key] = value
    return values


def _env_settings(install_dir: str) -> dict[str, str]:
    """Only the allowed fields can reach the Web settings form."""
    try:
        values = read_env_dict(Path(install_dir) / ".env")
    except OSError:
        return {}
    return {k: v for k, v in values.items() if k in _ENV_KEYS}


def _refine_tier(cfg: dict, env: dict) -> str:
    tier = cfg.get("refine_tier") or env.get("REFINE_TIER")
    enabled = cfg.get("asr_refine")
    if enabled is None and not cfg.get("refine_tier"):
        enabled = env.get("ASR_REFINE", "0").lower() in ("1", "true")
    if enabled is False:
        return "none"
    if tier in ("1.5b", "3b"):
        return tier
    return "1.5b" if enabled is True else "none"


def defaults(cfg: dict | None, default_dir: Path) -> dict:
    """仅返回白名单字段，模型手动选择与上次硬件解析结果分开处理。"""
    cfg = cfg if isinstance(cfg, dict) else {}
    try:
        inst = _directory(cfg.get("install_dir") or str(default_dir), "安装目录")
    except ValueError:
        inst = _directory(str(default_dir), "安装目录")
    together = cfg.get("portable_mode") is not False
    data = inst
    if not together and cfg.get("data_dir"):
        try:
            data = _directory(cfg["data_dir"], "数据目录")
        except ValueError:
            data = ""  # 旧数据盘不可用时要求重新选择，不能悄悄改写其他位置。
    env = _env_settings(inst)
    denoise = cfg.get("denoise")
    result = {
        "install_dir": inst, "data_dir": data, "portable_mode": together,
        "denoise": denoise if isinstance(denoise, bool) else env.get("AUDIO_DENOISE", "1") != "0",
    }
    preferences = {
        **cfg,
        "asr_lang": cfg.get("asr_lang") or env.get("ASR_LANG"),
        "target_lang": cfg.get("target_lang") or env.get("TARGET_LANG"),
        "audio_source": portable.normalize_audio_source(cfg.get("audio_source")),
        "refine_tier": _refine_tier(cfg, env),
        "download_source": cfg.get("download_source") or ("official" if cfg.get("mirror") is False else "auto"),
    }
    for key, (_, fallback, options) in _OPTIONS.items():
        value = preferences.get(key)
        result[key] = value if value in options else fallback
    return result


def validate(form: dict) -> dict:
    """验证完整 JSON 表单并规范化目录，不创建目录、不写配置。"""
    if not isinstance(form, dict) or form.keys() != _FIELDS:
        raise ValueError("设置字段缺失或不受支持，请刷新后重试。")
    if not isinstance(form["portable_mode"], bool) or not isinstance(form["denoise"], bool):
        raise ValueError("便携模式和降噪开关必须是布尔值。")
    for key, (name, _, options) in _OPTIONS.items():
        if form[key] not in options:
            raise ValueError(f"请选择有效的{name}。")
    inst = _directory(form["install_dir"], "安装目录")
    if form["portable_mode"]:
        if form["data_dir"] not in ("", form["install_dir"]):
            _local_path(form["data_dir"], "数据目录")
        data = inst
    else:
        data = _directory(form["data_dir"], "数据目录")
    return dict(form, install_dir=inst, data_dir=data)


def ready(cfg: dict | None) -> tuple[bool, list[str]]:
    """启动时只检查当前安装和已经选定的模型，不运行硬件探测或安装子进程。"""
    if not isinstance(cfg, dict) or not cfg.get("install_dir"):
        return False, ["尚未配置"]
    try:
        inst = _directory(cfg["install_dir"], "安装目录")
        data = inst if cfg.get("portable_mode", True) else _directory(cfg.get("data_dir"), "数据目录")
        env = _env_settings(inst)
        asr = cfg.get("custom_asr")
        if asr not in _ASR_MODELS:
            asr = cfg.get("asr_model") or env.get("ASR_MODEL")
        # 旧版支持的模型别名也可以复用，但不能把路径传入模型缓存查找。
        if asr is not None and (not isinstance(asr, str) or not re.fullmatch(r"[\w][\w.-]{0,100}", asr)):
            return False, ["识别模型配置无效"]
        tier = cfg.get("custom_tier")
        if tier not in _TIERS:
            tier = cfg.get("tier")
        return portable.quick_check_installation(
            inst, data, asr_model=asr, tier=tier if tier in _TIERS else None,
            refine_tier=_refine_tier(cfg, env),
        )
    except (ValueError, OSError, RuntimeError):
        return False, ["安装目录或配置无法读取"]


def _inspect(form: dict) -> dict:
    hw = portable.detect()
    asr, tier = portable.resolve_quality_preset(
        form["quality_preset"], hw,
        explicit_asr=None if form["custom_asr"] == "auto" else form["custom_asr"],
        explicit_tier=None if form["custom_tier"] == "auto" else form["custom_tier"],
    )
    models = {"asr_model": asr, "tier": tier, "refine_tier": form["refine_tier"]}
    inst, data = form["install_dir"], form["data_dir"]
    # 完整扫描能发现缺失依赖，但会识别随包工具或系统 Python，还需确认目标目录的实际部署。
    _, missing = portable.quick_check_installation(inst, data, **models)
    report = portable.probe_environment(inst, data, **models)
    missing = list(missing)
    if not report.python_exe:
        missing.append("运行环境")
    elif report.missing_packages:
        missing.append("Python 依赖（" + "、".join(report.missing_packages) + "）")
    components = {
        "音频组件": report.ffmpeg_path,
        "翻译引擎": report.llama_server_path,
        "翻译模型": report.gguf_path,
        "语音模型": report.asr_cached,
    }
    if form["refine_tier"] != "none":
        components["润色模型"] = report.refine_gguf_path
    missing.extend(name for name, present in components.items() if not present)
    hardware = f"CPU {hw.cpu_cores} 线程 · 内存 {hw.ram_gb:g} GB"
    if hw.has_gpu:
        hardware += f" · {hw.gpu_name} {hw.vram_gb:g} GB"
    return {
        **models, "ready": not missing, "missing": list(dict.fromkeys(missing)),
        "hardware": hardware, "free_gb": report.data_free_gb, "install_free_gb": report.install_free_gb,
        "asr_ready": "语音模型" not in missing, "mt_ready": "翻译模型" not in missing,
        "refine_ready": "润色模型" not in missing if "润色模型" in components else None,
        "refine_choices": list(portable.detect_refine_capabilities(hw).choices),
    }


def probe(form: dict) -> dict:
    """向 Web 页返回可序列化检查结果，省略本机程序路径与配置详情。"""
    prefs = validate(form)
    try:
        return _inspect(prefs)
    except OSError:
        raise RuntimeError("检查环境失败，请检查目录权限和本地运行组件。") from None


def _safe_message(message: str) -> str:
    """下载程序可能打印认证 URL、临时签名或环境变量。"""
    if re.search(r"(?i)(?:token|password|secret|api[_-]?key|authorization)\s*[:=]", message):
        return "已隐藏包含认证信息的日志。"
    return re.sub(r"(?i)https?://\S+", "[下载链接]", message)


def apply(form: dict, *, repair: bool, log: portable.LogFn, progress: portable.ProgressFn) -> dict:
    """提交偏好或补齐整套运行环境。只把校验后的表单传给原安装引擎。"""
    prefs = validate(form)
    if not isinstance(repair, bool):
        raise ValueError("修复选项必须是布尔值。")
    try:
        if not repair:
            progress(0.0, "正在检查当前配置…")
            report = _inspect(prefs)
            if report["ready"]:
                cfg = portable.save_user_preferences(
                    **prefs, asr_model=report["asr_model"], tier=report["tier"], auto_launch_subtitle=True,
                )
                progress(1.0, "已保存设置")
                return dict(cfg, setup_ready=True, missing_items=[])

        # 完整安装自行适配硬件，不能把自动推荐值回写为手动选择。
        custom_asr = prefs.pop("custom_asr")
        custom_tier = prefs.pop("custom_tier")
        return portable.run_auto_setup(
            **prefs, asr_model=None if custom_asr == "auto" else custom_asr, tier=custom_tier,
            auto_launch_subtitle=True, create_desktop_shortcut=False,
            log=lambda message: log(_safe_message(message)),
            progress=lambda pct, message: progress(pct, _safe_message(message)),
        )
    except OSError:
        raise RuntimeError("无法完成配置，请检查磁盘空间、目录权限和网络连接。") from None
