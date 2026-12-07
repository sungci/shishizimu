"""Hardware detection -> recommended model tier and runtime parameters.

Goal: a fresh PC can run `bootstrap.py` and get sane defaults without manual tuning.
"""
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass

from .paths import find_gguf, is_macos, is_windows


@dataclass
class Hardware:
    ram_gb: float
    gpu_name: str
    vram_gb: float
    cpu_cores: int
    platform: str

    @property
    def has_gpu(self) -> bool:
        return bool(self.gpu_name)

    @property
    def has_nvidia(self) -> bool:
        return self.has_gpu and "(metal)" not in self.gpu_name.lower()

    @property
    def gpu_vram_enough_7b(self) -> bool:
        return self.vram_gb >= 6.0

    def recommend(self, quality_first: bool = False) -> dict:
        """Return model tier + llama-server/ASR parameters tuned to this machine.

        Subtitle use case is latency-sensitive, so 1.8B is the default even on
        strong GPUs. Pass quality_first=True to opt into 7B when VRAM allows.
        """
        if quality_first and self.gpu_vram_enough_7b:
            tier, ngl, asr_model = "7b", 99, "small"
            note = "Quality-first + VRAM>=6GB: 7B Q4_K_M, higher BLEU but ~2x latency."
        elif self.has_gpu and self.vram_gb >= 3.5:
            tier, ngl, asr_model = "1.8b", 99, "small"
            note = "GPU >=3.5GB: 1.8B Q4_K_M full GPU offload - best latency for subtitles."
        elif self.ram_gb >= 12:
            tier, ngl, asr_model = "1.8b", 0, "small"
            note = "No usable GPU but RAM>=12GB: 1.8B on CPU; expect slower output."
        elif self.ram_gb >= 6:
            tier, ngl, asr_model = "1.8b", 0, "base"
            note = "Low RAM: 1.8B on CPU with base ASR to reduce memory pressure."
        else:
            tier, ngl, asr_model = "1.8b", 0, "tiny"
            note = "Minimal RAM: 1.8B CPU + tiny ASR. Consider a stronger machine."
        return {
            "tier": tier,
            "model_file": f"Hy-MT3-{('7B' if tier == '7b' else '1.8B')}-Q4_K_M.gguf",
            "ngl": ngl,
            "asr_model": asr_model,
            "note": note,
        }


def _win_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0


def _ram_gb() -> float:
    try:
        if is_windows():
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
                stderr=subprocess.DEVNULL, text=True, timeout=10,
                creationflags=_win_flags())
            return round(float(out.strip()) / (1024 ** 3), 1)
        if is_macos():
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"],
                                          stderr=subprocess.DEVNULL, text=True, timeout=10)
            return round(int(out.strip()) / (1024 ** 3), 1)
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / (1024 ** 2), 1)
    except Exception:
        pass
    # Last resort: os.sysconf where available
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round(pages * page_size / (1024 ** 3), 1)
    except Exception:
        return 0.0


def _nvidia() -> tuple[str, float]:
    if not shutil.which("nvidia-smi"):
        return "", 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=10,
            creationflags=_win_flags())
        line = out.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return parts[0], round(float(parts[1]) / 1024, 1)
    except Exception:
        return "", 0.0


def _apple_gpu() -> tuple[str, float]:
    if not is_macos():
        return "", 0.0
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                      stderr=subprocess.DEVNULL, text=True, timeout=10)
        name = out.strip()
        if "Apple" in name:  # Apple Silicon shares memory; unified memory budget
            mem_gb = _ram_gb()
            return f"{name} (Metal)", round(max(0.0, mem_gb - 2), 1)
    except Exception:
        pass
    return "", 0.0


def detect() -> Hardware:
    gpu_name, vram = _nvidia()
    if not gpu_name:
        gpu_name, vram = _apple_gpu()
    try:
        cores = os.cpu_count() or 0
    except Exception:
        cores = 0
    return Hardware(
        ram_gb=_ram_gb(),
        gpu_name=gpu_name,
        vram_gb=vram,
        cpu_cores=cores,
        platform=sys.platform,
    )


def describe(hw: Hardware, rec: dict) -> str:
    lines = [
        f"platform : {hw.platform}",
        f"cpu      : {hw.cpu_cores} logical cores",
        f"ram      : {hw.ram_gb} GB",
        f"gpu      : {hw.gpu_name or 'none detected'} ({hw.vram_gb} GB VRAM)",
        "--- recommendation ---",
        f"model    : {rec['model_file']} ({rec['tier']})",
        f"gpu layers: {rec['ngl']}  |  ASR model: {rec['asr_model']}",
        f"note     : {rec['note']}",
    ]
    existing = find_gguf(rec["tier"])
    lines.append(f"local model: {existing.name if existing else 'NOT DOWNLOADED'}")
    return "\n".join(lines)
