"""Shared offline ASR requirements. Only the ASR process probes inference libraries."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

from .paths import hf_model_cached

# 内置 whisper 官方模型的 SHA256（取自 whisperlivekit 0.2.19
# whisperlivekit/whisper/__init__.py::_MODELS 的 URL 倒数第二段）。
# SimulStreaming 需要内置 whisper 的 <size>.pt，启用快速编码器时还需 HF 模型。
# 与 WLK 的 _download() 使用同一 SHA256，防止把损坏的 .pt 判为已缓存。
WHISPER_MODEL_SHA256: dict[str, str] = {
    "tiny.en": "d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03",
    "tiny": "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9",
    "base.en": "25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead",
    "base": "ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e",
    "small.en": "f953ad0fd29cacd07d5a9eda5624af0f6bcf2258be67c92b79389873d91e0872",
    "small": "9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794",
    "medium.en": "d7440d1dc186f76616474e0ff0b3b6b879abc9d1a4926b7adfa41db2d497ab4f",
    "medium": "345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1",
    "large-v1": "e4b87e7e0bf463eb8e6956e646f1e277e901512310def2c24bf0e11bd3c28e9a",
    "large-v2": "81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524",
    "large-v3": "e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb",
    "large": "e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb",
    "large-v3-turbo": "aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a",
    "turbo": "aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a",
}


def default_whisper_cache_dir() -> Path:
    """返回内置 whisper 的 .pt 模型缓存目录（与 WLK load_model 默认逻辑一致）。

    WLK 的 load_model(download_root=None) 内部使用：
        os.path.join(os.getenv("XDG_CACHE_HOME", "~/.cache"), "whisper")
    当前 WLK_DESIRED_CONFIG 未设置 model_cache_dir，故 download_root 为 None，
    实际目录就是这里的结果。检测函数必须与之一致，否则会检测错目录。

    尊重 XDG_CACHE_HOME，未设置时回退 ~/.cache/whisper（零第三方依赖）。
    """
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "whisper"


def sha256_matches(path: Path, expected_sha256: str) -> bool:
    """流式校验文件 SHA256：匹配返回 True，缺文件/损坏/读取异常均返回 False。

    纯函数、只用标准库；分块读取避免一次性把 461MB 模型载入内存。
    expected_sha256 为空时视为校验失败，防止误判。
    """
    if not expected_sha256:
        return False
    try:
        if not path.is_file():
            return False
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return False
    return digest.hexdigest().lower() == expected_sha256.strip().lower()


def pt_cached(size: str) -> bool:
    return sha256_matches(default_whisper_cache_dir() / f"{size}.pt",
                          WHISPER_MODEL_SHA256.get(size, ""))


def models_ready(size: str, policy: str = "auto") -> bool:
    """Auto can use either format. Never import torch in the supervisor."""
    policy = policy.strip().lower()
    if policy == "simulstreaming":
        return pt_cached(size)
    return hf_model_cached(size) or (policy != "localagreement" and pt_cached(size))


@dataclass(frozen=True)
class AsrRuntime:
    policy: str
    backend: str
    device: str

    @property
    def disable_fast_encoder(self) -> bool:
        return self.backend == "whisper"


def select_runtime(policy: str, *, hf: bool, pt: bool, ct2_cuda: bool,
                   torch_cuda: bool) -> AsrRuntime:
    """WLK 0.2.19 needs torch CUDA to consume CT2 CUDA encoder output.

    LocalAgreement uses just the HF model on either device. SimulStreaming
    requires a .pt file and can run without the optional faster encoder.
    """
    if policy == "simulstreaming" or (policy != "localagreement" and pt and (
            not hf or (ct2_cuda and torch_cuda))):
        fast = hf and ct2_cuda and torch_cuda
        return AsrRuntime("simulstreaming", "faster-whisper" if fast else "whisper",
                          "cuda" if torch_cuda else "cpu")
    return AsrRuntime("localagreement", "faster-whisper", "cuda" if ct2_cuda else "cpu")


def detect_runtime(size: str, device: str, policy: str, *, cublas: bool) -> AsrRuntime:
    ct2_cuda = torch_cuda = False
    if device != "cpu" and cublas:
        try:
            import ctranslate2
            ct2_cuda = ctranslate2.get_cuda_device_count() > 0
        except (ImportError, OSError, RuntimeError):
            pass
        if policy != "localagreement":
            try:
                import torch
                torch_cuda = bool(torch.cuda.is_available())
            except (ImportError, OSError, RuntimeError):
                pass
    hf = hf_model_cached(size)
    # Skip the large .pt hash when auto will use the HF-only path anyway.
    check_pt = policy != "localagreement" and (not hf or (ct2_cuda and torch_cuda))
    return select_runtime(policy, hf=hf, pt=check_pt and pt_cached(size),
                          ct2_cuda=ct2_cuda, torch_cuda=torch_cuda)
