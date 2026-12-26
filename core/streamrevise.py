"""Identity of the validated Windows portable StreamRevise Q4_K_M release."""
import hashlib
from pathlib import Path

MODEL_REPO = "febilly/Hy-MT3-1.8B-StreamRevise-GGUF"
MODEL_REVISION = "9595d855734410036d8ad96f0b7dce18cd5746b4"
MODEL_FILE = "Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf"
MODEL_SIZE = 1_133_080_672
MODEL_SHA256 = "857a2c94c3026d19f4e207863182ccddc8cc5a8adabaee8ecca351b1a8947597"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_FILE}"


def is_streamrevise(path: str | Path | None) -> bool:
    """Identify the supported filename. Verify the bytes separately before use."""
    return bool(path) and Path(path).name.casefold() == MODEL_FILE.casefold()


def verify_model(path: str | Path) -> bool:
    """Accept only the pinned bytes, including when checking a staged download."""
    path = Path(path)
    try:
        if not path.is_file() or path.stat().st_size != MODEL_SIZE:
            return False
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == MODEL_SHA256
    except OSError:
        return False
