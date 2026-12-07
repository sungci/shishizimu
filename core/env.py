"""Zero-dependency .env loader (no python-dotenv required).

Existing environment variables always win over file values.
"""
import os
from pathlib import Path

from .paths import APP_DIR

ENV_FILE = APP_DIR / ".env"


def load_env(path: Path | None = None) -> int:
    """Parse KEY=VALUE lines into os.environ. Returns number of keys loaded."""
    p = path or ENV_FILE
    if not p.exists():
        return 0
    loaded = 0
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if not val:            # empty value = no override
            continue
        if key in os.environ:  # real env wins: do not count as loaded
            continue
        os.environ[key] = val
        loaded += 1
    return loaded
