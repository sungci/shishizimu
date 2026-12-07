#!/usr/bin/env bash
# Cross-platform bootstrap (macOS / Linux). Windows users use bootstrap.py / 01_setup.bat.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "[error] python3 not found. Install Python 3.11-3.13 first." >&2
    exit 1
fi

echo "=== Hy MT3 bootstrap (macOS/Linux) ==="
exec "$PYTHON" bootstrap.py "$@"
