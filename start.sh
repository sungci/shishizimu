#!/usr/bin/env bash
# Cross-platform launcher (macOS / Linux). Windows users use start.py or *.bat.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "[error] python3 not found. Install Python 3.11-3.13 first." >&2
    exit 1
fi

echo "=== Hy MT3 realtime subtitle (macOS/Linux) ==="
exec "$PYTHON" start.py "$@"
