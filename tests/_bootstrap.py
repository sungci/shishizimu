"""测试公共引导：确保从任意工作目录运行都能 import 项目根模块。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def complete_hf_snapshot(snap):
    """Point the synthetic offline cache at one revision with local metadata."""
    refs = snap.parent.parent / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(snap.name, encoding="utf-8")
    for name in ("config.json", "tokenizer.json"):
        (snap / name).write_bytes(b"{}")
