"""Build disposable, relocatable startup caches with the *target* bundled Python.

Run from a portable installation with runtime/python.exe -B -X utf8 core/precompile.py.
This script does not start the application, initialize audio or load a model.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
import py_compile
import sys


def startup_sources(root: Path) -> set[Path]:
    """Discover dependencies in this build instead of compiling the whole Python SDK."""
    # Avoid importing the server (reads the live journal) or SoundCard (initializes COM).
    for name in ("argparse", "asyncio", "concurrent.futures.thread", "urllib.request",
                 "fastapi", "httpx", "httpcore", "uvicorn", "numpy", "scipy.signal",
                 "onnxruntime", "websockets", "cffi", "pycparser"):
        importlib.import_module(name)

    lib = root / "runtime/Lib"
    paths = set((root / "core").glob("*.py"))
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name and name.endswith(".py"):
            path = Path(name)
            if path.is_relative_to(lib) and path.is_file():
                paths.add(path)
    # Protocol implementations and audio backends are imported lazily.
    site = lib / "site-packages"
    for package in ("uvicorn", "websockets", "cffi", "pycparser"):
        paths.update((site / package).rglob("*.py"))
    for name in ("__init__.py", "mediafoundation.py"):
        file = site / "soundcard" / name
        if file.is_file():
            paths.add(file)
    return paths


def compile_sources(root: Path, sources) -> list[str]:
    files = []
    for path in sorted(sources):
        cache = Path(importlib.util.cache_from_source(str(path), optimization=""))
        # Never write through a cache directory redirected outside this installation.
        if (not path.is_relative_to(root / "runtime/Lib") and not path.is_relative_to(root / "core")
                or path.suffix != ".py" or path.resolve() != path or cache.resolve() != cache):
            raise ValueError("Unexpected startup source or redirected cache directory")
        # ZIP extraction and filesystem moves can change mtimes. A checked source
        # hash survives both and rejects even same-size, same-timestamp edits.
        py_compile.compile(str(path), cfile=str(cache), dfile=path.relative_to(root).as_posix(),
                           doraise=True, optimize=0,
                           invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
        files.append(cache.relative_to(root).as_posix())
    return files


def main():
    root = Path(__file__).resolve().parents[1]
    if (Path(sys.executable).resolve().parent != root / "runtime" or sys.pycache_prefix
            or not sys.dont_write_bytecode):
        raise SystemExit("Run with the bundled runtime/python.exe -B")
    files = compile_sources(root, startup_sources(root))
    print(json.dumps(files if "--list" in sys.argv else
                     {"count": len(files), "tag": sys.implementation.cache_tag}))


if __name__ == "__main__":
    main()
