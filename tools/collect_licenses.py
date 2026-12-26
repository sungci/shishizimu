"""Bundle local Windows interpreter and PyInstaller notices without network access."""
from __future__ import annotations

import argparse
from importlib.metadata import distribution
from pathlib import Path
import sys


def collect_licenses(output: Path) -> Path:
    """Use the same Python environment that builds the one-file launcher."""
    base = Path(sys.base_prefix)
    # The Windows CPython distribution includes its Tcl/Tk notices, licenses for
    # statically linked components and conditions on Microsoft runtime DLLs.
    interpreter = (base / "LICENSE.txt").read_text(encoding="utf-8-sig")
    installer = distribution("PyInstaller")
    copies = [item for item in installer.files or ()
              if item.name == "COPYING.txt" and any(p.endswith(".dist-info") for p in item.parts)]
    if len(copies) != 1:
        raise RuntimeError("Cannot identify PyInstaller's COPYING.txt in package metadata")
    terms = copies[0].read_text(encoding="utf-8-sig")
    if not interpreter.strip() or "Bootloader Exception" not in terms:
        raise RuntimeError("Missing Python license or PyInstaller bootloader exception")

    sections = [
        ("CPython " + sys.version.split()[0], interpreter),
        ("PyInstaller " + installer.version, terms),
    ]
    # Some Windows Python builds supply the Tk notice as a separate resource.
    for path in sorted((base / "tcl").glob("*/license.terms")):
        notice = path.read_text(encoding="utf-8-sig")
        if notice.strip() and notice.strip() not in interpreter:
            sections.append((path.parent.name, notice))
    content = "".join(f"=== {title} ===\n\n{body}\n\n" for title, body in sections)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8", newline="\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    collect_licenses(parser.parse_args().output)
