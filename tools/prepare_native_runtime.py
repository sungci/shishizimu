"""Rebuild the pinned sherpa-onnx payload from four Windows x64 CI ZIPs.

Download wheel-windows-2022-3.11.zip through wheel-windows-2022-3.14.zip
from https://github.com/k2-fsa/sherpa-onnx/actions/runs/51717132297.
Run from the project root in the Windows packaging environment:

    python -m tools.prepare_native_runtime <archive-directory> build/native-runtime
    python build_exe.py --native-runtime build/native-runtime

A complete offline release also carries a verified native-runtime directory.
No pip installation or network operation is performed by this script.
"""
import argparse
import base64
import csv
import hashlib
from importlib import metadata
import io
import json
from pathlib import Path
import stat
import zipfile

from build_offline import NATIVE_LICENSES, release_native_files
from core.portable import NATIVE_MANIFEST_SHA256, ORT_VERSION, SHERPA_REVISION

# ABI, GitHub Actions artifact ID, archive size and digest. Order is part of
# the release's pinned checksums.json, including CRLF line endings.
ARTIFACTS = (
    ("312", 17828335995, 55308317, "9c3b512fe29dc1cbf875433c5caf15fb2f32e443fc43cb190bb39715ea0dc0f0"),
    ("311", 17827649520, 55302788, "b4a3d54cf9d33754878ff8653a208deacf4875761197e89de11bf05632fdbeca"),
    ("313", 17826999188, 55309518, "f5e42273b009d1181594e3f5ac5ab050f3bd79b3b84b880277b594fc4e720b37"),
    ("314", 17826379243, 57064480, "711b06f8258738c4c05c2e76314c2145729a46804c444950e6663a347a9eb6b9"),
)
NOTICE = (
    "sherpa-onnx 2.0.4 (Apache-2.0) with #4580, git 2fc80d5496508485582ea1d2f3595c4e6b0f6afe\r\n"
    "Official Windows x64 build https://github.com/k2-fsa/sherpa-onnx/actions/runs/51717132297\r\n"
    "Microsoft ONNX Runtime 1.32.0 (MIT) https://github.com/microsoft/onnxruntime\r\n"
    "See the included license and third-party notices.\r\n"
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def wheel_entries(source, abi, expected_size, expected_hash):
    path = source / f"wheel-windows-2022-3.{abi[1:]}.zip"
    if not path.exists():
        path = source / f"sherpa-win-{abi}-{SHERPA_REVISION}.zip"
    if path.stat().st_size != expected_size:
        raise ValueError(f"Wrong artifact size: {path}")
    blob = path.read_bytes()
    if digest(blob) != expected_hash:
        raise ValueError(f"Wrong artifact hash: {path}")
    name = f"sherpa_onnx-2.0.4-cp{abi}-cp{abi}-win_amd64.whl"
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        if archive.namelist() != [name]:
            raise ValueError(f"Unexpected wheel in {path}")
        wheel = archive.read(name)
    with zipfile.ZipFile(io.BytesIO(wheel)) as wh:
        record = "sherpa_onnx-2.0.4.dist-info/RECORD"
        seen = set()
        for name, checksum, size in csv.reader(io.StringIO(wh.read(record).decode())):
            if name in seen or stat.S_ISLNK(wh.getinfo(name).external_attr >> 16):
                raise ValueError(f"Invalid wheel entry: {name}")
            seen.add(name)
            if name == record:
                continue
            data = wh.read(name)
            encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            if len(data) != int(size) or checksum != "sha256=" + encoded:
                raise ValueError(f"RECORD verification failed: {name}")
            yield name, data
        if len(seen) != len(wh.namelist()):
            raise ValueError(f"Incomplete RECORD in {path}")


def prepare(source: Path, target: Path):
    if target.exists():
        raise FileExistsError(target)
    files = {}
    for abi, _, size, sha in sorted(ARTIFACTS, reverse=True):
        for name, data in wheel_entries(source, abi, size, sha):
            if name.endswith("/LICENSE") and abi == "314":
                files["LICENSE-sherpa-onnx.txt"] = data
            if not name.startswith("sherpa_onnx/"):
                continue
            if name == f"sherpa_onnx/lib/_sherpa_onnx.cp{abi}-win_amd64.pyd":
                files[name] = data
            elif name.endswith(".py") or (name.startswith("sherpa_onnx/lib/onnxruntime") and name.endswith(".dll")):
                if files.setdefault(name, data) != data:
                    raise ValueError(f"Inconsistent shared file: {name}")
    doc = dict(git=SHERPA_REVISION, ort=ORT_VERSION, wheels=ARTIFACTS,
               files={name: digest(data) for name, data in files.items()})
    manifest = json.dumps(doc, indent=2).replace("\n", "\r\n").encode()
    if digest(manifest) != NATIVE_MANIFEST_SHA256:
        raise ValueError("Native payload differs from the tested release")
    files["checksums.json"] = manifest
    dist = metadata.distribution("onnxruntime")
    if dist.version != ORT_VERSION:
        raise ValueError(f"Builder needs onnxruntime=={ORT_VERSION}")
    files["NOTICE.txt"] = NOTICE.encode()
    for src, dst in [("LICENSE", "LICENSE.txt"), ("ThirdPartyNotices.txt", "ThirdPartyNotices.txt")]:
        files["ONNX-Runtime-" + dst] = dist.locate_file("onnxruntime/" + src).read_bytes()
    for name, checksum in NATIVE_LICENSES.items():
        if digest(files[name]) != checksum:
            raise ValueError(f"License mismatch: {name}")
    target.mkdir(parents=True)
    for name, data in files.items():
        path = target / name
        if not path.resolve().is_relative_to(target.resolve()):
            raise ValueError(f"Invalid destination: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
    print("Verified", len(release_native_files(target)), "files in", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archives, args.output)
