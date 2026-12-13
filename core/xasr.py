"""X-ASR artefact contract, shared by the installer, launcher and recognition process."""

import hashlib
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
import urllib.request

DEFAULT = "x-asr-160"
ECO = "x-asr-480"
MODELS = (DEFAULT, ECO)
FILES = {
    "encoder.int8.onnx": 155278641,
    "decoder.onnx": 11309084,
    "joiner.int8.onnx": 2581422,
    "tokens.txt": 58806,
}
_ARCHIVES = {
    DEFAULT: "8a6fca056e1a342546edd78be4d50274e2c01898e7b8ae8fc336f6410319c399",
    ECO: "fa5f63d618e5a01526e275a358bb7772e403f84808a4769fba52cffd8160bf74",
}
_ENCODERS = {
    DEFAULT: "68633dced8b8891be5b9309496cd939bbeba9188f1c1774957196f11a491aa25",
    ECO: "908596dcc137a73b95be908ca55e88caa1b3dbbe8027c171615f4b0609c5eb1e",
}
_COMMON = {
    "decoder.onnx": "a1cbc9eac2d5e3fb6617a218c67ad6daaa7f4e0fd225f08b2c22ab0413c8c257",
    "joiner.int8.onnx": "aedb7fa697b2ab43f20499826fff7c997eea7d67db77be97769aeeeb726e63b3",
    "tokens.txt": "b818a60878b9aae978cbb8ad594acbd403d76d1af2e31ef4197c84e2dbdba27c",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ready(root: Path, model: str, *, verify=False) -> bool:
    if model not in MODELS:
        return False
    try:
        for name, size in FILES.items():
            p = root / model / name
            if not p.is_file() or p.stat().st_size != size:
                return False
            if verify and digest(p) != _COMMON.get(name, _ENCODERS[model]):
                return False
    except OSError:
        return False
    return True


def ensure(root: Path, model: str, log=print) -> Path:
    if model not in MODELS:
        raise ValueError("请选择 X-ASR 160 ms 或 480 ms。")
    dest = root / model
    if ready(root, model, verify=True):
        return dest
    root.mkdir(parents=True, exist_ok=True)
    ms = model.rsplit("-", 1)[1]
    archive = f"sherpa-onnx-x-asr-{ms}ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2"
    url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/" + archive
    log(f"正在下载 X-ASR 中英识别 {ms} ms（约 134 MB）")
    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / archive
        with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as out:
            shutil.copyfileobj(response, out, 1024 * 1024)
        if digest(path) != _ARCHIVES[model]:
            raise ValueError("X-ASR 压缩包校验失败，未安装。")
        stage = Path(tmp) / model
        stage.mkdir()
        with tarfile.open(path, "r|bz2") as data:
            for member in data:
                name = Path(member.name).name
                if member.isfile() and FILES.get(name) == member.size:
                    with data.extractfile(member) as src, (stage / name).open("xb") as out:
                        shutil.copyfileobj(src, out, 1024 * 1024)
        if not ready(Path(tmp), model, verify=True):
            raise ValueError("X-ASR 模型校验失败，未安装。")
        dest.mkdir(exist_ok=True)
        for name in FILES:
            (stage / name).replace(dest / name)
    return dest
