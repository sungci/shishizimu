"""Optional, CPU-only Paraformer input for the same journal and translation pipeline."""

import asyncio
import sys
from dataclasses import dataclass
from importlib.machinery import EXTENSION_SUFFIXES
from threading import Lock

import numpy as np

from core.paths import APP_DIR, model_dir

_RATE = 16000
_RUNTIME = APP_DIR / "native-runtime"
_FILES = ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx")
_lock = Lock()


def available() -> bool:
    folder = model_dir() / "paraformer-zh-en"
    lib = _RUNTIME / "sherpa_onnx" / "lib"
    return (all((folder / name).is_file() for name in _FILES)
            and any((lib / ("_sherpa_onnx" + suffix)).is_file() for suffix in EXTENSION_SUFFIXES))


def load():
    """Import only when requested. Never install or fetch anything at startup."""
    if not available():
        raise RuntimeError("当前目录缺少与本机 Python 匹配的流式识别组件。")
    with _lock:
        sys.path.insert(0, str(_RUNTIME))
        try:
            import sherpa_onnx
        finally:
            sys.path.remove(str(_RUNTIME))
        tokens, encoder, decoder = (str(model_dir() / "paraformer-zh-en" / key) for key in _FILES)
        return sherpa_onnx.OnlineRecognizer.from_paraformer(
            tokens=tokens, encoder=encoder, decoder=decoder, num_threads=2,
            enable_endpoint_detection=False, provider="cpu",
        )


def _clock(seconds: float) -> str:
    minutes, sec = divmod(round(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{sec:02d}"


@dataclass
class _Frame:
    lines: list[dict]

    def to_dict(self) -> dict:
        return {"lines": self.lines.copy(), "buffer_transcription": ""}


class OnlineProcessor:
    """A separate decoder stream per session. Backpressure never discards PCM."""

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.stream = recognizer.create_stream()
        self.queue = asyncio.Queue(maxsize=24)
        self.failed = False

    async def process_audio(self, data: bytes):
        if self.failed:
            raise RuntimeError("流式语音识别已停止，请重新开始收音。")
        await self.queue.put(data)

    async def create_tasks(self):
        return self._frames()

    async def cleanup(self):
        self.failed = True

    def _decode(self, pcm: bytes) -> str:
        # Final padding flushes the encoder. It must not advance the meeting clock.
        data = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768 if pcm else np.zeros(_RATE, np.float32)
        with _lock:
            self.stream.accept_waveform(_RATE, data)
            if not pcm:
                self.stream.input_finished()
            while self.recognizer.is_ready(self.stream):
                self.recognizer.decode_stream(self.stream)
            return self.recognizer.get_result(self.stream)

    async def _frames(self):
        history = []
        offset = samples = 0
        changed = start = 0.0
        last = ""
        try:
            while True:
                pcm = await self.queue.get()
                samples += len(pcm) // 2
                now = samples / _RATE
                full = await asyncio.to_thread(self._decode, pcm)
                text = full[offset:].strip()
                if text != last:
                    changed, last = now, text
                    if text:
                        row = dict(text=text, speaker=1, start=_clock(start), end=_clock(max(start + .2, now - .25)))
                        yield _Frame([*history, row])
                if not pcm:
                    return
                if last and (now - changed >= 1.35 or (len(last) > 130 and now - changed >= .70)):
                    # Keep the network's acoustic state across a pause. Restarting it here
                    # loses uncommitted audio at the beginning of the next sentence.
                    history.append(row)
                    history.append(dict(speaker=-2, text="", start=_clock(changed), end=_clock(now)))
                    start, offset, last = now - .4, len(full), ""
                    yield _Frame(history.copy())
                elif not last:
                    start = max(start, now - 1.5)
        finally:
            self.failed = True
            # A transport blocked on a full queue must observe decoder failure.
            while not self.queue.empty():
                self.queue.get_nowait()
