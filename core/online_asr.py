"""One X-ASR network per service. Each recording has an independent decoder."""

import asyncio
import re
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from threading import Lock

import numpy as np

from core import xasr
from core.paths import APP_DIR, model_dir

_RATE = 16000
_RUNTIME = APP_DIR / "native-runtime"
_lock = Lock()


def available(model=xasr.DEFAULT) -> bool:
    return xasr.ready(model_dir(), model)


def load(model=xasr.DEFAULT):
    root = model_dir()
    if not xasr.ready(root, model, verify=True):
        raise RuntimeError(f"语音模型 {model} 缺少文件或校验失败，请在启动配置中修复。")
    with _lock:
        bundled = sys.platform == "win32" and (APP_DIR / "portable.json").is_file()
        if bundled:
            from core.portable import SHERPA_REVISION, native_files
            native_files(_RUNTIME)
        sys.path.insert(0, str(_RUNTIME))
        try:
            import sherpa_onnx
        finally:
            sys.path.remove(str(_RUNTIME))
        if bundled:
            from pathlib import Path
            binding = sherpa_onnx.lib._sherpa_onnx
            if (binding.git_sha1 != SHERPA_REVISION
                    or not Path(binding.__file__).resolve().is_relative_to(_RUNTIME.resolve())):
                raise RuntimeError("识别组件与便携版不匹配，请用启动配置修复原生运行库。")
        folder = root / model
        recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(folder / "tokens.txt"),
            encoder=str(folder / "encoder.int8.onnx"),
            decoder=str(folder / "decoder.onnx"),
            joiner=str(folder / "joiner.int8.onnx"),
            num_threads=2, enable_endpoint_detection=False,
            decoding_method="greedy_search", provider="cpu",
        )
        # Prime the streaming kernels on a disposable decoder, never on a meeting.
        warmup = recognizer.create_stream()
        warmup.accept_waveform(_RATE, np.zeros(_RATE, np.float32))
        if recognizer.is_ready(warmup):
            recognizer.decode_stream(warmup)
        return recognizer


_END = re.compile(r'[。！？!?]+|\.(?=\s|$|[”’"」』])')
_WORD = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*|\d+(?:[.,]\d+)*")


def clause_end(text):
    """Never commit a partial subword, decimal point or unfinished abbreviation."""
    for hit in _END.finditer(text):
        left = text[:hit.end()]
        if hit[0] == "." and re.search(r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|e\.g|i\.e|etc)|\b[A-Z])\.$", left, re.I):
            continue
        if hit[0] == "." and left[-2:-1].isdigit() and not text[hit.end():]:
            continue
        end = hit.end()
        while end < len(text) and text[end] in '”’"」』':
            end += 1
        return end
    # Bound a continuous unpunctuated monologue without treating commas as stops.
    han = list(re.finditer(r"[一-鿿]", text))
    if len(han) >= 84:
        for pos in range(han[58].start(), han[82].start()):
            if text.startswith(("因此", "接下来", "但是", "随后", "同时", "另外"), pos):
                return pos
        return han[79].start()
    words = list(_WORD.finditer(text))
    if len(words) >= 40:
        for word in words[34:]:
            if text[word.start()-1:word.start()].isspace():
                return word.start()
    return 0


def _clock(seconds: float) -> str:
    minutes, sec = divmod(round(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{sec:02d}"


@dataclass
class _Frame:
    lines: list[dict]

    def to_dict(self) -> dict:
        return {"lines": self.lines.copy(), "buffer_transcription": ""}


def dual_fits(rtf: float) -> bool:
    """Two sequential decodes plus 25% headroom for signal processing and MT."""
    return 0 < rtf <= .375


def recommend(rtf: float, eco_available: bool, *, two_inputs=False):
    """Try larger chunks before combining overlapping voices into one signal."""
    limited = rtf > .70 or (two_inputs and not dual_fits(rtf))
    return (xasr.ECO if limited and eco_available else xasr.DEFAULT, dual_fits(rtf))


def measure(recognizer, profile):
    """Wall time divided by decoded audio time. Do not feed a real session."""
    if not hasattr(recognizer, "create_stream"):
        return 1.0
    step = .48 if profile == xasr.ECO else .16
    stream = recognizer.create_stream()
    wave = np.sin(np.arange(_RATE * 2, dtype=np.float32) * .09) * .1
    stream.accept_waveform(_RATE, wave)
    started = time.perf_counter()
    count = 0
    while recognizer.is_ready(stream) and count < round(1.44 / step):
        recognizer.decode_stream(stream)
        count += 1
    return round((time.perf_counter() - started) / (count * step), 3) if count else 1.0


_INCOMPLETE = re.compile(r"(?:my|your|his|her|its|our|their|the|an?|for|of|to|with|and|or|but)", re.I)


class _Transcript:
    """Own a track's sentence boundaries separately from all other decoders."""

    def __init__(self):
        self.rows = []
        self.offset = self.samples = 0
        self.start = self.changed = 0.0
        self.last = ""
        self.stable = False

    def advance(self, full, pcm):
        self.samples += len(pcm) // 2
        now = self.samples / _RATE
        text = full[self.offset:].strip()
        updates = []
        while text:
            end = clause_end(text)
            if end and not re.search(r"\w", text[:end]):
                text = text[end:].strip()
                self.offset = len(full.rstrip()) - len(text)
                continue
            unchanged = text == self.last
            stable = unchanged and now - self.changed >= .24
            pause = 2.5 if text.endswith(("，", ",", ";", "；", "、", ":", "：")) else 1.15
            # Leave a lone function word editable across a hesitation. Bound the
            # delay so a silent track cannot pin the other track's history.
            if _INCOMPLETE.fullmatch(text):
                pause = 8.0
            if not end and pcm and unchanged and now - self.changed < pause:
                if stable and not self.stable:
                    self.stable = True
                    updates.append((len(self.rows), dict(self.pending, stable=True)))
                break
            done = bool(end or not pcm or unchanged)
            phrase = text[:end].strip() if end else text
            tail = text[end:].strip() if end else ""
            finish = max(self.start + .1, (self.changed if unchanged else now) - .18 - min(.45, len(tail) * .04))
            row = dict(text=phrase, speaker=1, start=_clock(self.start), end=_clock(finish), confirmed=done)
            updates.append((len(self.rows), row))
            if not done:
                self.changed, self.last, self.pending, self.stable = now, text, row, False
                break
            self.rows.append(row)
            self.start, self.last, self.stable = finish, "", False
            self.offset = len(full.rstrip()) - len(tail) if tail else len(full)
            text = tail
        if not self.last:
            self.start = max(self.start, now - 1.5)
        return updates


class OnlineProcessor:
    """A separate decoder stream per session. Backpressure never discards PCM."""

    track_count = 1

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.stream = recognizer.create_stream()
        self.queue = asyncio.Queue(maxsize=24)
        self.failed = False
        self._decoded_text = {}
        self.latency = None

    async def process_audio(self, data: bytes):
        if self.failed:
            raise RuntimeError("流式语音识别已停止，请重新开始收音。")
        await self.queue.put(data)

    async def create_tasks(self):
        return self._frames()

    async def cleanup(self):
        self.failed = True

    def _decode(self, pcm: bytes) -> str:
        return self._decode_one(self.stream, pcm)

    def _decode_one(self, stream, pcm):
        # Final padding flushes the encoder. It must not advance the meeting clock.
        data = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768 if pcm else np.zeros(_RATE, np.float32)
        with _lock:
            stream.accept_waveform(_RATE, data)
            if not pcm:
                stream.input_finished()
            # A 480 ms model receives ~15 PCM packets per decoder step. Asking
            # sherpa for the whole transcript between steps copies the entire
            # meeting repeatedly. Keep advancing the waveform and silence clock.
            advanced = False
            trace = self.latency
            while self.recognizer.is_ready(stream):
                # A polling packet is not a decoder step. Count each native call
                # separately even when several steps drain in the same packet.
                if self.track_count == 1:
                    key = "asr_decode_mono"
                else:
                    key = "asr_decode_system" if stream is self.stream else "asr_decode_mic"
                with trace.span(key) if trace else nullcontext():
                    self.recognizer.decode_stream(stream)
                advanced = True
            lane = id(stream)
            if pcm and not advanced and lane in self._decoded_text:
                return self._decoded_text[lane]
            text = self.recognizer.get_result(stream)
            if advanced:
                self._decoded_text[lane] = text
            return text

    async def _frames(self):
        tracks = [_Transcript() for _ in range(self.track_count)]
        order = {}
        rows = []
        try:
            while True:
                pcm = await self.queue.get()
                chunks = (pcm,) if self.track_count == 1 else pcm
                trace = self.latency
                # Stereo lanes share a clock. An empty EOS packet still runs a
                # final decode, but the recognizer's padding is not meeting audio.
                samples = len(chunks[0]) // 2
                if trace and samples:
                    trace.add_audio("dequeued", samples)
                with trace.span("asr_thread") if trace else nullcontext():
                    output = await asyncio.to_thread(self._decode, pcm)
                if trace and samples:
                    trace.add_audio("decoded", samples)
                results = (output,) if self.track_count == 1 else output
                changed = False
                for lane, (track, full, data) in enumerate(zip(tracks, results, chunks, strict=True)):
                    for index, row in track.advance(full, data):
                        if self.track_count == 2:
                            row = dict(row, track=("system", "mic")[lane], speaker=8 if lane else 1)
                        # Keep first-appearance order. A late local correction never
                        # moves an already visible remote row to a different index.
                        pos = order.setdefault((lane, index), len(rows))
                        if pos == len(rows):
                            rows.append(row)
                        else:
                            rows[pos] = row
                        changed = True
                if changed:
                    yield _Frame(rows.copy())
                if not any(chunks):
                    return
        finally:
            await self.cleanup()
            while not self.queue.empty():
                self.queue.get_nowait()


class DualProcessor(OnlineProcessor):
    """Share weights, but never PCM, decoder state, punctuation or sentence clocks."""
    track_count = 2

    def __init__(self, recognizer):
        super().__init__(recognizer)
        self.mic_stream = recognizer.create_stream()

    def _decode(self, pair):
        return (self._decode_one(self.stream, pair[0]), self._decode_one(self.mic_stream, pair[1]))
