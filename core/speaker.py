"""轻量离线说话人分辨（Diarization）：优先轻量声纹 ONNX 模型，缺失时自动降级纯声学特征聚类。

设计目标：
1. 声纹只依赖 numpy 和 onnxruntime，无需单独的语音识别引擎。
2. 自动降级组合：
   - 方案 B（优先）：检测到 models/speaker-campplus.onnx 时，用 onnxruntime CPU 提取 192 维双语声纹。
   - 方案 A（兜底）：离线或未下载 ONNX 模型时，自动无感退化为本地声学频谱+基频特征聚类，绝不阻塞启动。
3. 稳定抗抖动：对已定稿的语音段按 (start, 文本前缀) 锁定说话人 ID，同一段后续刷新不来回跳变。
"""
from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
SPEAKER_MODEL_FILENAME = "speaker-campplus.onnx"


def find_speaker_onnx_path() -> Path | None:
    """按应用目录 / 便携目录 / MODELS_DIR 查找 speaker-campplus.onnx。"""
    from .paths import APP_DIR, model_dir

    candidates: list[Path] = [
        model_dir() / SPEAKER_MODEL_FILENAME,
        APP_DIR / "models" / SPEAKER_MODEL_FILENAME,
    ]
    env_path = (os.getenv("SPEAKER_MODEL_PATH") or "").strip()
    if env_path:
        candidates.insert(0, Path(env_path).expanduser())
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 1024 * 1024:
                return cand
        except OSError:
            continue
    return None


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-8:
        return v
    return (v / norm).astype(np.float32)


def extract_kaldi_fbank(wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Kaldi-style log Mel energies, 25 ms Povey window, 10 ms stride, no dither."""
    width, hop = sample_rate // 40, sample_rate // 100
    x = np.asarray(wav, dtype=np.float32)
    if x.size < width:
        x = np.pad(x, (0, width - x.size))
    frames = np.lib.stride_tricks.sliding_window_view(x, width)[::hop].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    frames *= np.hanning(width) ** .85
    size = 1 << (width - 1).bit_length()
    power = np.abs(np.fft.rfft(frames, n=size)) ** 2
    frequencies = np.log1p(np.fft.rfftfreq(size, 1 / sample_rate) / 700)
    mel = np.linspace(np.log1p(20 / 700), frequencies[-1], 82)
    step = mel[1] - mel[0]
    filters = np.maximum(0, 1 - np.abs(mel[1:-1, None] - frequencies) / step)
    fb = np.log(np.maximum(power @ filters.T.astype(np.float32), np.finfo(np.float32).eps))
    return (fb - fb.mean(axis=0, keepdims=True)).astype(np.float32)


class OnnxSpeakerEmbedder:
    """方案 B：基于 3D-Speaker CAMP++ ONNX 的轻量说话人声纹提取器。"""

    def __init__(self, model_path: str | Path, *, num_threads: int | None = None) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]

        opts = ort.SessionOptions()
        cpu_cnt = os.cpu_count() or 4
        opts.intra_op_num_threads = num_threads if num_threads is not None else min(2, max(1, cpu_cnt))
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.inter_op_num_threads = 1
        self.model_path = Path(model_path)
        self._sess = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._sess.get_inputs()[0].name

    def embed(self, wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray | None:
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        if arr.size < int(0.6 * sample_rate):
            return None
        rms = float(np.sqrt(np.mean(arr * arr)))
        if rms < 0.004:
            return None
        # 限制单段声纹推理窗口在最长 4.5s 内，保证单次推理稳定在 ~20-35ms
        max_samples = int(4.5 * sample_rate)
        if arr.size > max_samples:
            mid = arr.size // 2
            half = max_samples // 2
            arr = arr[mid - half : mid - half + max_samples]
        feats = extract_kaldi_fbank(arr, sample_rate=sample_rate)
        if feats.shape[0] < 16:
            return None
        out = self._sess.run(None, {self._input_name: feats[None, :, :]})[0][0]
        return _l2_normalize(out)


class AcousticSpeakerEmbedder:
    """方案 A：零模型依赖纯声学特征（频谱均值/方差 + 基频 + 谱质心）提取器。"""

    def embed(self, wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray | None:
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        if arr.size < int(0.6 * sample_rate):
            return None
        rms = float(np.sqrt(np.mean(arr * arr)))
        if rms < 0.004:
            return None
        max_samples = int(4.5 * sample_rate)
        if arr.size > max_samples:
            arr = arr[:max_samples]

        # 80-bin 频谱压缩成 20 个频带均值 + 20 个频带标准差 + 相对共振峰/基频特征
        fb = extract_kaldi_fbank(arr, sample_rate=sample_rate)
        # 还原全局偏移前做局部统计，改用无减均值原始对数能量做带间比值更稳
        win_len = 400
        hop_len = 160
        if arr.size < win_len:
            return None
        num_frames = 1 + (arr.size - win_len) // hop_len
        idx = np.arange(win_len)[None, :] + (np.arange(num_frames)[:, None] * hop_len)
        frames = arr[idx] * np.hanning(win_len)[None, :]
        mag = np.abs(np.fft.rfft(frames, n=512, axis=1)).astype(np.float32) + 1e-6
        frame_e = np.mean(mag * mag, axis=1)
        active = mag[frame_e > np.percentile(frame_e, 25)]
        if active.shape[0] < 4:
            active = mag

        log_spec = np.log(active[:, 1:241])  # ~0-7500Hz
        bands = np.array_split(log_spec, 20, axis=1)
        b_mean = np.array([b.mean() for b in bands], dtype=np.float32)
        b_mean = b_mean - b_mean.mean()
        b_std = np.array([b.std() for b in bands], dtype=np.float32)

        # 基于频谱包络的低/中/高比及过零率/基频近似
        freqs = np.fft.rfftfreq(512, d=1.0 / sample_rate)[1:241]
        weights = active[:, 1:241]
        centroid = float(np.mean(np.sum(weights * freqs[None, :], axis=1) / np.sum(weights, axis=1)))
        centroid_feat = np.array([centroid / 2000.0], dtype=np.float32)

        # 自相关估测主基频 (75Hz ~ 380Hz)
        min_lag = int(sample_rate / 380)
        max_lag = int(sample_rate / 75)
        f0_vals: list[float] = []
        step_frames = frames[::3]
        for fr in step_frames[:40]:
            if float(np.sqrt(np.mean(fr * fr))) < 0.008:
                continue
            ac = np.correlate(fr, fr, mode="full")[len(fr) - 1 :]
            if ac[0] <= 1e-8:
                continue
            seg = ac[min_lag : min(max_lag, len(ac))]
            if seg.size == 0:
                continue
            peak = int(np.argmax(seg))
            if seg[peak] > 0.35 * ac[0]:
                f0_vals.append(float(sample_rate / (min_lag + peak)))
        f0_mean = float(np.median(f0_vals)) if f0_vals else 160.0
        f0_feat = np.array([f0_mean / 160.0, (f0_mean - 160.0) / 80.0], dtype=np.float32)

        vec = np.concatenate([b_mean * 1.4, b_std * 0.5, centroid_feat * 1.6, f0_feat * 2.0, fb.std(axis=0)[:16] * 0.3])
        return _l2_normalize(vec)


class PcmTimelineRing:
    """按流式接收的 16kHz PCM 时间线缓存最近 N 秒音频，用于按句子时间戳回溯声纹。"""

    def __init__(self, sample_rate: int = SAMPLE_RATE, max_seconds: float = 240.0) -> None:
        self.sample_rate = sample_rate
        self.max_samples = int(max_seconds * sample_rate)
        self._chunks: deque[np.ndarray] = deque()
        self._buffered_samples = 0
        self.total_samples = 0

    def append_pcm16_bytes(self, pcm_bytes: bytes) -> None:
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable <= 0:
            return
        arr = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        self.append_float(arr)

    def append_float(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        self._chunks.append(arr)
        self._buffered_samples += arr.size
        self.total_samples += arr.size
        while self._buffered_samples > self.max_samples and self._chunks:
            head = self._chunks[0]
            if self._buffered_samples - head.size >= self.max_samples:
                self._chunks.popleft()
                self._buffered_samples -= head.size
            else:
                break

    def slice_seconds(self, start_sec: float, end_sec: float) -> np.ndarray | None:
        if not self._chunks or end_sec <= start_sec:
            return None
        s_idx = max(0, int(round(start_sec * self.sample_rate)))
        e_idx = max(s_idx, int(round(end_sec * self.sample_rate)))
        base_idx = self.total_samples - self._buffered_samples
        rel_s = max(0, s_idx - base_idx)
        rel_e = max(0, e_idx - base_idx)
        if rel_e <= rel_s:
            return None
        # 仅拼接与目标窗口相交的块，避免每帧拼接整段缓冲区
        parts: list[np.ndarray] = []
        cursor = 0
        for chunk in self._chunks:
            c_end = cursor + chunk.size
            if c_end <= rel_s:
                cursor = c_end
                continue
            if cursor >= rel_e:
                break
            take_s = max(0, rel_s - cursor)
            take_e = min(chunk.size, rel_e - cursor)
            if take_e > take_s:
                parts.append(chunk[take_s:take_e])
            cursor = c_end
        if not parts:
            return None
        return np.concatenate(parts) if len(parts) > 1 else parts[0]


def _parse_ts(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if not s:
        return None
    parts = s.split(":")
    try:
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        return None
    return None


class SpeakerDiarizer:
    """自动降级组合说话人聚类器（方案 B ONNX 声纹 -> 方案 A 声学特征）。"""

    def __init__(
        self,
        *,
        onnx_path: str | Path | None = None,
        max_speakers: int = 8,
        enable: bool = True,
    ) -> None:
        self.enabled = bool(enable)
        self.max_speakers = max(1, int(max_speakers))
        self.ring = PcmTimelineRing()
        self.mode = "disabled"
        self._embedder: OnnxSpeakerEmbedder | AcousticSpeakerEmbedder | None = None
        self._match_threshold = 0.54
        self._switch_margin = 0.08
        self._ema_alpha = 0.16

        if self.enabled:
            resolved = Path(onnx_path) if onnx_path else find_speaker_onnx_path()
            if resolved and resolved.is_file():
                try:
                    self._embedder = OnnxSpeakerEmbedder(resolved)
                    self.mode = "onnx-campplus"
                    self._match_threshold = 0.54
                    self._switch_margin = 0.08
                except Exception:
                    self._embedder = None
            if self._embedder is None:
                self._embedder = AcousticSpeakerEmbedder()
                self.mode = "acoustic-fallback"
                self._match_threshold = 0.935
                self._switch_margin = 0.025

        self._centroids: list[np.ndarray] = []
        self._counts: list[int] = []
        self._assigned: dict[str, int] = {}
        self._text_speakers: dict[str, int] = {}
        self._last_speaker: int = 1

    def resume_after(self, speaker: int) -> None:
        """Restore the prior speaker when the caller skips a finalized prefix."""
        self._last_speaker = speaker

    def feed_pcm16_bytes(self, pcm_bytes: bytes) -> None:
        if self.enabled:
            self.ring.append_pcm16_bytes(pcm_bytes)

    def _classify_embedding(self, emb: np.ndarray, *, prev_speaker: int | None = None) -> int:
        if not self._centroids:
            self._centroids.append(emb)
            self._counts.append(1)
            return 1

        sims = [float(np.dot(emb, c)) for c in self._centroids]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]

        # 迟滞防抖：若和当前上下文刚讲完的说话人接近，要求更明显差异才换人
        if prev_speaker is not None and 1 <= prev_speaker <= len(sims):
            prev_sim = sims[prev_speaker - 1]
            if best_idx + 1 != prev_speaker and (best_sim - prev_sim) < self._switch_margin and prev_sim >= (self._match_threshold - 0.05):
                best_idx = prev_speaker - 1
                best_sim = prev_sim

        if best_sim >= self._match_threshold or len(self._centroids) >= self.max_speakers:
            spk_id = best_idx + 1
            alpha = max(self._ema_alpha, 1.0 / (self._counts[best_idx] + 2))
            updated = (1.0 - alpha) * self._centroids[best_idx] + alpha * emb
            self._centroids[best_idx] = _l2_normalize(updated)
            self._counts[best_idx] += 1
            return spk_id

        self._centroids.append(emb)
        self._counts.append(1)
        return len(self._centroids)

    def assign_speakers(self, lines: list[dict[str, Any]], *, recheck_splits: bool = False) -> None:
        """为识别出的 lines 原地打上稳定的 speaker ID（1, 2, ...）。

        对已提交/切分完毕的非尾句按精确 (start, end) 区间锁定；
        即使同一长段被 split_long_lines 切出多个子段，也会按各自子段时间重新声纹判定。
        """
        if not self.enabled or not lines or self._embedder is None:
            return

        for idx, line in enumerate(lines):
            if line.get("speaker") == -2:
                continue
            text = (line.get("text") or "").strip()
            if not text:
                continue
            t0 = _parse_ts(line.get("start"))
            t1 = _parse_ts(line.get("end"))
            if t0 is None or t1 is None:
                continue
            dur = max(0.0, t1 - t0)
            # Native streaming rows are revised many times per second. Training
            # centroids on each prefix splits one voice into several IDs.
            native = "confirmed" in line
            if native and (not line["confirmed"] or dur < 1.2):
                line["speaker"] = self._last_speaker
                continue
            is_last = not native and idx == len(lines) - 1
            # Only legacy rolling windows need a fallback text key.
            exact_key = f"{t0:.1f}-{t1:.1f}"
            if exact_key in self._assigned:
                spk = self._assigned[exact_key]
                line["speaker"] = spk
                self._last_speaker = spk
                continue
            text_key = text[:64] if (not native and not is_last and len(text) >= 12) else ""
            if text_key and text_key in self._text_speakers:
                spk = self._text_speakers[text_key]
                self._assigned[exact_key] = spk
                line["speaker"] = spk
                self._last_speaker = spk
                continue

            if dur < 0.75:
                line["speaker"] = self._last_speaker
                continue

            # 若为持续增长的当前尾句且已有同起点缓存，仅当长度显著增长 (>= 4s) 时重检最后 4.5s 防止单人长段卡死锁定
            tail_key = f"{t0:.1f}@tail"
            if is_last and tail_key in self._assigned:
                prev_end, prev_spk = self._assigned[tail_key]  # type: ignore[misc]
                if (t1 - prev_end) < 3.5:
                    line["speaker"] = prev_spk
                    self._last_speaker = prev_spk
                    continue

            # A short live tail retains the previous voice. No embedding is
            # consumed until 1.2 s, or 0.75 s once another row follows.
            if is_last and dur < 1.2:
                line["speaker"] = self._last_speaker
                continue
            pcm = self.ring.slice_seconds(t0, t1)
            if pcm is None:
                line["speaker"] = self._last_speaker
                continue

            # 若为持续说话的尾句，优先提取最近一段音频判定是否已经换人
            if is_last and pcm.size > int(4.5 * SAMPLE_RATE):
                pcm_eval = pcm[-int(4.5 * SAMPLE_RATE) :]
            else:
                pcm_eval = pcm

            emb = self._embedder.embed(pcm_eval, sample_rate=SAMPLE_RATE)
            if emb is None:
                line["speaker"] = self._last_speaker
                continue

            spk = self._classify_embedding(emb, prev_speaker=self._last_speaker)
            if not is_last:
                self._assigned[exact_key] = spk
                if text_key:
                    self._text_speakers[text_key] = spk
                    if len(self._text_speakers) > 600:
                        self._text_speakers.pop(next(iter(self._text_speakers)))
            else:
                self._assigned[tail_key] = (t1, spk)  # type: ignore[assignment]
            self._last_speaker = spk
            line["speaker"] = spk
