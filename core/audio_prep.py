"""实时音频预处理管道（DSP）：高通去底噪 + 软谱减降噪 + 自适应自动增益（AGC）。

在音频送入 WhisperLiveKit 的 VAD / ASR 之前执行，端到端附加耗时 < 1ms：
  1. 85 Hz 二阶高通滤波：滤除交流电嗡嗡声、空调/风扇低频噪声与直流偏置；
  2. 轻量自适应谱减降噪：平滑追踪背景噪底并做柔和维纳衰减，减少杂音并防止 Whisper 产生幻觉；
  3. 平滑 AGC 自动增益：把音量偏轻的远端会议语音拉升至最佳识别响度，同时避免放大纯静音底噪。
"""
from __future__ import annotations

from functools import cache

import numpy as np


@cache
def prepare_signal():
    """Warm up alongside recognizer construction, before accepting audio."""
    try:
        from scipy import signal
    except ImportError:
        return None
    return signal


def _soft_limit(y: np.ndarray, knee: float = 0.65, ceiling: float = 0.96) -> np.ndarray:
    """对超出 knee 的高幅值峰值做柔和压缩限幅，放大弱音的同时避免正常语音削波。"""
    abs_y = np.abs(y)
    over = abs_y > knee
    if not np.any(over):
        return y
    headroom = max(1e-4, ceiling - knee)
    scaled = np.empty_like(y)
    scaled[:] = y
    excess = (abs_y[over] - knee) / headroom
    scaled[over] = np.sign(y[over]) * (knee + headroom * np.tanh(excess))
    return scaled


class AudioPreprocessor:
    """单会话有状态实时 PCM 预处理器（16kHz s16le mono）。"""

    def __init__(
        self,
        sample_rate: int = 16000,
        highpass_hz: float = 85.0,
        denoise: bool = True,
        agc: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.denoise = denoise
        self.agc = agc

        self._sos = None
        self._hp_zi = None
        self._signal = prepare_signal()
        if self._signal is not None and highpass_hz > 0:
            self._sos = self._signal.butter(
                2, highpass_hz, btype="highpass", fs=sample_rate, output="sos"
            )
            self._hp_zi = self._signal.sosfilt_zi(self._sos)

        self._noise_psd: np.ndarray | None = None
        self._agc_gain: float = 1.0

    def process_pcm_bytes(self, pcm_bytes: bytes) -> bytes:
        """处理一帧 s16le PCM bytes，返回等长的预处理后 PCM bytes。"""
        if not pcm_bytes or len(pcm_bytes) < 2:
            return pcm_bytes
        if not self.denoise and not self.agc:
            return pcm_bytes

        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        samples = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        processed = self.process_float32(samples)
        np.clip(processed, -1.0, 1.0, out=processed)
        out = (processed * 32767.0).astype("<i2").tobytes()
        if usable < len(pcm_bytes):
            out += pcm_bytes[usable:]
        return out

    def process_float32(self, x: np.ndarray) -> np.ndarray:
        """对 [-1.0, 1.0] float32 单声道音频做滤波、降噪与增益。"""
        if x.size == 0:
            return x
        y = x.astype(np.float32, copy=True)

        if self.denoise:
            # 1. 高通滤波 / 去直流
            if self._sos is not None and self._hp_zi is not None:
                y, self._hp_zi = self._signal.sosfilt(self._sos, y, zi=self._hp_zi)
                y = y.astype(np.float32, copy=False)
            else:
                y = y - float(np.mean(y))

            # 2. 轻量谱减降噪（软维纳增益，避免音乐噪声损伤辅音特征）
            if self._signal is not None and y.size >= 256:
                y = self._spectral_denoise(y)

        if self.agc:
            rms = float(np.sqrt(np.mean(y * y)))
            if rms > 0.0012:
                target_gain = min(6.5, 0.09 / rms)
                # 刚从静音开口时瞬间拉起首帧增益避免丢开头；突发大音快速回落防削波
                if target_gain < self._agc_gain:
                    alpha = 0.35
                elif self._agc_gain <= 1.35 and target_gain > 2.0:
                    alpha = 0.70
                else:
                    alpha = 0.30
                self._agc_gain = (1.0 - alpha) * self._agc_gain + alpha * target_gain
            else:
                # 句间短停顿极慢衰减，避免下一句开头忽轻忽重被吞字
                self._agc_gain = 0.97 * self._agc_gain + 0.03 * 1.0
            y = _soft_limit(y * self._agc_gain)

        np.clip(y, -0.98, 0.98, out=y)
        return y

    def _spectral_denoise(self, y: np.ndarray) -> np.ndarray:
        nperseg = 256
        noverlap = 128
        _, _, spec = self._signal.stft(
            y, fs=self.sample_rate, nperseg=nperseg, noverlap=noverlap, boundary="zeros"
        )
        mag2 = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        chunk_psd = np.mean(mag2, axis=1)
        chunk_rms = float(np.sqrt(np.mean(y * y)))

        if self._noise_psd is None:
            # 若第1帧就已经开口说话（chunk_rms >= 0.008），勿把人声当作噪底
            self._noise_psd = chunk_psd.copy() if chunk_rms < 0.008 else (chunk_psd * 0.15)
        elif chunk_rms < 0.004:
            # 仅纯静音片段快速更新噪底估计，防止轻声人声污染噪底
            self._noise_psd = 0.85 * self._noise_psd + 0.15 * chunk_psd
        else:
            # 语音片段仅缓慢追踪更低噪底，保护轻辅音与尾音
            self._noise_psd = np.minimum(self._noise_psd * 1.01, 0.96 * self._noise_psd + 0.04 * chunk_psd)

        noise = self._noise_psd[:, None]
        gain = np.maximum(0.45, (mag2 - 0.90 * noise) / (mag2 + 1e-9))
        _, cleaned = self._signal.istft(
            spec * gain, fs=self.sample_rate, nperseg=nperseg, noverlap=noverlap, boundary=True
        )
        if cleaned.size >= y.size:
            return cleaned[:y.size].astype(np.float32, copy=False)
        out = np.zeros_like(y)
        out[:cleaned.size] = cleaned
        return out
