"""轻量离线说话人分辨与自动降级机制单元测试。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))

import core.portable as portable  # noqa: E402
from core.speaker import (  # noqa: E402
    AcousticSpeakerEmbedder,
    PcmTimelineRing,
    SpeakerDiarizer,
    SPEAKER_MODEL_FILENAME,
)


def _synth_voice(freq: float, dur: float = 2.0, sr: int = 16000) -> bytes:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    sig = (
        0.35 * np.sin(2.0 * np.pi * freq * t)
        + 0.22 * np.sin(2.0 * np.pi * (freq * 3.8) * t)
        + 0.12 * np.sin(2.0 * np.pi * (freq * 7.5) * t)
    )
    pcm16 = np.clip(sig * 32767.0, -32768, 32767).astype("<i2")
    return pcm16.tobytes()


class TestSpeakerDiarization(unittest.TestCase):
    def test_short_live_tail_does_not_compute_an_unused_voice_embedding(self):
        with mock.patch("core.speaker.find_speaker_onnx_path", return_value=None):
            diarizer = SpeakerDiarizer(enable=True)
        diarizer.feed_pcm16_bytes(_synth_voice(115.0))
        embed = mock.Mock(return_value=None)
        diarizer._embedder.embed = embed
        line = {"start": "0:00:00", "end": "0:00:01", "text": "Good morning"}
        diarizer.assign_speakers([line])
        self.assertEqual(line["speaker"], 1)
        embed.assert_not_called()
        diarizer.assign_speakers([line, {"speaker": -2}])
        embed.assert_called_once()
        line["end"] = "0:00:02"
        diarizer.assign_speakers([line])
        self.assertEqual(embed.call_count, 2)

    def test_pcm_timeline_ring_slices_aligned_segments(self):
        ring = PcmTimelineRing(sample_rate=16000, max_seconds=4.0)
        for chunk_freq in (110.0, 240.0, 110.0):
            ring.append_pcm16_bytes(_synth_voice(chunk_freq, dur=2.0))
        # 前 2.0s 已滑出 4.0s 窗口，[2.0, 4.0] 与 [4.0, 6.0] 可准确切出
        seg_mid = ring.slice_seconds(2.0, 4.0)
        self.assertIsNotNone(seg_mid)
        self.assertEqual(seg_mid.size, 32000)
        seg_old = ring.slice_seconds(0.0, 1.0)
        self.assertIsNone(seg_old)

    def test_auto_fallback_to_acoustic_when_onnx_missing_or_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nonexistent.onnx"
            with mock.patch("core.speaker.find_speaker_onnx_path", return_value=missing):
                diarizer = SpeakerDiarizer(enable=True)
            self.assertEqual(diarizer.mode, "acoustic-fallback")

            corrupt = Path(tmp) / SPEAKER_MODEL_FILENAME
            corrupt.write_bytes(b"not a valid onnx model" * 100)
            diarizer2 = SpeakerDiarizer(onnx_path=corrupt, enable=True)
            self.assertEqual(diarizer2.mode, "acoustic-fallback")

    def test_acoustic_diarizer_separates_distinct_voices_and_stabilizes_slots(self):
        with mock.patch("core.speaker.find_speaker_onnx_path", return_value=None):
            diarizer = SpeakerDiarizer(enable=True)

        # 0-2s 低音男声，2-4s 高音女声，4-6s 回到低音男声
        diarizer.feed_pcm16_bytes(_synth_voice(115.0, dur=2.0))
        diarizer.feed_pcm16_bytes(_synth_voice(260.0, dur=2.0))
        diarizer.feed_pcm16_bytes(_synth_voice(118.0, dur=2.0))

        lines = [
            {"speaker": 1, "start": "0:00:00", "end": "0:00:02", "text": "Hello everyone."},
            {"speaker": 1, "start": "0:00:02", "end": "0:00:04", "text": "Thanks for having me."},
            {"speaker": 1, "start": "0:00:04", "end": "0:00:06", "text": "Let us begin."},
        ]
        diarizer.assign_speakers(lines)
        self.assertEqual(lines[0]["speaker"], 1)
        self.assertEqual(lines[1]["speaker"], 2)
        self.assertEqual(lines[2]["speaker"], 1)

        # 再次处理同一批结果时必须保持完全锁定不跳变；哪怕切分时间戳漂移 ±1s 也不变
        diarizer.assign_speakers(lines)
        self.assertEqual([ln["speaker"] for ln in lines], [1, 2, 1])

        shifted = [
            {"speaker": 1, "start": "0:00:01", "end": "0:00:03", "text": "Hello everyone."},
            {"speaker": 1, "start": "0:00:03", "end": "0:00:05", "text": "Thanks for having me."},
            {"speaker": 1, "start": "0:00:05", "end": "0:00:07", "text": "Let us begin."},
        ]
        diarizer.assign_speakers(shifted)
        self.assertEqual([ln["speaker"] for ln in shifted], [1, 2, 1])

    def test_ensure_speaker_model_cached_is_non_blocking_when_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            inst = Path(tmp) / "app"
            inst.mkdir()
            logs: list[str] = []
            with mock.patch.object(portable, "_stream_cmd", return_value=1):
                got = portable.ensure_speaker_model_cached(
                    "python.exe", inst, inst, mirror_mode="auto", log=logs.append
                )
            self.assertIsNone(got)
            self.assertTrue(any("自动降级" in m for m in logs))

    def test_acoustic_embedder_ignores_too_short_or_silent_audio(self):
        emb = AcousticSpeakerEmbedder()
        self.assertIsNone(emb.embed(np.zeros(4000, dtype=np.float32)))
        self.assertIsNone(emb.embed(np.zeros(32000, dtype=np.float32)))


if __name__ == "__main__":
    unittest.main()
