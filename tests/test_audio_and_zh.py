"""core.zh_conv / core.asr_post / core.audio_prep 单元测试。"""
import sys
import unittest

import numpy as np

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))

from core.asr_post import clean_asr_text, is_hallucination  # noqa: E402
from core.audio_prep import AudioPreprocessor  # noqa: E402
from core.zh_conv import _PAIRS, to_simplified  # noqa: E402


class TestZhConv(unittest.TestCase):
    def test_pairs_are_all_two_chars(self):
        for pair in _PAIRS.split():
            self.assertEqual(len(pair), 2, f"Invalid pair: {pair!r}")

    def test_converts_traditional_chinese_and_preserves_english(self):
        src = "主要是提供了我們看待人們，知道他們是否有什麼好處 (Test)"
        self.assertEqual(
            to_simplified(src),
            "主要是提供了我们看待人们，知道他们是否有什么好处 (Test)",
        )
        self.assertEqual(to_simplified("謝謝大家收看拜拜"), "谢谢大家收看拜拜")


class TestAsrPost(unittest.TestCase):
    def test_filters_known_whisper_hallucinations(self):
        for bad in (
            "字幕by索兰娅",
            "字幕by索蘭婭",
            "謝謝大家收看拜拜",
            "Thank you for watching!",
            "Subtitles by Amara.org",
            "...",
            "好的好的好的好的好的好的",
        ):
            with self.subTest(bad=bad):
                self.assertTrue(is_hallucination(bad))
                self.assertEqual(clean_asr_text(bad), "")

    def test_cleans_and_simplifies_valid_speech(self):
        self.assertEqual(
            clean_asr_text("  我們明天下午   三點開會。 "),
            "我们明天下午 三点开会。",
        )
        self.assertEqual(
            clean_asr_text("Hello   world from meeting"),
            "Hello world from meeting",
        )


class TestAudioPreprocessor(unittest.TestCase):
    def test_preserves_pcm_length_and_removes_dc_hum(self):
        prep = AudioPreprocessor(sample_rate=16000, denoise=True, agc=False)
        t = np.arange(1600, dtype=np.float32) / 16000.0
        # DC offset + 30Hz low-freq hum should be heavily attenuated by 85Hz high-pass
        hum = 0.25 + 0.2 * np.sin(2 * np.pi * 30.0 * t)
        pcm = (hum * 32767.0).astype("<i2").tobytes()
        out_bytes = prep.process_pcm_bytes(pcm)
        self.assertEqual(len(out_bytes), len(pcm))
        out = np.frombuffer(out_bytes, dtype="<i2").astype(np.float32) / 32768.0
        # Steady-state tail RMS should be far smaller than original DC+30Hz RMS
        self.assertLess(np.sqrt(np.mean(out[800:] ** 2)), 0.08)

    def test_agc_boosts_quiet_speech_without_boosting_silence(self):
        prep = AudioPreprocessor(sample_rate=16000, denoise=False, agc=True)
        t = np.arange(1600, dtype=np.float32) / 16000.0
        quiet_voice = 0.015 * np.sin(2 * np.pi * 440.0 * t)
        boosted = prep.process_float32(quiet_voice)
        self.assertGreater(np.sqrt(np.mean(boosted ** 2)), np.sqrt(np.mean(quiet_voice ** 2)) * 1.15)

        prep_silent = AudioPreprocessor(sample_rate=16000, denoise=False, agc=True)
        near_zero = np.full(1600, 0.0005, dtype=np.float32)
        out_silent = prep_silent.process_float32(near_zero)
        self.assertLessEqual(np.max(np.abs(out_silent)), 0.001)

    def test_agc_captures_ultra_quiet_syllables_and_soft_limits_peaks(self):
        # 极轻音量（RMS ≈ 0.002）过去低于 0.004 不放大，现在应快速被拉起
        prep = AudioPreprocessor(sample_rate=16000, denoise=False, agc=True)
        t = np.arange(1600, dtype=np.float32) / 16000.0
        whisper = 0.003 * np.sin(2 * np.pi * 500.0 * t)
        out = prep.process_float32(whisper)
        self.assertGreater(np.sqrt(np.mean(out ** 2)), np.sqrt(np.mean(whisper ** 2)) * 2.0)

        # 紧接着出现正常大音量信号时，软压限应防止超过 0.98 削波失真
        loud = 0.4 * np.sin(2 * np.pi * 440.0 * t)
        loud_out = prep.process_float32(loud)
        self.assertLessEqual(float(np.max(np.abs(loud_out))), 0.98)

    def test_first_speech_frame_not_treated_as_noise_and_gains_immediately(self):
        # 即使第1帧就已经在说话，也不应被误设为噪底而大幅衰减开头
        prep = AudioPreprocessor(sample_rate=16000, denoise=True, agc=True)
        t = np.arange(1600, dtype=np.float32) / 16000.0
        onset = 0.015 * np.sin(2 * np.pi * 600.0 * t)
        out = prep.process_float32(onset)
        self.assertGreater(
            float(np.sqrt(np.mean(out ** 2))),
            float(np.sqrt(np.mean(onset ** 2))) * 2.5,
        )


if __name__ == "__main__":
    unittest.main()
