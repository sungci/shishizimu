"""Streaming adapter tests. No GPU, actual audio device or external model required."""
import asyncio
import unittest
from unittest import mock

from tests._bootstrap import ROOT  # noqa: F401


class FakeRecognizer:
    def __init__(self):
        self.seen = []
        self.events = iter(["今天", "今天讨论", "今天讨论了", "今天讨论了预算"])
        self.output = ""
        self.stop = False

    def create_stream(self):
        return self

    def accept_waveform(self, rate, samples):
        assert rate == 16000
        self.seen.append(len(samples))
        self.output = next(self.events)

    def input_finished(self):
        self.stop = True

    def is_ready(self, stream):
        return False

    def get_result(self, stream):
        return self.output


class NativeRecognition(unittest.TestCase):
    def test_no_repeated_full_history_reads_between_decoder_steps(self):
        from core.online_asr import DualProcessor

        rec = mock.Mock()
        streams = [mock.Mock(), mock.Mock()]
        rec.create_stream.side_effect = streams
        steps = {id(s): 0 for s in streams}
        def ready(s):
            return s.pending
        def decode(s):
            s.pending = False
            steps[id(s)] += 1
        rec.is_ready.side_effect = ready
        rec.decode_stream.side_effect = decode
        rec.get_result.side_effect = lambda s: ("sys" if s is streams[0] else "mic") + str(steps[id(s)])
        processor = DualProcessor(rec)
        streams[0].pending = streams[1].pending = True
        for _ in range(15):
            self.assertEqual(processor._decode((bytes(1024), bytes(1024))), ("sys1", "mic1"))
        self.assertEqual(rec.get_result.call_count, 2)
        streams[1].pending = True
        self.assertEqual(processor._decode((bytes(1024), bytes(1024))), ("sys1", "mic2"))
        self.assertEqual(rec.get_result.call_count, 3)
        self.assertEqual(processor._decode((b"", b"")), ("sys1", "mic2"))
        self.assertEqual(rec.get_result.call_count, 5)
        for stream in streams:
            self.assertEqual(stream.accept_waveform.call_count, 17)
            stream.input_finished.assert_called_once()

    def test_every_sample_once_and_stop_flushes_final_without_fake_silence_rows(self):
        from core.online_asr import OnlineProcessor

        async def scenario():
            rec = FakeRecognizer()
            adapter = OnlineProcessor(rec)
            frames = await adapter.create_tasks()
            for _ in range(3):
                await adapter.process_audio(bytes(2048))
            await adapter.process_audio(b"")
            out = [frame.to_dict() async for frame in frames]
            await adapter.cleanup()
            self.assertTrue(rec.stop)
            self.assertEqual(rec.seen[:3], [1024] * 3)
            self.assertEqual(out[0]["lines"][0]["text"], "今天")
            self.assertEqual(out[-1]["lines"][0]["text"], "今天讨论了预算")
            self.assertEqual(len(out[-1]["lines"]), 1)
            self.assertFalse(out[-1].get("buffer_transcription"))
        asyncio.run(scenario())

    def test_pause_does_not_repeat_or_drop_the_next_utterance(self):
        from core.online_asr import OnlineProcessor

        async def scenario():
            rec = FakeRecognizer()
            rec.events = iter(["开会", "开会", "开会结束", "开会结束"])
            adapter = OnlineProcessor(rec)
            frames = await adapter.create_tasks()
            for samples in (9600, 24000, 9600, 0):
                await adapter.process_audio(bytes(samples*2))
            history = [frame.to_dict() async for frame in frames]
            last = history[-1]["lines"]
            self.assertEqual([x["text"] for x in last if x["speaker"] != -2], ["开会", "结束"])
            self.assertEqual(history[0]["lines"][0]["text"], "开会")
        asyncio.run(scenario())

    def test_absent_or_incomplete_model_unavailable(self):
        from core.online_asr import available
        with mock.patch("core.online_asr.model_dir", return_value=ROOT / "tests" / "missing_asr"):
            self.assertFalse(available())
