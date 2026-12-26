"""Bounded ASR producer tests with the real dual PCM queue and controlled consumers."""
import asyncio
import struct
import unittest
from unittest import mock

from tests.test_server_app import _deps_available, _load_server_module


@unittest.skipUnless(_deps_available(), "server dependencies missing")
class QueueLiveness(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = _load_server_module()

    def setUp(self):
        srv = self.srv
        self.journal = mock.Mock()
        self.journal.start_recording.return_value = 7
        self.diag = mock.Mock()
        self.proc = srv.online_asr.DualProcessor(recognizer=mock.Mock())
        self.ws = mock.AsyncMock()
        self.blocked = asyncio.Event()
        self.put_finished = asyncio.Event()
        self.receiving = asyncio.Event()
        self.release = asyncio.Event()
        self.frames = [struct.pack("<hh", n, -n) for n in range(1, 26)]
        self.ws.query_params = {"channels": "2"}
        self.enterContext(mock.patch.multiple(
            srv, journal=self.journal, _diag=self.diag, sessions=0, _active_sessions={},
            token_ok=lambda _: True, origin_ok=lambda _: True, _dual_enabled=lambda: True,
            SPEAKER_DIARIZATION=False, AUDIO_AGC=False, AUDIO_DENOISE=False, DESKTOP_TIMEOUT=3.0,
        ))
        self.enterContext(mock.patch.object(srv.online_asr, "DualProcessor", return_value=self.proc))

        async def read():
            if self.frames:
                return self.frames.pop(0)
            self.receiving.set()
            await self.release.wait()
            return b""

        async def put(data):
            if not self.proc.queue.full():
                return await original(data)
            self.blocked.set()
            try:
                await original(data)
            finally:
                self.put_finished.set()

        original = self.proc.process_audio
        self.proc.process_audio = put
        self.ws.receive_bytes.side_effect = read

    def start(self, consumer):
        async def results():
            for frame in (await consumer() or ()):
                yield frame
        self.proc.create_tasks = mock.AsyncMock(return_value=results())
        return asyncio.create_task(self.srv.websocket_endpoint(self.ws))

    async def check_aborted(self, endpoint):
        try:
            await asyncio.wait_for(endpoint, .6)
        except asyncio.TimeoutError:
            self.fail("recording remained blocked after failure or stall")
        self.assertTrue(self.proc.failed)
        self.assertEqual(self.srv.sessions, 0)
        self.assertFalse(self.srv._active_sessions)
        self.journal.end_recording.assert_called_once()
        self.ws.close.assert_awaited_once()
        self.assertEqual(self.ws.close.await_args.kwargs["code"], 1011)
        self.assertNotIn("ready_to_stop", str(self.ws.send_json.await_args_list))

    async def test_full_queue_keeps_cpu_preference_through_input_timeout(self):
        from tests.test_asr_scheduling import Api
        api = Api()
        self.srv.DESKTOP_TIMEOUT = .2
        scheduler = self.srv.asr_scheduling.Scheduler(lambda: api)
        with mock.patch.object(self.srv, "_scheduler", scheduler), scheduler:
            task = self.start(self.release.wait)
            await asyncio.wait_for(self.blocked.wait(), .6)
            self.assertTrue(self.srv._active_sessions[7].congested)
            await self.check_aborted(task)
            self.assertIn("queue_timeout", [call.args[0] for call in self.diag.call_args_list])
            self.assertEqual(api.selected, (101, 102, 103))
            self.assertEqual(scheduler.status()["reason"], "hybrid")
            self.assertEqual(scheduler.metrics()["asr_schedule_checks"], 1)
        self.assertEqual(api.history, [(101, 102, 103), ()])

    async def test_browser_failure_while_blocked_in_queue(self):
        async def fail():
            await self.blocked.wait()
            raise RuntimeError("decoder stopped")

        await self.check_aborted(self.start(fail))
        self.assertTrue(self.put_finished.is_set())
        self.assertEqual(self.proc.queue.qsize(), 24)

    async def test_desktop_failure_while_blocked_in_queue(self):
        self.ws.query_params["desktop_source"] = "mix"
        await self.test_browser_failure_while_blocked_in_queue()

    async def test_browser_no_progress_times_out_full_queue(self):
        self.srv.DESKTOP_TIMEOUT = .05
        await self.check_aborted(self.start(self.release.wait))
        self.assertTrue(self.put_finished.is_set())
        self.assertIn("queue_timeout", [call.args[0] for call in self.diag.call_args_list])

    async def test_browser_consumer_dies_during_socket_read(self):
        self.frames = []

        async def fail():
            await self.receiving.wait()
            raise RuntimeError("decoder stopped")

        await self.check_aborted(self.start(fail))

    async def test_stalled_drain_after_eos(self):
        self.frames = [b""]
        self.srv.DESKTOP_TIMEOUT = .05
        await self.check_aborted(self.start(self.release.wait))
        self.assertIn("drain_timeout", [call.args[0] for call in self.diag.call_args_list])

    async def test_cancellation_reaps_blocked_put_and_consumer(self):
        closed = asyncio.Event()

        async def consume():
            try:
                await self.release.wait()
            finally:
                closed.set()

        endpoint = self.start(consume)
        await asyncio.wait_for(self.blocked.wait(), .6)
        endpoint.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await endpoint
        self.assertTrue(closed.is_set())
        self.assertTrue(self.put_finished.is_set())
        self.assertEqual(self.srv.sessions, 0)

    async def test_recovery_preserves_all_pcm_then_eos(self):
        received = []
        self.frames.append(b"")

        async def consume():
            await self.blocked.wait()
            while True:
                pair = await self.proc.queue.get()
                received.append(pair)
                if not any(pair):
                    return

        await asyncio.wait_for(self.start(consume), 1)
        self.assertEqual(received, [(struct.pack("<h", n), struct.pack("<h", -n))
                                    for n in range(1, 26)] + [(b"", b"")])
        self.assertEqual(self.ws.send_json.await_args.args[0]["type"], "ready_to_stop")
        self.ws.close.assert_not_awaited()
        self.assertEqual(self.srv.sessions, 0)

    async def test_dead_translation_publisher_cannot_leave_open_input(self):
        self.frames = []

        async def stuck_publisher(state, ws, stop):
            await self.receiving.wait()
            return

        with mock.patch.object(self.srv, "flusher", stuck_publisher):
            await self.check_aborted(self.start(self.release.wait))

    async def test_publisher_failure_during_eos_is_not_reported_as_success(self):
        self.frames = [b""]
        draining = asyncio.Event()

        async def consume():
            await self.proc.queue.get()
            draining.set()
            await self.release.wait()

        async def failed(state, ws, stop):
            await draining.wait()

        with mock.patch.object(self.srv, "flusher", failed):
            await self.check_aborted(self.start(consume))

    async def test_stalled_source_send_releases_lock(self):
        self.srv.DESKTOP_TIMEOUT = .05
        # Keep the source socket writable for setup, then stall a source frame
        # while the producer has no more packets to trigger a queue timeout.
        async def send(frame):
            if frame.get("type") != "config":
                await self.release.wait()

        async def consume():
            await self.proc.queue.get()
            frame = mock.Mock()
            frame.to_dict.return_value = {"lines": []}
            return [frame]

        self.frames = self.frames[:1]
        self.ws.send_json.side_effect = send
        await self.check_aborted(self.start(consume))

    async def test_normal_return_before_full_queue_is_drained_is_failure(self):
        async def finish():
            await self.blocked.wait()

        await self.check_aborted(self.start(finish))
        self.assertTrue(self.put_finished.is_set())

    async def test_slow_drain_keeps_progressing(self):
        self.srv.DESKTOP_TIMEOUT = .1
        self.frames = self.frames[:6] + [b""]

        async def consume():
            while any(await self.proc.queue.get()):
                await asyncio.sleep(.03)

        await asyncio.wait_for(self.start(consume), 1)
        self.assertEqual(self.ws.send_json.await_args.args[0]["type"], "ready_to_stop")
        self.ws.close.assert_not_awaited()

    async def test_browser_full_queue_stalls_even_without_a_25th_packet(self):
        self.srv.DESKTOP_TIMEOUT = .05
        self.frames = self.frames[:self.proc.queue.maxsize]
        await self.check_aborted(self.start(self.release.wait))
        self.assertTrue(self.receiving.is_set())
        self.assertFalse(self.blocked.is_set())

    async def test_browser_idle_is_allowed_once_queue_drains(self):
        self.srv.DESKTOP_TIMEOUT = .05
        self.frames = self.frames[:self.proc.queue.maxsize]

        async def consume():
            await self.receiving.wait()
            for _ in range(self.proc.queue.maxsize):
                await self.proc.queue.get()
            await asyncio.sleep(.12)
            self.release.set()
            await self.proc.queue.get()

        await asyncio.wait_for(self.start(consume), 1)
        self.assertEqual(self.ws.send_json.await_args.args[0]["type"], "ready_to_stop")
        self.ws.close.assert_not_awaited()
