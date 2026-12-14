"""Run python -m tests.benchmark_capture to reproduce a slow local reader in ~58 s.

This exercises Uvicorn's real WS queue and heartbeat, without models, audio
hardware or user settings. Sequence numbers identify dropped or reordered PCM.
"""
import asyncio
import json
import socket
import time
from types import SimpleNamespace
from unittest.mock import patch

import uvicorn
import websockets

import audio_agent


async def replay():
    period = .032
    total = 1812
    produced = received = packets = 0
    first = 0.
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    def frame(index):
        return index.to_bytes(4, "little") * 512

    def source(recorders, frames):
        nonlocal produced, first
        if produced == total:
            loop.call_soon_threadsafe(stop.set)
            return b""
        if not produced:
            first = time.monotonic()
        produced += 1
        time.sleep(max(0., first + period * produced - time.monotonic()))
        return frame(produced)

    async def reader(scope, receive, send):
        nonlocal received, packets
        await receive()
        await send({"type": "websocket.accept"})
        while True:
            message = await receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message["bytes"]
            if not data:
                await send({"type": "websocket.send", "text": "drained"})
                return
            packets += 1
            for offset in range(0, len(data), 2048):
                received += 1
                if data[offset:offset + 2048] != frame(received):
                    raise ValueError(f"Stereo PCM mismatch at frame {received}")
            if time.monotonic() - first < 44:
                await asyncio.sleep(.115)

    config = uvicorn.Config(reader, interface="asgi3", lifespan="off", log_level="error")
    service = uvicorn.Server(config)
    track = SimpleNamespace(recorder=True, state="active", failed=False, retry_if_due=lambda _: None)
    args = SimpleNamespace(managed=True, rate=16000, frames=512, stereo=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        task = asyncio.create_task(service.serve(sockets=[sock]))
        try:
            while not service.started:
                if task.done():
                    raise RuntimeError("Local test server failed to start")
                await asyncio.sleep(.02)
            async with websockets.connect(f"ws://127.0.0.1:{port}/asr", proxy=None) as ws:
                with patch.object(audio_agent, "capture_stereo", source):
                    ok = await audio_agent._send_audio(ws, args, [("system", track, 1)], stop, asyncio.Event())
                await ws.send(b"")
                ack = await asyncio.wait_for(ws.recv(), timeout=12)
                if not ok or ack != "drained" or produced != total or received != total:
                    raise RuntimeError(f"Capture incomplete: {produced=} {received=} {ack=}")
                print(json.dumps(dict(frames=received, packets=packets, bytes=received * 2048,
                                      elapsed=round(time.monotonic() - first, 2), drained=True)))
        finally:
            service.should_exit = True
            await asyncio.wait_for(task, timeout=20)


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(replay(), timeout=100))
