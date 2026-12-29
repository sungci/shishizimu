"""
audio_agent.py — 跨平台环回采集代理（应用端会议音频接入）

职责：抓取「系统输出」和/或「麦克风」，混音为 16 kHz 单声道 PCM，
通过 WebSocket 推送到 03_server.py 的 /asr 端点。字幕服务代码零改动。

适用：腾讯会议 / Zoom / Teams / 飞书等桌面客户端的远端声音（走系统输出）。
Web 端会议可优先用 subtitle.html 的 getDisplayMedia，无需本代理。

平台差异（环回能力）：
  Windows : soundcard 走 WASAPI loopback，开箱可用。
  macOS   : 需先装 BlackHole 虚拟声卡，把系统输出路由到 BlackHole，
            再用 --speaker "BlackHole 2ch" 指定；或直接用浏览器标签页采集。
  Linux   : 需 PulseAudio/PipeWire monitor 源（pactl list sources 查名字），
            用 --speaker <monitor源名> 指定。
  --source mic 在任何平台都可用（只采本机麦克风，无需环回）。

依赖：pip install soundcard numpy websockets
用法：
  python audio_agent.py --list-devices
  python audio_agent.py --source mix          # 系统环回 + 麦克风
  python audio_agent.py --source system       # 只采系统输出（对方声音）
  python audio_agent.py --source mic          # 只采麦克风
  python audio_agent.py --source mix --speaker "扬声器" --mic "麦克风"
"""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext, suppress
import asyncio
import hashlib
import json
import os
import signal
import threading
import sys
from time import monotonic

from core.audio_diag import AudioDiagnostics

_diag = AudioDiagnostics("capture")
np = None
sc = None
websockets = None


def ensure_deps(need_ws=True):
    """延迟导入：让 --help 在无依赖环境下仍可用。"""
    global np, sc, websockets
    missing = []
    try:
        import numpy as _np
        np = _np
    except ImportError:
        missing.append("numpy")
    try:
        import soundcard as _sc
        sc = _sc
    except ImportError:
        missing.append("soundcard")
    if need_ws:
        try:
            import websockets as _ws
            websockets = _ws
        except ImportError:
            missing.append("websockets")
    if missing:
        sys.exit(f"缺少依赖：{', '.join(missing)}。请运行：python -m pip install soundcard numpy websockets")


def list_devices():
    print("=== 播放设备（可作为环回声源）===")
    for s in sc.all_speakers():
        print(f"  [speaker] {s.name}")
    print("=== 录制设备（含环回设备，id 可用于 --speaker / --mic）===")
    for m in sc.all_microphones(include_loopback=True):
        kind = "loopback" if getattr(m, "isloopback", False) else "mic"
        print(f"  [{kind:<8}] {m.name}")


def _match_device(items, name, kind_label):
    exact = [x for x in items if x.name == name]
    if exact:
        return exact[0]
    partial = [x for x in items if name.lower() in x.name.lower()]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        names = ", ".join(x.name for x in partial[:5])
        raise RuntimeError(f"匹配到多个{kind_label}（{names}），请指定更精确名称")
    raise RuntimeError(f"未找到{kind_label}：{name}（用 --list-devices 查看）")


def resolve_speaker(name):
    if name:
        return _match_device(sc.all_speakers(), name, "播放设备")
    try:
        return sc.default_speaker()
    except Exception as exc:
        raise RuntimeError(f"获取默认播放设备失败：{exc}（用 --list-devices 查看）") from exc


def resolve_mic(name):
    if name:
        return _match_device(sc.all_microphones(), name, "麦克风")
    try:
        return sc.default_microphone()
    except Exception as exc:
        raise RuntimeError(f"获取默认麦克风失败：{exc}") from exc


def resolve_loopback(spk):
    """按设备 ID 与 isloopback=True 解析播放设备对应的 WASAPI 环回输入。

    不能仅传 spk.name 给 sc.get_microphone：蓝牙耳机/USB 耳麦的麦克风与扬声器常同名，
    soundcard 按名称映射时会覆盖为物理麦克风（isloopback=False），导致完全收不到系统播放声。
    """
    spk_id = getattr(spk, "id", None)
    if hasattr(sc, "all_microphones"):
        try:
            mics = list(sc.all_microphones(include_loopback=True))
        except Exception:
            mics = []
        if spk_id:
            by_id = [m for m in mics if getattr(m, "id", None) == spk_id]
            if by_id:
                lb = [m for m in by_id if getattr(m, "isloopback", False)]
                if lb:
                    return lb[0]
        by_name_lb = [
            m for m in mics
            if getattr(m, "isloopback", False) and getattr(m, "name", None) == spk.name
        ]
        if by_name_lb:
            return by_name_lb[0]
    target = str(spk_id) if spk_id else str(spk.name)
    candidate = sc.get_microphone(id=target, include_loopback=True)
    if sys.platform == "win32" and not getattr(candidate, "isloopback", False):
        raise RuntimeError("找不到对应的系统回放通道。请检查输出设备或改用浏览器标签页。")
    return candidate


class _Input:
    """始终重开最初选定的设备。采集线程只读帧，打开和释放设备留在主线程。"""
    RETRY_DELAYS = (1, 2, 4)

    def __init__(self, device, args, label=""):
        self.device = device
        self.label = label
        self.latency = None
        self.rate, self.frames = args.rate, args.frames
        self.stack = ExitStack()
        self.recorder = None
        self.failed = False
        self.retries = 0
        self.retry_at = None
        self.state = "unavailable"

    def __enter__(self):
        if self.device is not None:
            self._open()
        return self

    def __exit__(self, *_):
        self._close()

    def _open(self):
        self.retry_at = None
        try:
            rec = self.device.recorder(samplerate=self.rate, blocksize=self.frames)
            self.recorder = self.stack.enter_context(rec)
            self.last_signal = float("-inf")
            self.opened_at = monotonic()
        except Exception as exc:
            _diag("device_open_error", error=exc, system=self.label == "system", retry=self.retries)
            self.disconnect()

    def _close(self):
        self.recorder = None
        # 拔出设备后 WASAPI 的 Stop 本身也可能报错，不应中断另一条音轨。
        with suppress(Exception):
            self.stack.close()

    def disconnect(self):
        self._close()
        self.failed = False
        if self.retries < len(self.RETRY_DELAYS):
            self.state = "recovering"
            self.retry_at = monotonic() + self.RETRY_DELAYS[self.retries]
        else:
            self.state = "unavailable"

    def retry_if_due(self, now):
        if self.retry_at is not None and now >= self.retry_at:
            self.retries += 1
            self._open()

    def record(self, numframes):
        if self.recorder is None:
            return None
        try:
            trace = self.latency
            with trace.span("capture_read_" + self.label) if trace else nullcontext():
                raw = self.recorder.record(numframes=numframes)
            samples = np.asarray(raw, dtype=np.float32)
            peak = np.max(np.abs(samples))
            if samples.ndim not in (1, 2) or not np.isfinite(peak):
                raise ValueError("音频帧无效")
        except Exception as exc:
            _diag("device_read_error", error=exc, system=self.label == "system", retry=self.retries)
            self.failed = True
            return None
        # 与服务端信号指示采用同一幅度阈值。短暂停顿保留亮灯，零采样值始终是有效帧。
        now = monotonic()
        # Count consecutive faults, not unrelated interruptions over an entire meeting.
        if self.retries and now - self.opened_at >= 10:
            _diag("input_restored", system=self.label == "system", retry=self.retries)
            self.retries = 0
        if peak > 100 / 32767:
            self.last_signal = now
        self.state = "active" if now - self.last_signal < 2 else "quiet"
        return samples


def build_recorders(args):
    """只在会话开始时解析设备。未找到的输入不能靠重选默认设备来替代。"""
    out = []
    managed = getattr(args, "managed", False)
    for label in ("system", "mic"):
        if args.source not in (label, "mix"):
            continue
        try:
            device = (resolve_loopback(resolve_speaker(args.speaker)) if label == "system"
                      else resolve_mic(args.mic))
        except Exception as exc:
            _diag("device_missing", error=exc, system=label == "system")
            if args.source != "mix":
                if managed:
                    raise RuntimeError("未找到所选音频设备。") from None
                raise
            device = None
            if not managed:
                print(f"[警告] {label} 设备不可用 ({exc})", flush=True)
        if device is not None and not managed:
            print(f"[设备] {label}={device.name}", flush=True)
        gain = args.gain_system if label == "system" else args.gain_mic
        out.append((label, _Input(device, args, label), gain))
    if managed:
        # Only a match on the original endpoint IDs permits unattended recovery.
        try:
            ids = [(label, track.device.id if track.device is not None else None)
                   for label, track, _ in out]
        except Exception:
            ids = []
        fingerprint = ""
        if ids and all(isinstance(uid, str) and uid for _, uid in ids):
            fingerprint = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        expected = os.environ.get("CAPTION_RESUME_INPUTS")
        if expected and expected != fingerprint:
            _diag("device_changed")
            raise RuntimeError("音频设备已改变，请确认后重新开始收音。")
        if fingerprint:
            print("=== AUDIO DEVICES === " + fingerprint, flush=True)
    return out


@contextmanager
def open_recorders(recorders):
    """Always release earlier devices if the second endpoint cannot open."""
    active = []
    with ExitStack() as stack:
        for label, rec, gain in recorders:
            try:
                stack.enter_context(rec)
            except Exception as exc:
                if label != "mic" or not active:
                    raise RuntimeError(f"音频设备无法打开 ({label})，请检查设备和权限。{exc}") from exc
                print(f"[警告] 麦克风无法打开，仅采集电脑声音 ({exc})", flush=True)
                continue
            active.append((label, rec, gain))
        yield active


def capture_chunk(recorders, frames):
    """同步读一帧并混音为 int16 LE bytes。放在线程池执行，避免阻塞事件循环。"""
    parts = []
    for _, rec, gain in recorders:
        data = rec.record(numframes=frames)
        if data is None:
            continue
        arr = np.asarray(data, dtype=np.float32)
        mono = arr.mean(axis=1) if arr.ndim > 1 else arr
        parts.append(mono * gain)
    if not parts:
        return b""
    n = min(len(p) for p in parts)
    parts = [p[:n] for p in parts]          # 两路设备采样长度偶有偏差，按最短对齐
    mixed = parts[0] if len(parts) == 1 else np.sum(parts, axis=0)
    np.clip(mixed, -1.0, 1.0, out=mixed)
    return (mixed * 32767.0).astype("<i2").tobytes()


def capture_stereo(recorders, frames):
    """Left = loopback, right = mic. A reconnect cannot swap or shift lanes."""
    parts = {}
    for label, rec, gain in recorders:
        data = rec.record(numframes=frames)
        if data is None:
            continue
        arr = np.asarray(data, dtype=np.float32)
        parts[label] = (arr.mean(axis=1) if arr.ndim > 1 else arr) * gain
    length = max(map(len, parts.values()), default=0)
    output = np.zeros((length, 2), dtype="<i2")
    for i, key in enumerate(("system", "mic")):
        if key in parts:
            arr = parts[key]
            output[:len(arr), i] = np.clip(arr, -1., 1.) * 32767.
    return output.tobytes()


class _DesktopPacer:
    """Keep reading the device while a slow local reader works through queued packets."""
    def __init__(self, ws, args, trace=None):
        self.ws = ws
        self.trace = trace
        self.pending_since = 0.
        self.ping = getattr(ws, "ping", None) if args.managed else None
        self.pong = None
        self.next_ping = self.sent_at = 0.
        self.slow_until = 0.
        self.slow = False
        self.pending = bytearray()
        self.frame_bytes = 4 if getattr(args, "stereo", False) else 2
        self.limit = int(args.rate * .16) * self.frame_bytes
        self.packets = 0

    async def send(self, chunk, now):
        # Never wait for the pong on the capture path. A delayed control frame
        # means the local WS reader is falling behind, even if send() is fast.
        if self.ping:
            if self.pong is not None:
                if self.pong.done():
                    self.pong.result()
                    self.pong = None
                elif now - self.sent_at >= .16:
                    self.slow_until = now + 2.
            if self.pong is None and now >= self.next_ping:
                self.pong = await self.ping()
                self.sent_at = now
                self.next_ping = now + .5
            slow = now < self.slow_until
            if self.slow != slow:
                _diag("pressure_on" if slow else "pressure_off", packets=self.packets)
                self.slow = slow
        if self.slow or self.pending:
            if not self.pending:
                self.pending_since = now
            self.pending.extend(chunk)
            if self.slow and len(self.pending) < self.limit:
                return
            await self.flush()
        else:
            await self._transmit(chunk, now)

    async def _transmit(self, payload, first_read):
        trace = self.trace
        if trace:
            # Wait of the oldest PCM in this packet, separate from WS backpressure.
            trace.observe("pacer_wait", (monotonic() - first_read) * 1000)
        with trace.span("capture_send") if trace else nullcontext():
            await self.ws.send(payload)
        self.packets += 1
        if trace:
            trace.add_audio("sent", len(payload) // self.frame_bytes)

    async def flush(self):
        if self.pending:
            await self._transmit(bytes(self.pending), self.pending_since)
            self.pending.clear()


async def _send_audio(ws, args, recorders, stop, done, trace=None):
    """每路独立退避，不用空帧填补恢复期（空帧是会话结束信号）。"""
    loop = asyncio.get_running_loop()
    last_states, last_report = {}, float("-inf")
    pacer = _DesktopPacer(ws, args, trace)
    if trace:
        for _, track, _ in recorders:
            track.latency = trace
    started = monotonic()
    report_at = started + 30.
    frames = sent_bytes = read_ms = send_ms = 0
    healthy = True
    while not stop.is_set() and not done.is_set() and not ws_is_closed(ws):
        now = now_before_capture = monotonic()
        for _, track, _ in recorders:
            track.retry_if_due(now)
        chunk = None
        if any(track.recorder is not None for _, track, _ in recorders):
            capture = capture_stereo if getattr(args, "stereo", False) else capture_chunk
            with trace.span("capture_read_total") if trace else nullcontext():
                chunk = await loop.run_in_executor(None, capture, recorders, args.frames)
            if stop.is_set() or done.is_set() or ws_is_closed(ws):
                break
            for _, track, _ in recorders:
                if track.failed:
                    track.disconnect()

        states = {label: track.state for label, track, _ in recorders}
        lost = all(state == "unavailable" for state in states.values())
        now = monotonic()
        read_ms = max(read_ms, int((now - now_before_capture) * 1000))
        if now >= report_at:
            _diag("progress", frames=frames, packets=pacer.packets, bytes=sent_bytes,
                  elapsed_ms=int((now-started)*1000), read_ms=read_ms, send_ms=send_ms, pressure=pacer.slow)
            read_ms = send_ms = 0
            report_at = now + 30.
        if states != last_states and (lost or now - last_report >= .5):
            if args.managed:
                print("=== AUDIO INPUTS === " + json.dumps(states), flush=True)
            else:
                for key, state in states.items():
                    if state != last_states.get(key) and state in ("recovering", "unavailable"):
                        print(f"[警告] {key} 设备{'正在恢复' if state == 'recovering' else '不可用'}", flush=True)
            last_states, last_report = states, now
        elif args.managed and now - last_report >= 2:
            print("=== AUDIO ALIVE ===", flush=True)
            last_report = now
        if lost:
            _diag("all_lost", frames=frames)
            healthy = False
            break
        if not chunk:
            await asyncio.sleep(.1)  # No input available yet. Empty WS frames end a session.
            continue
        try:
            if trace:
                trace.add_audio("captured", len(chunk) // pacer.frame_bytes)
            await pacer.send(chunk, now)
            send_ms = max(send_ms, int((monotonic()-now)*1000))
            frames += 1
            sent_bytes += len(chunk)
        except Exception as exc:
            _diag("socket_error", error=exc, frames=frames, pending=len(pacer.pending))
            return False
    try:
        if not done.is_set() and not ws_is_closed(ws):
            await pacer.flush()
    except Exception as exc:
        _diag("socket_error", error=exc, frames=frames, pending=len(pacer.pending))
        return False
    _diag("drain_start", frames=frames, packets=pacer.packets, pending=len(pacer.pending),
          close_requested=stop.is_set(), elapsed_ms=int((monotonic()-started)*1000))
    return healthy


def ws_is_closed(ws) -> bool:
    """Compatible with both websockets <13 (.closed) and >=13 (.close_code / .state)."""
    closed = getattr(ws, "closed", None)
    if isinstance(closed, bool):
        return closed
    return getattr(ws, "close_code", None) is not None


async def receiver(ws, args, done: asyncio.Event):
    """打印服务端返回的字幕；收到 ready_to_stop 表示最终快照已送达。"""
    managed = getattr(args, "managed", False)
    shown_src: set[str] = set()
    shown_trans: set[str] = set()
    confirmed = False
    try:
        async for raw in ws:
            if done.is_set():
                break
            try:
                msg = json.loads(raw)
            except (ValueError, TypeError):
                continue
            kind = msg.get("type")
            if kind == "ready_to_stop":
                confirmed = True
                _diag("drained")
                if managed:
                    print("=== AUDIO DRAINED ===", flush=True)
                remaining = msg.get("untranslated")
                if isinstance(remaining, int) and remaining > 0:
                    print(f"[警告] 仍有 {remaining} 句没有译文，原文已保留。", flush=True)
                break
            if kind == "error":
                _diag("server_error")
            if managed:
                continue
            if kind == "error":
                print(f"[错误] {msg.get('error')}", flush=True)
                continue
            if kind == "config":
                continue
            lines = [line for _, line in msg.get("line_edits", [])]
            lines.extend(msg.get("lines") or [])
            for line in lines:
                if line.get("speaker") == -2:
                    continue
                text = (line.get("text") or "").strip()
                if not text:
                    continue
                key = f"{line.get('start', '')}|{text}"
                trans = (line.get("translation") or "").strip()
                spk = line.get("speaker", "?")
                if key not in shown_src:
                    shown_src.add(key)
                    if len(shown_src) > 1000:
                        shown_src.clear()
                        shown_trans.clear()
                        shown_src.add(key)
                    if trans:
                        shown_trans.add(key)
                        print(f"[{spk}] {text}\n      -> {trans}", flush=True)
                    else:
                        print(f"[{spk}] {text}\n      -> (翻译中…)", flush=True)
                elif trans and key not in shown_trans:
                    shown_trans.add(key)
                    print(f"[译文] {text}\n      -> {trans}", flush=True)
            pending = msg.get("buffer_transcription")
            if pending and args.show_buffer:
                print(f"  ... {pending}", flush=True)
    except Exception as exc:
        _diag("socket_error", error=exc)
        if not managed:
            print(f"[接收异常] {exc}", flush=True)
    finally:
        _diag("socket_closed", code=getattr(ws, "close_code", None), confirmed=confirmed)
        done.set()


async def run(args):
    from core.latency import LatencyTrace

    _diag("capture_start", sample_rate=args.rate, frame_size=args.frames)
    recorders = build_recorders(args)

    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    done = asyncio.Event()

    def on_sigint():
        stop.set()
        print("\n[停止] 正在结束会话…", flush=True)

    try:
        loop.add_signal_handler(signal.SIGINT, on_sigint)
    except (NotImplementedError, RuntimeError):
        signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(on_sigint))

    if args.managed:
        def wait_for_parent():
            # A daemon blocked inside stdin.buffer holds its lock during interpreter
            # shutdown if the socket fails before the parent closes its pipe.
            try:
                os.read(sys.stdin.fileno(), 1)
            except OSError:
                pass
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(stop.set)
        threading.Thread(target=wait_for_parent, daemon=True).start()

    from urllib.parse import urlencode
    # The console already deduplicates by start/text, so only changed lines are needed.
    params = {"mode": "full", "language": args.language, "delta": "1", "patches": "1"}
    if args.context:
        params["context"] = args.context
    token = getattr(args, "token", "") or os.getenv("ACCESS_TOKEN", "")
    if token:
        params["token"] = token
    with ExitStack() as devices:
        recorders = devices.enter_context(open_recorders(recorders))
        selected = [label for label, track, _ in recorders if track.device is not None]
        if not selected:
            raise RuntimeError("未找到所选音频设备。")
        active_source = "mix" if len(selected) > 1 else selected[0]
        params["desktop_source"] = active_source
        args.stereo = args.managed and active_source == "mix"
        if args.stereo:
            params["channels"] = "2"
        sep = "&" if "?" in args.url else "?"
        uri = f"{args.url}{sep}{urlencode(params)}"
        try:
            async with websockets.connect(uri, max_size=None, ping_interval=20) as ws:
                _diag("socket_open", stereo=args.stereo)
                if args.managed:
                    print(f"[采集] source={active_source}", flush=True)
                else:
                    print(f"[连接] {args.url}", flush=True)
                    print(f"[采集] source={active_source} rate={args.rate}Hz frames={args.frames} "
                          f"gains=system:{args.gain_system}/mic:{args.gain_mic}", flush=True)
                recv_task = asyncio.create_task(receiver(ws, args, done))

                with LatencyTrace("capture") as trace:
                    captured = await _send_audio(ws, args, recorders, stop, done, trace=trace)

                    devices.close()  # Release mic and loopback before waiting for the last translation.
                    # 发送空帧通知服务端会话结束，等待最终快照
                    try:
                        if not ws_is_closed(ws):
                            await ws.send(b"")
                    except Exception:
                        pass
                    try:
                        await asyncio.wait_for(recv_task, timeout=30)
                    except asyncio.TimeoutError:
                        _diag("drain_timeout")
                        recv_task.cancel()
                        raise RuntimeError("未收到末句翻译确认，请检查最后几条记录。")
                    if not captured:
                        raise RuntimeError("收音中断，请检查音频设备和字幕服务。")
        except OSError as exc:
            _diag("socket_error", error=exc)
            if args.managed:
                raise RuntimeError("无法连接字幕服务。") from None
            raise RuntimeError(
                f"无法连接字幕服务 {args.url}（请先运行 python start.py 启动服务）：{exc}"
            ) from exc


def parse_args():
    p = argparse.ArgumentParser(description="Hy MT3 字幕本地音频采集代理（WASAPI 环回）")
    p.add_argument("--managed", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--prewarm", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--source", choices=["system", "mic", "mix"], default="mix",
                   help="system=系统输出(对方声音)；mic=麦克风；mix=两者混音（默认）")
    p.add_argument("--url", default="ws://127.0.0.1:8000/asr", help="字幕服务 WebSocket 地址")
    p.add_argument("--token", default="", help="访问令牌（可选，也可通过 ACCESS_TOKEN 环境变量）")
    p.add_argument("--language", default=os.getenv("ASR_LANG", "zh"), help="ASR 语言代码")
    p.add_argument("--context", default="", help="ASR 上下文（专有名词，提升识别率）")
    p.add_argument("--speaker", default="", help="播放设备名（--list-devices 查看）")
    p.add_argument("--mic", default="", help="麦克风设备名（--list-devices 查看）")
    p.add_argument("--rate", type=int, default=16000, help="采样率，须为 16000")
    p.add_argument("--frames", type=int, default=512, help="每帧采样数，512≈32ms")
    p.add_argument("--gain-system", type=float, default=1.0, help="系统环回增益")
    p.add_argument("--gain-mic", type=float, default=0.7, help="麦克风增益（混音时建议 <1）")
    p.add_argument("--show-buffer", action="store_true", help="显示不稳定 buffer 文本")
    p.add_argument("--list-devices", action="store_true", help="列出音频设备后退出")
    return p.parse_args()


def platform_notice(source: str):
    import platform
    os_name = platform.system()
    if os_name == "Windows" or source == "mic":
        return
    if os_name == "Darwin":
        print("[平台提示] macOS 环回需 BlackHole：安装后把系统输出路由到 BlackHole，"
              "并用 --speaker \"BlackHole 2ch\" 指定。Web 会议可改用浏览器标签页采集。", flush=True)
    elif os_name == "Linux":
        print("[平台提示] Linux 环回需 PulseAudio/PipeWire monitor 源："
              "用 pactl list short sources 查名字，再用 --speaker <monitor源名> 指定。", flush=True)


def _await_capture(args, stream):
    """Prepare imports only. The controller supplies the final local port on start."""
    ensure_deps()
    # websockets resolves the client lazily. Importing it never opens a socket.
    getattr(websockets, "connect")
    from core import latency
    print("=== AUDIO PREPARED ===", flush=True)
    line = stream.readline(16)
    if not line:
        return False
    port = line[6:-1]
    if not (line.startswith(b"START ") and line.endswith(b"\n") and port.isdigit()
            and 1 <= int(port) <= 65535):
        raise SystemExit("无效的本地收音指令")
    args.url = f"ws://127.0.0.1:{int(port)}/asr?mode=full"
    return True


def main():
    args = parse_args()
    if args.prewarm:
        if not args.managed or args.list_devices or sys.platform != "win32":
            raise SystemExit("仅支持 Windows 桌面托管预热")
        if not _await_capture(args, sys.stdin.buffer):
            return
    if args.list_devices:
        ensure_deps(need_ws=False)
        list_devices()
        return
    platform_notice(args.source)
    if args.rate != 16000:
        print("[警告] 服务端要求 16 kHz，已强制使用 16000", flush=True)
        args.rate = 16000
    if not args.prewarm:
        ensure_deps(need_ws=True)
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    except RuntimeError as exc:
        sys.exit(f"[失败] {exc}")


if __name__ == "__main__":
    main()
