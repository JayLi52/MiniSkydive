"""Tests for P0-2 persistent per-utterance cloud ASR streaming (ws mode)."""
from __future__ import annotations

import asyncio
import json
import math
from unittest.mock import AsyncMock

import numpy as np
import pytest

from skydive_agent.api.skydive_session import MEDIA_HEADER, SkydiveAppSession
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import ASREvent, ASRConfig, DynamicASR, WebSocketLiveASRStream
from skydive_agent.config import AppConfig, VADConfig


def _tone_pcm24k(seconds: float, freq: float = 440.0, amp: int = 12000) -> bytes:
    n = int(24000 * seconds)
    t = np.arange(n, dtype=np.float32) / 24000.0
    sig = (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.int16)
    return sig.tobytes()


def _silence_pcm24k(seconds: float) -> bytes:
    return np.zeros(int(24000 * seconds), dtype=np.int16).tobytes()


class _FakeBridgeWS:
    """Fake websockets server side for WebSocketLiveASRStream."""

    def __init__(self, replies: list[dict] | None = None, reply_after_eof: list[dict] | None = None):
        self.sent: list[object] = []
        self.closed = False
        self._replies = list(replies or [])
        self._after_eof = list(reply_after_eof or [])
        self._q: asyncio.Queue[str | None] = asyncio.Queue()
        for r in self._replies:
            self._q.put_nowait(json.dumps(r))
        self._eof_seen = False

    async def send(self, data):
        self.sent.append(data)
        if isinstance(data, str):
            try:
                if json.loads(data).get("type") == "eof":
                    self._eof_seen = True
                    for r in self._after_eof:
                        self._q.put_nowait(json.dumps(r))
                    self._q.put_nowait(None)
            except Exception:
                pass

    def __aiter__(self):
        return self

    async def __anext__(self):
        v = await self._q.get()
        if v is None:
            raise StopAsyncIteration
        return v

    async def close(self):
        self.closed = True
        self._q.put_nowait(None)


def test_websocket_live_stream_reuses_one_connection_for_partials_and_final():
    ws = _FakeBridgeWS(
        replies=[{"text": "打开", "is_final": False}],
        reply_after_eof=[
            {"text": "打开计算器", "is_final": False},
            {"text": "打开计算器。", "is_final": True},
        ],
    )
    connected: list[str] = []

    async def fake_connect(url: str, headers: dict):
        connected.append(url)
        return ws

    async def run():
        cfg = ASRConfig(mode="ws", endpoint="ws://127.0.0.1:8090", model="fun-asr-realtime")
        stream = WebSocketLiveASRStream(cfg, 16000, connect=fake_connect)
        stream.start()
        stream.push(b"\x01\x00" * 160)
        stream.push(b"\x02\x00" * 160)
        stream.finish()
        events = [ev async for ev in stream.events()]
        await stream.aclose()
        return stream, events

    stream, events = asyncio.run(run())
    assert len(connected) == 1 and "sample_rate=16000" in connected[0]
    # 2 audio frames + 1 eof on the SAME connection
    assert ws.sent[0] == b"\x01\x00" * 160 and ws.sent[1] == b"\x02\x00" * 160
    assert json.loads(ws.sent[2]) == {"type": "eof"}
    assert [e.text for e in events] == ["打开", "打开计算器", "打开计算器。"]
    assert [e.is_final for e in events] == [False, False, True]
    assert events[-1].elapsed_ms >= 0
    assert stream.error is None


def test_websocket_live_stream_surfaces_error_frame():
    ws = _FakeBridgeWS(replies=[{"error": "model unavailable"}])

    async def fake_connect(url: str, headers: dict):
        return ws

    async def run():
        cfg = ASRConfig(mode="ws", endpoint="ws://127.0.0.1:8090", model="fun-asr-realtime")
        stream = WebSocketLiveASRStream(cfg, 16000, connect=fake_connect)
        stream.start()
        stream.push(b"\x00\x00" * 160)
        events = [ev async for ev in stream.events()]
        return stream, events

    stream, events = asyncio.run(run())
    assert events == []
    assert stream.error == "model unavailable"


def test_dynamic_asr_open_live_stream_only_in_ws_mode(monkeypatch):
    local = DynamicASR(ASRConfig(mode="local"))
    assert local.open_live_stream(16000) is None

    created = {}

    class _FakeStream:
        def __init__(self, cfg, rate):
            created["cfg"] = cfg
            created["rate"] = rate

        def start(self):
            created["started"] = True

    monkeypatch.setattr("skydive_agent.audio.asr.WebSocketLiveASRStream", _FakeStream)
    dyn = DynamicASR(ASRConfig(mode="ws", endpoint="ws://127.0.0.1:8090", model="fun-asr-realtime"))
    stream = dyn.open_live_stream(16000)
    assert isinstance(stream, _FakeStream)
    assert created["started"] is True and created["rate"] == 16000


class _FakeWSOut:
    def __init__(self):
        self.sent: list[dict] = []

    async def send_text(self, payload: str):
        self.sent.append(json.loads(payload))


class _FakeLiveStream:
    def __init__(self):
        self.chunks: list[bytes] = []
        self.finished = False
        self.aborted = False
        self.error = None
        self.closed = False
        self.q: asyncio.Queue[ASREvent | None] = asyncio.Queue()

    def push(self, pcm: bytes) -> None:
        self.chunks.append(bytes(pcm))

    def finish(self) -> None:
        self.finished = True

    def abort(self) -> None:
        self.aborted = True
        self.error = "aborted"

    async def events(self):
        while True:
            ev = await self.q.get()
            if ev is None:
                return
            yield ev

    async def aclose(self) -> None:
        self.closed = True


class _FakeLiveASR:
    name = "ws:fake"

    def __init__(self):
        self.streams: list[_FakeLiveStream] = []
        self.transcribe_calls = 0

    def open_live_stream(self, rate: int):
        s = _FakeLiveStream()
        self.streams.append(s)
        return s

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        self.transcribe_calls += 1
        return ASREvent(text="fallback should not be used", is_final=True, elapsed_ms=1.0)


def test_session_uses_single_live_stream_per_utterance(tmp_path):
    async def run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy", sample_rate=16000, start_ms=90, hangover_ms=200, frame_ms=30)
        )
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.dry_run = True
        cfg.agent.auto_capture_screen = False
        cfg.agent.early_action_on_partial = False

        fake_asr = _FakeLiveASR()
        runtime = SkyDiveRuntime(cfg, llm=object(), asr=fake_asr)
        ws = _FakeWSOut()
        session = SkydiveAppSession(ws, runtime)
        session._start_task = AsyncMock()

        # 300ms tone (24 kHz) -> speech_start + chunks, then 300ms silence -> speech_end
        audio = _tone_pcm24k(0.30) + _silence_pcm24k(0.30)
        step = int(24000 * 0.04) * 2  # 40ms chunks
        seq = 0
        for i in range(0, len(audio), step):
            seq += 1
            await session.handle_binary(MEDIA_HEADER.pack(2, i / 24000.0, seq) + audio[i : i + step])
            await asyncio.sleep(0)

        assert len(fake_asr.streams) == 1, "one utterance must open exactly ONE cloud ASR stream"
        stream = fake_asr.streams[0]
        assert len(stream.chunks) >= 5  # incremental PCM pushed while speaking
        assert stream.finished is True  # eof sent on speech_end
        assert fake_asr.transcribe_calls == 0  # legacy per-partial/final transcribe path not used

        await asyncio.sleep(0.01)
        await stream.q.put(ASREvent(text="打开计算", is_final=False, elapsed_ms=10.0))
        await asyncio.sleep(0.01)
        await stream.q.put(ASREvent(text="打开计算器", is_final=True, elapsed_ms=25.0))
        await stream.q.put(None)
        await asyncio.sleep(0.05)

        transcripts = [e for e in ws.sent if e["type"] == "live.transcript"]
        assert any(t["data"]["text"] == "打开计算" and t["data"]["final"] is False for t in transcripts)
        assert any(t["data"]["text"] == "打开计算器" and t["data"]["final"] is True for t in transcripts)
        session._start_task.assert_awaited_once()
        args, kwargs = session._start_task.call_args
        assert args[0] == "打开计算器" and kwargs.get("source") == "voice"
        assert stream.closed is True

    asyncio.run(run())


def test_session_discard_aborts_live_stream(tmp_path):
    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy", sample_rate=16000, start_ms=90, hangover_ms=200))
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.auto_capture_screen = False
        fake_asr = _FakeLiveASR()
        runtime = SkyDiveRuntime(cfg, llm=object(), asr=fake_asr)
        session = SkydiveAppSession(_FakeWSOut(), runtime)
        await session.handle_binary(MEDIA_HEADER.pack(2, 0.0, 1) + _tone_pcm24k(0.15))
        await asyncio.sleep(0)
        assert len(fake_asr.streams) == 1
        stream = fake_asr.streams[0]
        session._discard_pending_speech()
        await asyncio.sleep(0.02)
        assert stream.aborted is True
        assert session._live_asr_stream is None

    asyncio.run(run())


def test_session_live_stream_error_surfaces_audio_error_and_keeps_text_input(tmp_path):
    """Cloud ASR stream failure must clearly notify the client (text input stays usable)."""

    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy", sample_rate=16000, start_ms=90, hangover_ms=150))
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.auto_capture_screen = False
        fake_asr = _FakeLiveASR()
        runtime = SkyDiveRuntime(cfg, llm=object(), asr=fake_asr)
        ws = _FakeWSOut()
        session = SkydiveAppSession(ws, runtime)

        await session.handle_binary(MEDIA_HEADER.pack(2, 0.0, 1) + _tone_pcm24k(0.15))
        await asyncio.sleep(0)
        for i in range(4):
            await session.handle_binary(MEDIA_HEADER.pack(2, 0.2 + i * 0.04, 2 + i) + _silence_pcm24k(0.04))
            await asyncio.sleep(0)
        stream = fake_asr.streams[0]
        assert stream.finished is True
        stream.error = "connection refused"
        await stream.q.put(None)
        await asyncio.sleep(0.05)

        errs = [e for e in ws.sent if e["type"] == "error" and e["data"].get("code") == "audio"]
        assert errs and "Cloud ASR unavailable" in errs[0]["data"]["message"]
        assert session._live_asr_stream is None

    asyncio.run(run())
