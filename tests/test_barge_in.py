"""Tests for P0-4 VAD immediate barge-in pause/cancel + false-trigger resume."""
from __future__ import annotations

import asyncio
import json
import math
from io import BytesIO
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
from PIL import Image

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER, SkydiveAppSession
from skydive_agent.audio.asr import ASREvent, MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.llm.client import LLMCallResult, LLMRequestCancelled


def _jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 180), (40, 80, 140)).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


class _ScriptedLLM:
    """Fake WS-like LLM: scripted fast/reflect plans, cancel_active raises LLMRequestCancelled in-flight."""

    def __init__(self, fast_plans: list[list[str]], reflect_plans: list[list[str]] | None = None):
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = 5.0
        self.fast_plans = fast_plans
        self.reflect_plans = reflect_plans or [["__completed__"]]
        self.fast_calls = 0
        self.reflect_calls = 0
        self.fast_waiting = asyncio.Event()
        self.reflect_waiting = asyncio.Event()
        self._current_cancel: asyncio.Event = asyncio.Event()
        self._active: dict[str, Any] = {}

    async def cancel_active(self, reason: str = "") -> list[str]:
        self._current_cancel.set()
        return ["fake-rid"]

    async def stream_fast_action(self, messages):
        self.fast_calls += 1
        self._current_cancel = asyncio.Event()
        self._active["fast"] = self.fast_calls
        plan = self.fast_plans[min(self.fast_calls - 1, len(self.fast_plans) - 1)]
        try:
            for step in plan:
                if step == "wait_cancel":
                    self.fast_waiting.set()
                    await self._current_cancel.wait()
                    raise LLMRequestCancelled("cancelled by test")
                yield step
        finally:
            self._active.pop("fast", None)

    async def reflect_low_thinking(self, messages) -> LLMCallResult:
        self.reflect_calls += 1
        self._current_cancel = asyncio.Event()
        self._active["reflect"] = self.reflect_calls
        plan = self.reflect_plans[min(self.reflect_calls - 1, len(self.reflect_plans) - 1)]
        try:
            for step in plan:
                if step == "wait_cancel":
                    self.reflect_waiting.set()
                    await self._current_cancel.wait()
                    raise LLMRequestCancelled("cancelled by test")
            plan_text = plan[0] if plan else "__completed__"
            content = (
                '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
                if plan_text == "__completed__" else plan_text
            )
            return LLMCallResult(content=content, elapsed_ms=3.0, usage={"prompt_tokens": 12, "completion_tokens": 4})
        finally:
            self._active.pop("reflect", None)

    async def aclose(self) -> None:
        return None


def _mk_runtime(tmp_path, llm: Any, *, fast_burst_max_steps: int = 1):
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.early_action_on_partial = False
    cfg.agent.reflect_mode = "always"
    cfg.agent.fast_burst_max_steps = fast_burst_max_steps
    exe = DryRunExecutor()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=exe)
    rt.update_frame(_jpeg(), 320, 180, label="screen")
    return rt, exe


async def _wait_for(pred, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if pred():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition not reached")


def test_barge_in_pause_cancels_fast_stream_and_resume_retries_without_stale_partial(tmp_path):
    async def run():
        llm = _ScriptedLLM([["cli", "wait_cancel"], ["click 2 2\n"]])
        rt, exe = _mk_runtime(tmp_path, llm)
        task = asyncio.create_task(rt.submit_text("do it", wait=True))
        await _wait_for(lambda: llm.fast_waiting.is_set())
        res = await rt.barge_in_pause("vad_speech_start")
        assert res["paused"] is True and res["rids"] == ["fake-rid"]
        await asyncio.sleep(0.02)
        assert rt._barge_paused is True
        assert rt._resume_event.is_set() is False  # action dispatch paused
        assert rt.resume_after_false_trigger("asr_filler_or_empty") is True
        out = await asyncio.wait_for(task, timeout=5)
        assert out["status"] == "completed"
        assert llm.fast_calls == 2  # retried once after false trigger
        # the interrupted "cli" partial was discarded; only the fresh generation executed
        assert [c.raw for c in exe.executed] == ["click 2 2"]
        assert rt._barge_paused is False

    asyncio.run(run())


def test_barge_in_after_executed_action_does_not_duplicate_on_resume(tmp_path):
    async def run():
        llm = _ScriptedLLM([["click 1 1\n", "wait_cancel"], ["SHOULD_NOT_RUN"]])
        # Burst cap > 1: only the barge_interrupted_step guard stops the burst and goes to reflection.
        rt, exe = _mk_runtime(tmp_path, llm, fast_burst_max_steps=5)
        task = asyncio.create_task(rt.submit_text("do it", wait=True))
        await _wait_for(lambda: len(exe.executed) >= 1 and llm.fast_waiting.is_set())
        await rt.barge_in_pause("vad_speech_start")
        await asyncio.sleep(0.02)
        rt.resume_after_false_trigger("asr_filler_or_empty")
        out = await asyncio.wait_for(task, timeout=5)
        assert out["status"] == "completed"
        assert llm.fast_calls == 1  # no regeneration -> no duplicate action
        assert len(exe.executed) == 1

    asyncio.run(run())


def test_barge_in_during_reflect_retries_without_memory_duplication(tmp_path):
    async def run():
        llm = _ScriptedLLM([["click 1 1\n"]], [["wait_cancel"], ["__completed__"]])
        rt, exe = _mk_runtime(tmp_path, llm)
        task = asyncio.create_task(rt.submit_text("do it", wait=True))
        await _wait_for(lambda: llm.reflect_waiting.is_set())
        await rt.barge_in_pause("vad_speech_start")
        await asyncio.sleep(0.02)
        assert rt._barge_paused is True
        rt.resume_after_false_trigger("asr_filler_or_empty")
        out = await asyncio.wait_for(task, timeout=5)
        assert out["status"] == "completed"
        assert llm.reflect_calls == 2
        assert len(exe.executed) == 1
        dumped = json.dumps(rt.memory.messages(), ensure_ascii=False)
        assert "interrupted by user" not in dumped

    asyncio.run(run())


def test_real_user_input_aborts_paused_task(tmp_path):
    async def run():
        llm = _ScriptedLLM([["cli", "wait_cancel"], ["click 9 9\n"]])
        rt, exe = _mk_runtime(tmp_path, llm)
        await rt.submit_text("old goal", wait=False)
        task = rt._active_task
        assert task is not None
        await _wait_for(lambda: llm.fast_waiting.is_set())
        await rt.barge_in_pause("vad_speech_start")
        await asyncio.sleep(0.02)
        await rt.stop_current("superseded_by_new_input")  # what submit_text does for real new input
        got = await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)
        assert isinstance(got[0], asyncio.CancelledError)
        assert rt._state == "idle"
        assert rt._barge_paused is False and rt._barge_resume_ev is None
        assert exe.executed == []  # interrupted generation never executed anything
        assert llm.fast_calls == 1  # never retried the paused old task

    asyncio.run(run())


# ---- session wiring: VAD speech_start triggers barge_in_pause; filler ASR resumes ----
class _Tone:
    def __init__(self, seconds: float, freq: float = 440.0, amp: int = 12000, rate: int = 24000):
        n = int(rate * seconds)
        t = np.arange(n, dtype=np.float32) / rate
        self.pcm = (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.int16).tobytes()

    @staticmethod
    def silence(seconds: float, rate: int = 24000) -> bytes:
        return b"\x00\x00" * int(rate * seconds)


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

    def open_live_stream(self, rate: int):
        s = _FakeLiveStream()
        self.streams.append(s)
        return s

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        return ASREvent(text="fallback", is_final=True, elapsed_ms=1.0)


class _FakeWSOut:
    def __init__(self):
        self.sent: list[dict] = []

    async def send_text(self, payload: str):
        self.sent.append(json.loads(payload))


def test_session_speech_start_triggers_barge_pause_and_filler_resumes(tmp_path):
    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy", sample_rate=16000, start_ms=90, hangover_ms=150, frame_ms=30))
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.auto_capture_screen = False
        cfg.agent.early_action_on_partial = False
        fake_asr = _FakeLiveASR()
        base_runtime = SkyDiveRuntime(cfg, llm=object(), asr=fake_asr)
        session = SkydiveAppSession(_FakeWSOut(), base_runtime)
        runtime = session.runtime  # sessions build their own scoped runtime
        runtime.barge_in_pause = AsyncMock(return_value={"paused": True, "rids": ["r1"]})
        runtime.resume_after_false_trigger = MagicMock(return_value=True)
        runtime._state = "running"

        audio = _Tone(0.18).pcm + _Tone.silence(0.24)
        step = int(24000 * 0.04) * 2
        for i in range(0, len(audio), step):
            await session.handle_binary(MEDIA_HEADER.pack(2, i / 24000.0, i // step + 1) + audio[i : i + step])
            await asyncio.sleep(0)
        await asyncio.sleep(0.02)
        runtime.barge_in_pause.assert_awaited_once()
        args, _ = runtime.barge_in_pause.call_args
        assert args[0] == "vad_speech_start"

        stream = fake_asr.streams[0]
        assert stream.finished is True
        await stream.q.put(ASREvent(text="Yeah.", is_final=True, elapsed_ms=30.0))
        await stream.q.put(None)
        await asyncio.sleep(0.05)
        runtime.resume_after_false_trigger.assert_called_once_with("asr_filler_or_empty")

    asyncio.run(run())
