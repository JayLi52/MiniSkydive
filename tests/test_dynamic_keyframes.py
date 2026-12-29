"""Tests for dynamic keyframe visual history (visual-history A/B winner)."""
from __future__ import annotations

import asyncio
import time
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


def _jpeg(color=(30, 60, 90)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 180), color).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


class _ScriptedLLM:
    def __init__(self, turns: list[str]):
        self._turns = iter(turns)
        self.calls: list[list[dict[str, Any]]] = []
        self.reflect_calls = 0
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = 1.0

    async def stream_fast_action(self, messages):
        self.calls.append(messages)
        text = next(self._turns, 'done "ok"\n')
        yield text

    async def reflect_lightweight(self, messages):
        self.reflect_calls += 1
        return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
                             elapsed_ms=1.0, usage={"prompt_tokens": 10, "completion_tokens": 2})

    async def reflect_low_thinking(self, messages):
        self.reflect_calls += 1
        return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
                             elapsed_ms=2.0, usage={"prompt_tokens": 10, "completion_tokens": 2})

    async def aclose(self):
        return None


def _mk_runtime(tmp_path, llm, *, frame_provider, dynamic=True):  # tmp_path: Path | str
    cfg = AppConfig()
    cfg.context.runs_dir = str(Path(tmp_path) / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.early_action_on_partial = False
    cfg.agent.reflect_mode = "always"
    cfg.agent.reflect_lightweight = True
    cfg.agent.reflect_fast_accept = False
    cfg.agent.dynamic_keyframes = dynamic
    cfg.agent.fast_burst_max_steps = 3
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=DryRunExecutor(), frame_provider=frame_provider)
    rt.update_frame(_jpeg(), 320, 180, label="screen")
    return rt


def _n_images(messages: list[dict[str, Any]]) -> int:
    n = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            n += sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")
    return n


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            content = m.get("content")
            if isinstance(content, str):
                return content
            return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def test_select_keyframes_skips_duplicate_attaches_changed():
    llm = _ScriptedLLM([])
    rt = _mk_runtime("tmp_unit", llm, frame_provider=lambda seq: None, dynamic=True)
    f1 = ScreenFrame(jpeg_bytes=_jpeg((30, 60, 90)), width=320, height=180, seq=1, ts=1.0)
    f2_dup = ScreenFrame(jpeg_bytes=_jpeg((30, 60, 90)), width=320, height=180, seq=2, ts=2.0)
    f3_changed = ScreenFrame(jpeg_bytes=_jpeg((220, 200, 40)), width=320, height=180, seq=3, ts=3.0)
    p, e, skipped = rt._select_keyframes([f1], None)
    assert p is f1 and e == [] and skipped == []
    p, e, skipped = rt._select_keyframes([f2_dup], f1)
    assert p is None and e == [] and skipped == [f2_dup]
    p, e, skipped = rt._select_keyframes([f3_changed], f1)
    assert p is f3_changed and e == [] and skipped == []
    # disabled -> legacy behaviour attaches the duplicate
    rt.cfg.agent.dynamic_keyframes = False
    p, e, skipped = rt._select_keyframes([f2_dup], f1)
    assert p is f2_dup and skipped == []


def test_runtime_skips_unchanged_post_action_screenshots(tmp_path):
    same = _jpeg((30, 60, 90))

    def provider(seq: int) -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=same, width=320, height=180, seq=seq, ts=time.time() + 10.0)

    async def run():
        llm = _ScriptedLLM(["click 1 1\n", "click 2 2\n", 'done "ok"\n'])
        rt = _mk_runtime(tmp_path / "skip", llm, frame_provider=provider, dynamic=True)
        res = await rt.submit_text("click things", wait=True)
        return res, llm

    res, llm = asyncio.run(run())
    assert res["status"] == "completed"
    assert len(llm.calls) == 3
    imgs = [_n_images(c) for c in llm.calls]
    assert imgs[0] == 1                 # initial frame attached
    assert imgs[1] == 1 and imgs[2] == 1  # unchanged post-action frames skipped
    assert "Screen unchanged since previously attached screenshot" in _last_user_text(llm.calls[1])
    assert "Screen unchanged since previously attached screenshot" in _last_user_text(llm.calls[2])


def test_runtime_attaches_changed_keyframes(tmp_path):
    colors = iter([(30, 60, 90), (220, 200, 40), (30, 160, 60), (30, 60, 90)])

    def provider(seq: int) -> ScreenFrame:
        try:
            color = next(colors)
        except StopIteration:
            color = (30, 60, 90)
        return ScreenFrame(jpeg_bytes=_jpeg(color), width=320, height=180, seq=seq, ts=time.time() + 10.0)

    async def run():
        llm = _ScriptedLLM(["click 1 1\n", "click 2 2\n", 'done "ok"\n'])
        rt = _mk_runtime(tmp_path / "changed", llm, frame_provider=provider, dynamic=True)
        res = await rt.submit_text("click things", wait=True)
        return res, llm

    res, llm = asyncio.run(run())
    assert res["status"] == "completed"
    imgs = [_n_images(c) for c in llm.calls]
    assert imgs == [1, 2, 3]
    assert "Screen unchanged" not in _last_user_text(llm.calls[1])


def test_runtime_dynamic_keyframes_can_be_disabled(tmp_path):
    same = _jpeg((30, 60, 90))

    def provider(seq: int) -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=same, width=320, height=180, seq=seq, ts=time.time() + 10.0)

    async def run():
        llm = _ScriptedLLM(["click 1 1\n", "click 2 2\n", 'done "ok"\n'])
        rt = _mk_runtime(tmp_path / "off", llm, frame_provider=provider, dynamic=False)
        res = await rt.submit_text("click things", wait=True)
        return res, llm

    res, llm = asyncio.run(run())
    assert res["status"] == "completed"
    imgs = [_n_images(c) for c in llm.calls]
    assert imgs == [1, 2, 3]
    assert "Screen unchanged" not in _last_user_text(llm.calls[1])
