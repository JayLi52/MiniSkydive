"""Tests for P0-7/P0-6 lightweight prefix-sharing reflect + full-reflect fallback."""
from __future__ import annotations

import asyncio
from io import BytesIO
from typing import Any

from PIL import Image

import time

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.reflector import PostActionReflector
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, ContextConfig
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult, ScreenFrame


class _ReflectLLM:
    def __init__(self, *, light: str, full: str = '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'):
        self.light = light
        self.full = full
        self.light_calls = 0
        self.full_calls = 0

    async def reflect_lightweight(self, messages):
        self.light_calls += 1
        return LLMCallResult(content=self.light, elapsed_ms=5.0, usage={"prompt_tokens": 10, "cached_tokens": 9, "completion_tokens": 2})

    async def reflect_low_thinking(self, messages):
        self.full_calls += 1
        return LLMCallResult(content=self.full, elapsed_ms=50.0, usage={"prompt_tokens": 10, "cached_tokens": 0, "completion_tokens": 4})


def test_reflector_lightweight_success_does_not_call_full():
    llm = _ReflectLLM(light='```json\n{"task_completed": true, "should_continue": false, "next_action_plan": ""}\n```')
    reflector = PostActionReflector(llm)  # type: ignore[arg-type]
    memory = SharedKVCacheMemory32K("sys", ContextConfig())

    async def run():
        return await reflector.evaluate(
            goal="g", step=1, action_results=[], memory=memory,
            post_action_frame=None, history_path="/tmp/h.txt", lightweight=True,
        )

    rep = asyncio.run(run())
    assert rep.decision.task_completed is True
    assert llm.light_calls == 1 and llm.full_calls == 0
    roles = [m["role"] for m in memory.messages()]
    assert roles == ["system", "user", "assistant"]


def test_reflector_lightweight_invalid_json_falls_back_to_full_without_duplicating_memory():
    llm = _ReflectLLM(
        light="I believe the task is complete.",
        full='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
    )
    reflector = PostActionReflector(llm)  # type: ignore[arg-type]
    memory = SharedKVCacheMemory32K("sys", ContextConfig())

    async def run():
        return await reflector.evaluate(
            goal="g", step=1, action_results=[], memory=memory,
            post_action_frame=None, history_path="/tmp/h.txt", lightweight=True,
        )

    rep = asyncio.run(run())
    assert rep.decision.task_completed is True
    assert llm.light_calls == 1 and llm.full_calls == 1
    msgs = memory.messages()
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    dumped = str(msgs)
    assert "I believe the task is complete." not in dumped
    assert "interrupted by user" not in dumped


def _jpeg(color=(30, 60, 90)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 180), color).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


class _AgentLLM:
    def __init__(self, fast_plan: list[str], reflect_content: str):
        self.fast_plan = fast_plan
        self.reflect_content = reflect_content
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = 1.0
        self.light_calls = 0
        self.full_calls = 0

    async def stream_fast_action(self, messages):
        for chunk in self.fast_plan:
            yield chunk

    async def reflect_lightweight(self, messages):
        self.light_calls += 1
        return LLMCallResult(content=self.reflect_content, elapsed_ms=4.0, usage={"prompt_tokens": 10, "completion_tokens": 2})

    async def reflect_low_thinking(self, messages):
        self.full_calls += 1
        return LLMCallResult(content=self.reflect_content, elapsed_ms=40.0, usage={"prompt_tokens": 10, "completion_tokens": 4})

    async def aclose(self):
        return None


def _mk_runtime(tmp_path, llm, *, reflect_fast_accept=False, frame_provider=None, executor=None, fast_burst_max_steps=1):
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.early_action_on_partial = False
    cfg.agent.reflect_mode = "always"
    cfg.agent.reflect_lightweight = True
    cfg.agent.reflect_fast_accept = reflect_fast_accept
    cfg.agent.fast_burst_max_steps = fast_burst_max_steps
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=executor or DryRunExecutor(), frame_provider=frame_provider)
    rt.update_frame(_jpeg(), 320, 180, label="screen")
    return rt


def test_runtime_uses_lightweight_reflect_for_ok_and_full_for_unfinished_burst(tmp_path):
    completed_json = '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
    paused_json = '{"task_completed": false, "should_continue": false, "next_action_plan": ""}'

    async def run_ok():
        llm = _AgentLLM(["click 1 1\n", "done \"ok\"\n"], completed_json)
        rt = _mk_runtime(tmp_path / "ok", llm)
        res = await rt.submit_text("do it", wait=True)
        return res, llm

    res, llm = asyncio.run(run_ok())
    assert res["status"] == "completed"
    assert llm.light_calls == 1 and llm.full_calls == 0

    async def run_full():
        # burst cap reached without explicit done -> hit_burst_cap -> full reflect
        llm2 = _AgentLLM(["click 1 1\n"], paused_json)
        rt2 = _mk_runtime(tmp_path / "full", llm2)
        res2 = await rt2.submit_text("do it", wait=True)
        return res2, llm2

    res2, llm2 = asyncio.run(run_full())
    assert res2["status"] == "paused"
    assert llm2.full_calls == 1 and llm2.light_calls == 0


def _changed_provider(color=(220, 200, 40)):
    """First capture returns the initial dark frame; later captures return a visibly changed frame."""
    calls = {"n": 0}

    def provider(seq: int) -> ScreenFrame:
        n = calls["n"]
        calls["n"] += 1
        jpeg = _jpeg() if n == 0 else _jpeg(color)
        return ScreenFrame(jpeg_bytes=jpeg, width=320, height=180, seq=seq, ts=time.time() + 10.0)

    return provider


def _fake_ax_snapshot_factory(monkeypatch, *, changing: bool = True):
    """Patch ax_probe.focus_snapshot to simulate a confirmed (or unchanging) focus read-back."""
    from skydive_agent.actions import ax_probe

    state = {"n": 0}

    def _snap():
        state["n"] += 1
        label = f"Win|AXButton|state-{state['n']}" if changing else "Win|AXButton|state-0"
        return {
            "ok": True,
            "app": {"pid": 1, "name": "Test", "bundle_id": "test"},
            "window_title": "Win",
            "focus_label": label,
            "element": {"role": "AXButton", "subrole": None, "title": None, "description": None,
                        "value": None, "placeholder": None, "secure": False, "enabled": True, "value_len": None},
            "elapsed_ms": 0.1,
        }

    monkeypatch.setattr(ax_probe, "focus_snapshot", _snap)


def test_runtime_fast_accept_skips_llm_reflect_after_visible_ok_action(tmp_path, monkeypatch):
    completed_json = '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
    _fake_ax_snapshot_factory(monkeypatch, changing=True)

    async def run():
        llm = _AgentLLM(["click 1 1\n", 'done "ok"\n'], completed_json)
        rt = _mk_runtime(tmp_path, llm, reflect_fast_accept=True, frame_provider=_changed_provider())
        res = await rt.submit_text("click button", wait=True)
        return res, llm

    res, llm = asyncio.run(run())
    assert res["status"] == "completed"
    assert llm.light_calls == 0 and llm.full_calls == 0
    assert res["steps"][0]["reflection"] is None


def test_runtime_fast_accept_rejects_visible_change_without_confirmed_evidence(tmp_path, monkeypatch):
    """Phase 1: visible screen change alone must NEVER skip the LLM reflect (requires confirmed)."""
    completed_json = '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
    _fake_ax_snapshot_factory(monkeypatch, changing=False)

    async def run():
        llm = _AgentLLM(["click 1 1\n", 'done "ok"\n'], completed_json)
        rt = _mk_runtime(tmp_path, llm, reflect_fast_accept=True, frame_provider=_changed_provider())
        res = await rt.submit_text("click button", wait=True)
        return res, llm

    res, llm = asyncio.run(run())
    assert res["status"] == "completed"
    assert llm.light_calls == 1 and llm.full_calls == 0
    step_actions = res["steps"][0]["actions"]
    assert any(a.get("effect") in ("visible_change", "unverifiable") for a in step_actions)


def test_runtime_fast_accept_requires_visible_screen_change(tmp_path):
    completed_json = '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
    same = _jpeg()

    def same_provider(seq: int) -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=same, width=320, height=180, seq=seq, ts=time.time() + 10.0)

    async def run():
        llm = _AgentLLM(["click 1 1\n", 'done "ok"\n'], completed_json)
        rt = _mk_runtime(tmp_path, llm, reflect_fast_accept=True, frame_provider=same_provider)
        res = await rt.submit_text("click button", wait=True)
        return res, llm

    res, llm = asyncio.run(run())
    assert res["status"] == "completed"
    assert llm.light_calls == 1 and llm.full_calls == 0


def test_runtime_fast_accept_disabled_or_failed_action_keeps_reflect(tmp_path):
    completed_json = '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
    paused_json = '{"task_completed": false, "should_continue": false, "next_action_plan": ""}'

    async def run_disabled():
        llm = _AgentLLM(["click 1 1\n", 'done "ok"\n'], completed_json)
        rt = _mk_runtime(tmp_path / "disabled", llm, reflect_fast_accept=False, frame_provider=_changed_provider((230, 50, 50)))
        res = await rt.submit_text("click button", wait=True)
        return res, llm

    res, llm = asyncio.run(run_disabled())
    assert res["status"] == "completed" and llm.light_calls == 1 and llm.full_calls == 0

    class _FailExecutor:
        async def execute(self, cmd, frame):
            return ActionResult(command=cmd, ok=False, error="boom", elapsed_ms=1.0)

    async def run_failed():
        llm = _AgentLLM(["click 1 1\n", 'done "ok"\n'], paused_json)
        rt = _mk_runtime(
            tmp_path / "failed", llm, reflect_fast_accept=True,
            frame_provider=_changed_provider((230, 50, 50)), executor=_FailExecutor(),
        )
        res = await rt.submit_text("click button", wait=True)
        return res, llm

    res2, llm2 = asyncio.run(run_failed())
    assert res2["status"] == "paused" and llm2.full_calls == 1 and llm2.light_calls == 0


def test_runtime_fast_accept_works_for_multistep_click_then_done(tmp_path, monkeypatch):
    completed_json = '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
    _fake_ax_snapshot_factory(monkeypatch, changing=True)

    class _TwoTurnLLM(_AgentLLM):
        def __init__(self):
            super().__init__([], completed_json)
            self.turns = iter(["click 1 1\n", 'done "ok"\n'])

        async def stream_fast_action(self, messages):
            for chunk in next(self.turns):
                yield chunk

    async def run():
        llm = _TwoTurnLLM()
        rt = _mk_runtime(
            tmp_path, llm, reflect_fast_accept=True,
            frame_provider=_changed_provider(), fast_burst_max_steps=3,
        )
        res = await rt.submit_text("click button", wait=True)
        return res, llm

    res, llm = asyncio.run(run())
    assert res["status"] == "completed"
    assert llm.light_calls == 0 and llm.full_calls == 0
    assert all(s["reflection"] is None for s in res["steps"])


def test_reflect_reuses_unchanged_frame_without_duplicate_image(tmp_path):
    completed_json = '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
    same = _jpeg()

    def same_provider(seq: int) -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=same, width=320, height=180, seq=seq, ts=time.time() + 10.0)

    class _CaptureReflectLLM(_AgentLLM):
        def __init__(self):
            super().__init__(["click 1 1\n", 'done "ok"\n'], completed_json)
            self.light_messages: list[list[dict]] = []

        async def reflect_lightweight(self, messages):
            self.light_messages.append(messages)
            return await super().reflect_lightweight(messages)

    async def run(reuse: bool):
        llm = _CaptureReflectLLM()
        rt = _mk_runtime(tmp_path / f"reuse-{reuse}", llm, frame_provider=same_provider)
        rt.cfg.agent.reflect_reuse_unchanged_frame = reuse
        res = await rt.submit_text("click button", wait=True)
        return res, llm

    res, llm = asyncio.run(run(True))
    assert res["status"] == "completed"
    assert llm.light_calls == 1 and len(llm.light_messages) == 1
    last = llm.light_messages[0][-1]
    assert isinstance(last["content"], str)
    assert "Screen unchanged since previously attached screenshot seq=" in last["content"]
    # reflect.start records images=0 / image_skipped=True
    steps = res["steps"]
    assert steps and steps[0]["reflection"] is not None

    res2, llm2 = asyncio.run(run(False))
    assert res2["status"] == "completed" and llm2.light_calls == 1
    last2 = llm2.light_messages[0][-1]
    assert isinstance(last2["content"], list)
    assert any(p.get("type") == "image_url" for p in last2["content"])
