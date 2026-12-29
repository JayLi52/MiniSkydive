"""Tests for P0-7/P0-6 lightweight prefix-sharing reflect + full-reflect fallback."""
from __future__ import annotations

import asyncio
from io import BytesIO
from typing import Any

from PIL import Image

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.reflector import PostActionReflector
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, ContextConfig
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.llm.client import LLMCallResult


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


def _jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 180), (30, 60, 90)).save(buf, format="JPEG", quality=75)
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


def _mk_runtime(tmp_path, llm):
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.early_action_on_partial = False
    cfg.agent.reflect_mode = "always"
    cfg.agent.reflect_lightweight = True
    cfg.agent.fast_burst_max_steps = 1
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=DryRunExecutor())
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
