"""Tests for P2 cloud fallback routing on the WS transport (DashScope / Bailian)."""
from __future__ import annotations

import asyncio
import json

import pytest

from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import LLMCallResult, LLMRequestCancelled, UnifiedDualModeLLM
from skydive_agent.llm.ws_client import WsDualModeLLM


class _FakeWS:
    def __init__(self, frames_by_type=None):
        self.frames_by_type = frames_by_type or {}
        self.sent = []
        self.closed = False
        self._incoming = asyncio.Queue()

    async def push(self, frame):
        self._incoming.put_nowait(json.dumps(frame))

    async def send(self, data):
        msg = json.loads(data)
        self.sent.append(msg)
        rid = msg.get("rid")
        for fr in self.frames_by_type.get(msg.get("type"), []):
            if rid is not None:
                fr = {**fr, "rid": rid}
            await self.push(fr)

    def __aiter__(self):
        return self

    async def __anext__(self):
        v = await self._incoming.get()
        if v is None:
            raise StopAsyncIteration
        return v

    async def close(self):
        self.closed = True
        self._incoming.put_nowait(None)


def _fb_cfg(**kw):
    base = dict(
        transport="ws_session",
        ws_session_url="ws://127.0.0.1:9",
        fallback_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        fallback_model="qwen4-max",
        fallback_cooldown_s=60.0,
        api_key_value="ecs-token",
        fallback_api_key_value="fb-key",
        action_max_tokens=32,
        reflect_max_tokens=64,
    )
    base.update(kw)
    return LLMConfig(**base)


def test_dashscope_payload_builders_use_enable_thinking(monkeypatch):
    monkeypatch.delenv("SKYDIVE_FALLBACK_API_TOKEN", raising=False)
    monkeypatch.delenv("SKYDIVE_FALLBACK_API_KEY", raising=False)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dash-key")
    llm = UnifiedDualModeLLM(LLMConfig(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen4-max", api_key_value="k", dialect="qwen4",
        action_max_tokens=16, reflect_max_tokens=32,
    ))
    msgs = [{"role": "user", "content": "hi"}]
    fast = llm.build_fast_action_payload(msgs)
    assert fast.get("enable_thinking") is False
    assert "chat_template_kwargs" not in fast
    light = llm.build_low_reflect_payload(msgs, lightweight=True)
    assert light.get("enable_thinking") is False
    assert "chat_template_kwargs" not in light and "response_format" not in light
    full = llm.build_low_reflect_payload(msgs, lightweight=False)
    assert full.get("enable_thinking") is True
    assert full.get("response_format") == {"type": "json_object"}
    # fallback key resolution + ignore_env isolation
    cfg = LLMConfig(api_key_value="", api_key_ignore_env=True,
                    fallback_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
    assert cfg.fallback_api_key() == "dash-key"
    assert cfg.api_key() is None


def test_ws_fallback_stream_on_connect_failure_then_cooldown(monkeypatch):
    connect_calls = {"n": 0}

    async def fake_connect(url, **kwargs):
        connect_calls["n"] += 1
        raise ConnectionRefusedError("ecs down")

    fb_calls = {"n": 0}

    async def fake_fb_stream(self, messages):
        fb_calls["n"] += 1
        self.last_usage = {"prompt_tokens": 11, "completion_tokens": 3,
                           "prompt_tokens_details": {"cached_tokens": 2}}
        self.last_ttft_ms = 12.0
        yield "click 1 2\n"

    monkeypatch.setattr("skydive_agent.llm.ws_client.websockets.connect", fake_connect)
    monkeypatch.setattr("skydive_agent.llm.client.UnifiedDualModeLLM.stream_fast_action", fake_fb_stream)

    async def run():
        llm = WsDualModeLLM(_fb_cfg(), session_id="s1")
        chunks1 = [c async for c in llm.stream_fast_action([{"role": "user", "content": "x"}])]
        route1, usage1, ttft1 = llm.last_route, dict(llm.last_usage), llm.last_ttft_ms
        fb = llm._get_fallback()
        fb_info = {
            "base_url": fb.cfg.base_url,
            "model": fb.cfg.model,
            "api_key": fb.cfg.api_key(),
            "ignore_env": fb.cfg.api_key_ignore_env,
            "dedup_checked": fb._dedup_checked,
        }
        chunks2 = [c async for c in llm.stream_fast_action([{"role": "user", "content": "y"}])]
        route2 = llm.last_route
        await llm.aclose()
        return chunks1, route1, usage1, ttft1, chunks2, route2, fb_info

    chunks1, route1, usage1, ttft1, chunks2, route2, fb_info = asyncio.run(run())
    assert chunks1 == ["click 1 2\n"] and chunks2 == ["click 1 2\n"]
    assert route1 == "fallback" and route2 == "fallback"
    assert usage1["prompt_tokens"] == 11 and ttft1 == 12.0
    assert fb_info == {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen4-max",
        "api_key": "fb-key",
        "ignore_env": True,
        "dedup_checked": True,
    }
    assert connect_calls["n"] == 1      # second call within cooldown goes straight to fallback
    assert fb_calls["n"] == 2


def test_ws_fallback_reflect_on_primary_failure(monkeypatch):
    async def fake_connect(url, **kwargs):
        raise OSError("unreachable")

    fb_calls = {"n": 0}

    async def fake_fb_reflect(self, messages, *, lightweight=False):
        fb_calls["n"] += 1
        assert lightweight is True
        self.last_usage = {"prompt_tokens": 20, "completion_tokens": 4}
        return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
                             elapsed_ms=9.0, usage=self.last_usage)

    monkeypatch.setattr("skydive_agent.llm.ws_client.websockets.connect", fake_connect)
    monkeypatch.setattr("skydive_agent.llm.client.UnifiedDualModeLLM.reflect_low_thinking", fake_fb_reflect)

    async def run():
        llm = WsDualModeLLM(_fb_cfg(), session_id="s1")
        res = await llm.reflect_lightweight([{"role": "user", "content": "r"}])
        route, usage = llm.last_route, dict(llm.last_usage)
        await llm.aclose()
        return res, route, usage

    res, route, usage = asyncio.run(run())
    assert res.content.startswith('{"task_completed": true')
    assert route == "fallback" and usage["prompt_tokens"] == 20 and fb_calls["n"] == 1


def test_ws_fallback_not_triggered_for_cancel_or_after_tokens(monkeypatch):
    fb_calls = {"n": 0}

    async def fake_fb_stream(self, messages):
        fb_calls["n"] += 1
        yield "should-not-happen"

    monkeypatch.setattr("skydive_agent.llm.client.UnifiedDualModeLLM.stream_fast_action", fake_fb_stream)

    # (a) server-side cancel raises LLMRequestCancelled -> no fallback
    ws_cancel = _FakeWS({"gen": [
        {"type": "token", "kind": "content", "text": "click"},
        {"type": "done", "finish": "cancel", "cancelled": True, "engine_stopped": True,
         "usage": {"prompt_tokens": 5, "completion_tokens": 0}},
    ]})

    async def fake_connect(url, **kwargs):
        return ws_cancel

    monkeypatch.setattr("skydive_agent.llm.ws_client.websockets.connect", fake_connect)

    async def run_cancel():
        llm = WsDualModeLLM(_fb_cfg(), session_id="s1")
        stream = llm.stream_fast_action([{"role": "user", "content": "x"}])
        assert await anext(stream) == "click"
        raised = False
        try:
            await anext(stream)
        except LLMRequestCancelled:
            raised = True
        await stream.aclose()
        await llm.aclose()
        return raised

    assert asyncio.run(run_cancel()) is True
    assert fb_calls["n"] == 0

    # (b) token already yielded, then connection drops -> no mid-stream fallback (no duplicated output)
    ws_drop = _FakeWS({"gen": [{"type": "token", "kind": "content", "text": "a"}]})

    async def fake_connect_drop(url, **kwargs):
        return ws_drop

    monkeypatch.setattr("skydive_agent.llm.ws_client.websockets.connect", fake_connect_drop)

    async def run_drop():
        llm = WsDualModeLLM(_fb_cfg(), session_id="s1")
        stream = llm.stream_fast_action([{"role": "user", "content": "x"}])
        first = await anext(stream)
        await ws_drop.close()  # reader loop ends -> queued error frame
        raised = False
        try:
            await anext(stream)
        except RuntimeError:
            raised = True
        await stream.aclose()
        await llm.aclose()
        return first, raised

    first, raised = asyncio.run(run_drop())
    assert first == "a" and raised is True
    assert fb_calls["n"] == 0


def test_parse_reflection_null_plan_is_normalized():
    from skydive_agent.agent.reflector import parse_reflection_json
    d = parse_reflection_json('{"task_completed": true, "should_continue": false, "next_action_plan": null}')
    assert d.task_completed is True and d.should_continue is False and d.next_action_plan == ""


class _SlowWS(_FakeWS):
    """Fake WS that delivers `gen` frames after a small delay so primary TTFT is measurable."""

    def __init__(self, frames_by_type=None, delay_s: float = 0.004):
        super().__init__(frames_by_type)
        self.delay_s = delay_s

    async def send(self, data):
        msg = json.loads(data)
        self.sent.append(msg)
        rid = msg.get("rid")
        frames = self.frames_by_type.get(msg.get("type"), [])
        if not frames:
            return

        async def _emit():
            await asyncio.sleep(self.delay_s)
            for fr in frames:
                f = {**fr, "rid": rid} if rid is not None else fr
                await self.push(f)

        asyncio.create_task(_emit())


def test_adaptive_load_routing_switches_to_fallback_and_recovers(monkeypatch):
    connect_calls = {"n": 0}
    ws_holder = {"ws": None}

    async def fake_connect(url, **kwargs):
        connect_calls["n"] += 1
        if ws_holder["ws"] is None:
            ws_holder["ws"] = _SlowWS({"gen": [
                {"type": "token", "kind": "content", "text": "click 1 2\n"},
                {"type": "done", "finish": "stop", "usage": {"prompt_tokens": 5, "completion_tokens": 1}},
            ]}, delay_s=0.004)
        return ws_holder["ws"]

    fb_calls = {"n": 0}

    async def fake_fb_stream(self, messages):
        fb_calls["n"] += 1
        self.last_usage = {"prompt_tokens": 3, "completion_tokens": 1}
        self.last_ttft_ms = 10.0
        yield "fallback\n"

    from skydive_agent.llm import ws_client as ws_mod

    events = []
    monkeypatch.setattr(ws_mod.perf, "perf_event", lambda kind, **kw: events.append((kind, kw)))
    monkeypatch.setattr("skydive_agent.llm.ws_client.websockets.connect", fake_connect)
    monkeypatch.setattr("skydive_agent.llm.client.UnifiedDualModeLLM.stream_fast_action", fake_fb_stream)

    async def run():
        llm = WsDualModeLLM(
            _fb_cfg(adaptive_routing=True, adaptive_fast_ttft_ms=1.0,
                    adaptive_slow_streak=2, adaptive_cooldown_s=0.15),
            session_id="s-load",
        )
        r1 = [c async for c in llm.stream_fast_action([{"role": "user", "content": "a"}])]
        route1 = llm.last_route
        r2 = [c async for c in llm.stream_fast_action([{"role": "user", "content": "b"}])]
        route2 = llm.last_route
        load_until = llm._load_until
        r3 = [c async for c in llm.stream_fast_action([{"role": "user", "content": "c"}])]
        route3, reason3 = llm.last_route, llm.last_fallback_reason
        await asyncio.sleep(0.22)
        r4 = [c async for c in llm.stream_fast_action([{"role": "user", "content": "d"}])]
        route4, reason4 = llm.last_route, llm.last_fallback_reason
        await llm.aclose()
        return r1, route1, r2, route2, load_until, r3, route3, reason3, r4, route4, reason4

    (r1, route1, r2, route2, load_until, r3, route3, reason3,
     r4, route4, reason4) = asyncio.run(run())
    assert r1 == ["click 1 2\n"] and r2 == ["click 1 2\n"]
    assert route1 == "primary" and route2 == "primary" and load_until > 0
    assert r3 == ["fallback\n"] and route3 == "fallback" and reason3 == "primary_overloaded"
    assert fb_calls["n"] == 1 and connect_calls["n"] == 1
    assert r4 == ["click 1 2\n"] and route4 == "primary" and reason4 is None
    kinds = [k for k, _ in events]
    assert "llm.route.load" in kinds and "llm.route.recover" in kinds
    load_ev = next(kw for k, kw in events if k == "llm.route.load")
    assert load_ev["threshold_ms"] == 1.0 and load_ev["streak"] == 2 and load_ev["cooldown_s"] == 0.15


def test_adaptive_routing_disabled_keeps_primary(monkeypatch):
    async def fake_connect(url, **kwargs):
        return _SlowWS({"gen": [
            {"type": "token", "kind": "content", "text": "click 1 2\n"},
            {"type": "done", "finish": "stop", "usage": {"prompt_tokens": 5, "completion_tokens": 1}},
        ]}, delay_s=0.004)

    fb_calls = {"n": 0}

    async def fake_fb_stream(self, messages):
        fb_calls["n"] += 1
        yield "fallback\n"

    monkeypatch.setattr("skydive_agent.llm.ws_client.websockets.connect", fake_connect)
    monkeypatch.setattr("skydive_agent.llm.client.UnifiedDualModeLLM.stream_fast_action", fake_fb_stream)

    async def run():
        llm = WsDualModeLLM(
            _fb_cfg(adaptive_routing=False, adaptive_fast_ttft_ms=1.0,
                    adaptive_slow_streak=1, adaptive_cooldown_s=0.2),
            session_id="s-load-off",
        )
        for _ in range(3):
            chunks = [c async for c in llm.stream_fast_action([{"role": "user", "content": "x"}])]
            assert chunks == ["click 1 2\n"]
        route = llm.last_route
        load_until = llm._load_until
        await llm.aclose()
        return route, load_until

    route, load_until = asyncio.run(run())
    assert route == "primary" and load_until == 0.0 and fb_calls["n"] == 0


def test_adaptive_routing_env_overrides(monkeypatch):
    from skydive_agent.config import load_config

    monkeypatch.setenv("SKYDIVE_ADAPTIVE_ROUTING", "0")
    monkeypatch.setenv("SKYDIVE_ADAPTIVE_FAST_TTFT_MS", "1800")
    monkeypatch.setenv("SKYDIVE_ADAPTIVE_SLOW_STREAK", "3")
    monkeypatch.setenv("SKYDIVE_ADAPTIVE_COOLDOWN_S", "12.5")
    cfg = load_config(None)
    assert cfg.llm.adaptive_routing is False
    assert cfg.llm.adaptive_fast_ttft_ms == 1800.0
    assert cfg.llm.adaptive_slow_streak == 3
    assert cfg.llm.adaptive_cooldown_s == 12.5
