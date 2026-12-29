"""Tests for P0-3 WS transport: client (WsDualModeLLM) + serve ws_chat._run_gen."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import threading
from pathlib import Path

import pytest

from skydive_agent import telemetry as perf
from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import LLMRequestCancelled
from skydive_agent.llm.ws_client import WsDualModeLLM


class _FakeServerWS:
    """In-memory websockets server side: responder(ws, msg) -> list[frame dict]."""

    def __init__(self, responder):
        self.sent: list[dict] = []
        self.closed = False
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self._responder = responder

    async def send(self, data: str):
        msg = json.loads(data)
        self.sent.append(msg)
        frames = self._responder(self, msg) or []
        for fr in frames:
            self._incoming.put_nowait(json.dumps(fr))

    async def push(self, frame: dict):
        self._incoming.put_nowait(json.dumps(frame))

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


def _patch_connect(monkeypatch, ws: _FakeServerWS):
    connected: list[tuple[str, dict]] = []

    async def fake_connect(url, **kwargs):
        connected.append((url, kwargs))
        return ws

    monkeypatch.setattr("skydive_agent.llm.ws_client.websockets.connect", fake_connect)
    return connected


def test_ws_fast_stream_usage_and_frame_metadata(monkeypatch):
    def responder(ws, msg):
        if msg["type"] == "gen":
            rid = msg["rid"]
            return [
                {"type": "token", "rid": rid, "kind": "content", "text": "click 1 2\n"},
                {"type": "done", "rid": rid, "finish": "stop", "cancelled": False, "engine_stopped": True,
                 "usage": {"prompt_tokens": 50, "completion_tokens": 3, "total_tokens": 53,
                           "prompt_tokens_details": {"cached_tokens": 40},
                           "completion_tokens_details": {"reasoning_tokens": 0}}},
            ]
        return []

    ws = _FakeServerWS(responder)
    connected = _patch_connect(monkeypatch, ws)

    async def run():
        cfg = LLMConfig(transport="ws", ws_url="ws://127.0.0.1:8004")
        llm = WsDualModeLLM(cfg, session_id="s_ws")
        perf.set_trace_ctx(session_id="s_ws", trace_id="tr_ws", turn_id="turn_ws")
        chunks = [c async for c in llm.stream_fast_action([{"role": "user", "content": "x"}])]
        await llm.aclose()
        return llm, chunks

    llm, chunks = asyncio.run(run())
    perf.clear_trace_ctx()
    assert len(connected) == 1 and connected[0][0] == "ws://127.0.0.1:8004"
    assert "".join(chunks) == "click 1 2\n"
    assert llm.last_ttft_ms is not None
    assert llm.last_usage["prompt_tokens_details"]["cached_tokens"] == 40
    gen = ws.sent[0]
    assert gen["type"] == "gen" and gen["session_id"] == "s_ws"
    assert gen["turn_id"] == "turn_ws" and gen["trace_id"] == "tr_ws"
    assert gen["chat_template_kwargs"] == {"enable_thinking": False}
    assert gen["reasoning_effort"] == "off"


def test_ws_reflect_passes_response_format_and_parses_reasoning(monkeypatch):
    def responder(ws, msg):
        if msg["type"] == "gen":
            rid = msg["rid"]
            return [
                {"type": "token", "rid": rid, "kind": "reasoning", "text": "thinking"},
                {"type": "token", "rid": rid, "kind": "content", "text": '{"task_completed":true}'},
                {"type": "done", "rid": rid, "finish": "stop", "cancelled": False, "engine_stopped": True,
                 "usage": {"prompt_tokens": 80, "completion_tokens": 4,
                           "prompt_tokens_details": {"cached_tokens": 70}}},
            ]
        return []

    ws = _FakeServerWS(responder)
    _patch_connect(monkeypatch, ws)

    async def run():
        cfg = LLMConfig(transport="ws", ws_url="ws://127.0.0.1:8004", reflect_max_tokens=512)
        llm = WsDualModeLLM(cfg, session_id="s_ws")
        res = await llm.reflect_low_thinking([{"role": "user", "content": "y"}])
        await llm.aclose()
        return res

    res = asyncio.run(run())
    assert res.content == '{"task_completed":true}'
    assert res.reasoning_content == "thinking"
    assert res.usage["prompt_tokens_details"]["cached_tokens"] == 70
    gen = ws.sent[0]
    assert gen["response_format"] == {"type": "json_object"}
    assert gen["chat_template_kwargs"]["enable_thinking"] is True


def test_ws_reflect_lightweight_uses_fast_template_prefix(monkeypatch):
    def responder(ws, msg):
        if msg["type"] == "gen":
            rid = msg["rid"]
            return [
                {"type": "token", "rid": rid, "kind": "content",
                 "text": '```json\n{"task_completed": false, "should_continue": true, "next_action_plan": "click 1 1"}\n```'},
                {"type": "done", "rid": rid, "finish": "stop", "cancelled": False, "engine_stopped": True,
                 "usage": {"prompt_tokens": 120, "completion_tokens": 24,
                           "prompt_tokens_details": {"cached_tokens": 110}}},
            ]
        return []

    ws = _FakeServerWS(responder)
    _patch_connect(monkeypatch, ws)

    async def run():
        llm = WsDualModeLLM(LLMConfig(transport="ws", ws_url="ws://127.0.0.1:8004", reflect_max_tokens=512))
        res = await llm.reflect_lightweight([{"role": "user", "content": "y"}])
        await llm.aclose()
        return res

    res = asyncio.run(run())
    assert res.content.startswith("```json")
    gen = ws.sent[0]
    assert "response_format" not in gen
    assert gen["reasoning_effort"] == "off"
    assert gen["chat_template_kwargs"] == {"enable_thinking": False}


def test_ws_server_side_cancel_raises_llm_request_cancelled(monkeypatch):
    def responder(ws, msg):
        if msg["type"] == "gen":
            rid = msg["rid"]
            return [
                {"type": "token", "rid": rid, "kind": "content", "text": "click"},
                {"type": "done", "rid": rid, "finish": "cancel", "cancelled": True, "engine_stopped": True,
                 "usage": {"prompt_tokens": 10, "completion_tokens": 0}},
            ]
        return []

    _patch_connect(monkeypatch, _FakeServerWS(responder))

    async def run():
        llm = WsDualModeLLM(LLMConfig(transport="ws", ws_url="ws://127.0.0.1:8004"))
        stream = llm.stream_fast_action([{"role": "user", "content": "x"}])
        first = await anext(stream)
        try:
            await anext(stream)
        except LLMRequestCancelled:
            first += "|CANCELLED"
        finally:
            await stream.aclose()
            await llm.aclose()
        return first

    assert asyncio.run(run()) == "click|CANCELLED"


def test_ws_cancel_active_and_wait_ack_done(monkeypatch):
    def responder(ws, msg):
        if msg["type"] == "gen":
            rid = msg["rid"]
            return [{"type": "token", "rid": rid, "kind": "content", "text": "one"}]
        if msg["type"] == "cancel":
            rid = msg["rid"]
            return [
                {"type": "state", "state": "CANCEL_ACK", "rid": rid, "found": True},
                {"type": "done", "rid": rid, "finish": "cancel", "cancelled": True, "engine_stopped": True,
                 "usage": {"prompt_tokens": 10, "completion_tokens": 1}},
            ]
        return []

    ws = _FakeServerWS(responder)
    _patch_connect(monkeypatch, ws)

    async def run():
        llm = WsDualModeLLM(LLMConfig(transport="ws", ws_url="ws://127.0.0.1:8004"))
        stream = llm.stream_fast_action([{"role": "user", "content": "x"}])
        assert await anext(stream) == "one"
        rids = await llm.cancel_active("barge_in")
        assert len(rids) == 1
        res = await llm.cancel_and_wait(rids[0])
        with pytest.raises(LLMRequestCancelled):
            await anext(stream)
        await stream.aclose()
        await llm.aclose()
        return res, ws

    res, ws = asyncio.run(run())
    assert res["found"] is True and res["engine_stopped"] is True
    cancel_frames = [m for m in ws.sent if m["type"] == "cancel"]
    assert len(cancel_frames) >= 1 and cancel_frames[0]["rid"] == res["msg"]["rid"]


def test_ws_early_break_sends_cancel_in_finally(monkeypatch):
    def responder(ws, msg):
        if msg["type"] == "gen":
            rid = msg["rid"]
            return [
                {"type": "token", "rid": rid, "kind": "content", "text": "click\n"},
                {"type": "token", "rid": rid, "kind": "content", "text": "type hi\n"},
            ]
        return []

    ws = _FakeServerWS(responder)
    _patch_connect(monkeypatch, ws)

    async def run():
        llm = WsDualModeLLM(LLMConfig(transport="ws", ws_url="ws://127.0.0.1:8004"))
        stream = llm.stream_fast_action([{"role": "user", "content": "x"}])
        first = await anext(stream)
        await stream.aclose()  # consumer breaks early -> GeneratorExit -> cancel frame
        await llm.aclose()
        return first

    assert asyncio.run(run()) == "click\n"
    assert any(m["type"] == "cancel" for m in ws.sent)


# ---------------- ws_chat._run_gen (serve side) ----------------
WS_CHAT_PATH = Path(
    os.environ.get("SKYDIVE_WS_CHAT_PATH")
    or (Path(__file__).resolve().parents[2] / "skydive" / "gray_serve" / "ws_chat.py")
)


def _load_ws_chat():
    if not WS_CHAT_PATH.exists():
        pytest.skip(f"Strata serve ws_chat.py not found at {WS_CHAT_PATH} (set SKYDIVE_WS_CHAT_PATH)")
    spec = importlib.util.spec_from_file_location("skydive_gray_ws_chat", WS_CHAT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _FakeOut:
    def __init__(self):
        self.frames: list[dict] = []
        self.events: dict = {}
        self.lock = threading.Lock()

    def put(self, fr):
        self.frames.append(fr)

    def register(self, rid, ev):
        with self.lock:
            self.events[rid] = ev

    def unregister(self, rid):
        with self.lock:
            self.events.pop(rid, None)

    def cancel(self, rid):
        with self.lock:
            ev = self.events.get(rid)
        if ev is not None:
            ev.set()
            return True
        return False


class _Ev:
    def __init__(self, kind, text):
        self.kind = kind
        self.text = text


class _FakeSvc:
    api_key = None

    def __init__(self, events, done, *, cancel_after: int | None = None):
        self.events = events
        self.done_payload = done
        self.cancel_after = cancel_after
        self.prepared_kw = None
        self.prepared_messages = None

    def prepare(self, messages, tools, kw, max_new=None, cancel=None):
        self.prepared_kw = kw
        self.prepared_messages = messages
        return [11, 12, 13], False, 16

    def run(self, ids, thinking, tools, max_new, sampling, cancel):
        n = 0
        for kind, text in self.events:
            yield "event", _Ev(kind, text)
            n += 1
            if self.cancel_after is not None and n >= self.cancel_after:
                cancel.set()
                return
        yield "done", dict(self.done_payload)


def test_ws_chat_run_gen_usage_and_metadata():
    mod = _load_ws_chat()
    out = _FakeOut()
    svc = _FakeSvc([("content", "click "), ("content", "1 2")],
                   {"finish": "stop", "completion_tokens": 2, "reused": 11, "prompt_tokens": 13})
    mod._run_gen(svc, "rid1", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 8,
                              "reasoning_effort": "off", "session_id": "s1", "turn_id": "t1"}, out, None)
    kinds = [f["type"] for f in out.frames]
    assert kinds == ["token", "token", "done"]
    done = out.frames[-1]
    assert done["finish"] == "stop" and done["cancelled"] is False and done["engine_stopped"] is True
    assert done["usage"]["prompt_tokens"] == 13
    assert done["usage"]["completion_tokens"] == 2
    assert done["usage"]["prompt_tokens_details"]["cached_tokens"] == 11
    assert svc.prepared_kw["reasoning_effort"] == "off"


def test_ws_chat_structured_output_validated_before_emit(monkeypatch):
    mod = _load_ws_chat()
    seen = {}

    def prep(response_format, messages, with_tools=False):
        seen["rf"] = response_format
        seen["messages"] = [dict(m) for m in messages]
        return messages + [{"role": "system", "content": "JSON"}], object()

    def valid(text, validator, finish):
        seen["raw"] = text
        seen["finish"] = finish
        return '{"task_completed":true,"should_continue":false}'

    monkeypatch.setattr(mod, "prepare_format", prep)
    monkeypatch.setattr(mod, "validated_json", valid)

    out = _FakeOut()
    svc = _FakeSvc([("reasoning", "hmm"), ("content", '{"task_completed":'), ("content", 'true}')],
                   {"finish": "stop", "completion_tokens": 4, "reused": 3})
    mod._run_gen(svc, "rid2", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 32,
                              "reasoning_effort": "high", "response_format": {"type": "json_object"}}, out, None)
    assert seen["rf"] == {"type": "json_object"}
    assert seen["raw"] == '{"task_completed":true}'
    content_tokens = [f for f in out.frames if f["type"] == "token" and f["kind"] == "content"]
    assert len(content_tokens) == 1
    assert content_tokens[0]["text"] == '{"task_completed":true,"should_continue":false}'
    assert any(f["type"] == "token" and f["kind"] == "reasoning" for f in out.frames)
    assert out.frames[-1]["type"] == "done"


def test_ws_chat_structured_output_invalid_emits_error_not_partial_json(monkeypatch):
    mod = _load_ws_chat()

    class MyErr(Exception):
        pass

    monkeypatch.setattr(mod, "prepare_format", lambda rf, msgs, with_tools=False: (msgs, object()))
    monkeypatch.setattr(mod, "StructuredOutputError", MyErr)

    def bad_valid(text, validator, finish):
        raise MyErr("model did not return valid JSON")

    monkeypatch.setattr(mod, "validated_json", bad_valid)
    out = _FakeOut()
    svc = _FakeSvc([("content", '{"task_completed":')], {"finish": "stop", "completion_tokens": 2})
    mod._run_gen(svc, "rid3", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 32,
                              "response_format": {"type": "json_object"}}, out, None)
    assert not any(f["type"] == "token" for f in out.frames)
    errs = [f for f in out.frames if f["type"] == "error"]
    assert errs and errs[0]["text"].startswith("structured_output_failed:")
    assert not any(f["type"] == "done" for f in out.frames)


def test_ws_chat_cancel_reports_engine_stopped():
    mod = _load_ws_chat()
    out = _FakeOut()
    svc = _FakeSvc([("content", "one"), ("content", "two"), ("content", "three")],
                   {"finish": "stop", "completion_tokens": 3}, cancel_after=1)
    mod._run_gen(svc, "rid4", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 8}, out, None)
    done = [f for f in out.frames if f["type"] == "done"]
    assert done and done[0]["cancelled"] is True
    assert done[0]["finish"] == "cancel" and done[0]["engine_stopped"] is True
    assert done[0]["usage"]["prompt_tokens"] == 3
