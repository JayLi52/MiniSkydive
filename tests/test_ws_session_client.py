"""Tests for P1-1/P1-2 stateful WS session client transport (WsDualModeLLM transport=ws_session)."""
from __future__ import annotations

import asyncio
import json

import pytest

from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import LLMRequestCancelled
from skydive_agent.llm.ws_client import WsDualModeLLM


class _StatefulFakeWS:
    """In-memory stateful ws_session server: sync/append versions, pause/resume/cancel."""

    def __init__(self, *, hold_gen_done: bool = False):
        self.hold_gen_done = hold_gen_done
        self.sent: list[dict] = []
        self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self.closed = False
        self.server_messages: list[dict] = []
        self.version = 0
        self.reject_append_once: str | None = None  # error code to return on next append
        self.pause_gate: asyncio.Event | None = None
        self.pause_seen = asyncio.Event()

    async def push(self, frame: dict) -> None:
        self.incoming.put_nowait(json.dumps(frame, ensure_ascii=False))

    async def send(self, data: str) -> None:
        msg = json.loads(data)
        self.sent.append(msg)
        t = msg.get("type")
        if t == "gen":
            rid = msg["rid"]
            if self.reject_append_once and "append" in msg:
                code = self.reject_append_once
                self.reject_append_once = None
                await self.push({
                    "type": "error", "rid": rid, "code": code,
                    "text": f"simulated {code}",
                    "session_version": self.version,
                    "messages": len(self.server_messages),
                })
                return
            appended = None
            synced = False
            if "sync" in msg:
                self.server_messages = list(msg["sync"])
                self.version += 1
                synced = True
            elif "append" in msg:
                assert msg.get("base_version") == self.version, (
                    f"base_version {msg.get('base_version')} != server {self.version}"
                )
                self.server_messages.extend(msg["append"])
                appended = len(msg["append"])
                self.version += 1
            sess = {"version": self.version, "messages": len(self.server_messages)}
            if appended is not None:
                sess["appended"] = appended
            if synced:
                sess["synced"] = True
            await self.push({"type": "token", "rid": rid, "kind": "content", "text": "a"})
            if self.hold_gen_done:
                return
            await self.push({
                "type": "done", "rid": rid, "finish": "stop", "cancelled": False, "paused": False,
                "resumed": False, "engine_stopped": True, "session": sess,
                "usage": {"prompt_tokens": 10, "completion_tokens": 1,
                          "prompt_tokens_details": {"cached_tokens": 5}},
            })
        elif t == "pause":
            rid = msg["rid"]
            await self.push({"type": "state", "state": "PAUSE_ACK", "rid": rid, "found": True, "kind": "active"})
            self.pause_seen.set()
            if self.pause_gate is not None:
                await self.pause_gate.wait()
            await self.push({
                "type": "done", "rid": rid, "finish": "pause", "cancelled": False, "paused": True,
                "resumed": False, "engine_stopped": True, "paused_chars": 1,
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
                "session": {"version": self.version, "messages": len(self.server_messages)},
            })
        elif t == "resume":
            rid = msg["rid"]
            await self.push({"type": "state", "state": "RESUME_ACK", "rid": rid, "found": True,
                             "partial_chars": 1, "continue": True})
            await self.push({"type": "token", "rid": rid, "kind": "content", "text": "b", "resumed": True})
            await self.push({
                "type": "done", "rid": rid, "finish": "stop", "cancelled": False, "paused": False,
                "resumed": True, "engine_stopped": True,
                "session": {"version": self.version, "messages": len(self.server_messages)},
                "usage": {"prompt_tokens": 12, "completion_tokens": 1,
                          "prompt_tokens_details": {"cached_tokens": 10}},
            })
        elif t == "cancel":
            rid = msg["rid"]
            await self.push({"type": "state", "state": "CANCEL_ACK", "rid": rid, "found": True, "kind": "paused"})
            await self.push({
                "type": "done", "rid": rid, "finish": "cancel", "cancelled": True, "paused": False,
                "resumed": False, "engine_stopped": True,
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
                "session": {"version": self.version, "messages": len(self.server_messages)},
            })

    def __aiter__(self):
        return self

    async def __anext__(self):
        v = await self.incoming.get()
        if v is None:
            raise StopAsyncIteration
        return v

    async def close(self):
        self.closed = True
        self.incoming.put_nowait(None)


def _patch_connect(monkeypatch, ws: _StatefulFakeWS):
    connected: list[str] = []

    async def fake_connect(url, **kwargs):
        connected.append(url)
        return ws

    monkeypatch.setattr("skydive_agent.llm.ws_client.websockets.connect", fake_connect)
    return connected


def _cfg():
    return LLMConfig(transport="ws_session", ws_session_url="ws://127.0.0.1:8003", action_max_tokens=64)


def test_stateful_client_sync_then_append_delta_then_noop(monkeypatch):
    ws = _StatefulFakeWS()
    connected = _patch_connect(monkeypatch, ws)
    m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "one"},
          {"role": "assistant", "content": "a"}]
    m2 = m1 + [{"role": "user", "content": "two"}]

    async def run():
        llm = WsDualModeLLM(_cfg(), session_id="s1")
        c1 = [c async for c in llm.stream_fast_action(m1)]
        b1 = llm.last_gen_bytes
        c2 = [c async for c in llm.stream_fast_action(m2)]
        b2 = llm.last_gen_bytes
        c3 = [c async for c in llm.stream_fast_action(m2)]
        info = llm.last_session_info
        await llm.aclose()
        return c1, c2, c3, llm, info, b1, b2

    c1, c2, c3, llm, info, b1, b2 = asyncio.run(run())
    assert connected == ["ws://127.0.0.1:8003"]
    assert c1 == ["a"] and c2 == ["a"] and c3 == ["a"]
    gens = [m for m in ws.sent if m["type"] == "gen"]
    assert len(gens) == 3
    assert gens[0]["sync"] == m1 and "messages" not in gens[0] and "append" not in gens[0]
    assert gens[1]["append"] == [{"role": "user", "content": "two"}]
    assert gens[1]["base_version"] == 1
    assert "sync" not in gens[1] and "messages" not in gens[1]
    assert "append" not in gens[2] and "sync" not in gens[2] and gens[2]["base_version"] == 2
    assert b2 is not None and b1 is not None and b2 < b1
    assert info["version"] == 2 and info["messages"] == len(m2)


def test_stateful_client_resyncs_on_version_conflict(monkeypatch):
    ws = _StatefulFakeWS()
    ws.reject_append_once = "version_conflict"
    _patch_connect(monkeypatch, ws)
    m1 = [{"role": "user", "content": "one"}]
    m2 = m1 + [{"role": "user", "content": "two"}]

    async def run():
        llm = WsDualModeLLM(_cfg(), session_id="s1")
        _ = [c async for c in llm.stream_fast_action(m1)]
        chunks = [c async for c in llm.stream_fast_action(m2)]
        info = llm.last_session_info
        await llm.aclose()
        return chunks, info

    chunks, info = asyncio.run(run())
    assert chunks == ["a"]
    gens = [m for m in ws.sent if m["type"] == "gen"]
    assert len(gens) == 3
    assert "append" in gens[1]
    assert "sync" in gens[2] and gens[2]["sync"] == m2
    assert info["version"] == 2 and info["messages"] == 2


def test_stateful_client_resyncs_on_unknown_session(monkeypatch):
    ws = _StatefulFakeWS()
    ws.reject_append_once = "unknown_session"
    _patch_connect(monkeypatch, ws)
    m1 = [{"role": "user", "content": "one"}]
    m2 = m1 + [{"role": "user", "content": "two"}]

    async def run():
        llm = WsDualModeLLM(_cfg(), session_id="s1")
        _ = [c async for c in llm.stream_fast_action(m1)]
        chunks = [c async for c in llm.stream_fast_action(m2)]
        await llm.aclose()
        return chunks

    assert asyncio.run(run()) == ["a"]
    gens = [m for m in ws.sent if m["type"] == "gen"]
    assert len(gens) == 3 and "sync" in gens[2] and gens[2]["sync"] == m2


def test_stateful_client_pause_resume_keeps_stream_and_continues(monkeypatch):
    ws = _StatefulFakeWS(hold_gen_done=True)
    _patch_connect(monkeypatch, ws)

    async def run():
        llm = WsDualModeLLM(_cfg(), session_id="s1")
        stream = llm.stream_fast_action([{"role": "user", "content": "x"}])
        first = await anext(stream)
        rids = await llm.pause_active("barge_in")
        rid = rids[0]
        for _ in range(200):
            if llm._active.get(rid, {}).get("paused"):
                break
            await asyncio.sleep(0.005)
        paused = bool(llm._active.get(rid, {}).get("paused"))
        resumed = await llm.resume_active()
        second = await anext(stream)
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        usage = dict(llm.last_usage)
        await llm.aclose()
        return first, second, paused, resumed, rid, usage

    first, second, paused, resumed, rid, usage = asyncio.run(run())
    assert first == "a" and second == "b" and paused is True
    assert resumed == [rid]
    assert usage["prompt_tokens"] == 12
    assert any(m["type"] == "pause" and m["rid"] == rid for m in ws.sent)
    assert any(m["type"] == "resume" and m["rid"] == rid for m in ws.sent)


def test_stateful_client_resume_requested_before_paused_done_is_deferred(monkeypatch):
    ws = _StatefulFakeWS(hold_gen_done=True)
    ws.pause_gate = asyncio.Event()
    _patch_connect(monkeypatch, ws)

    async def run():
        llm = WsDualModeLLM(_cfg(), session_id="s1")
        stream = llm.stream_fast_action([{"role": "user", "content": "x"}])
        first = await anext(stream)
        pause_task = asyncio.create_task(llm.pause_active("barge_in"))
        await asyncio.wait_for(ws.pause_seen.wait(), 1.0)
        # resume requested while the server has not yet emitted done paused
        pending = await llm.resume_active()
        ws.pause_gate.set()
        await pause_task
        second = await anext(stream)
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        await llm.aclose()
        return first, second, pending

    first, second, pending = asyncio.run(run())
    assert first == "a" and second == "b" and len(pending) == 1
    assert any(m["type"] == "pause" for m in ws.sent)
    assert any(m["type"] == "resume" for m in ws.sent)


def test_stateful_client_cancel_while_paused_raises_llm_cancelled(monkeypatch):
    ws = _StatefulFakeWS(hold_gen_done=True)
    _patch_connect(monkeypatch, ws)

    async def run():
        llm = WsDualModeLLM(_cfg(), session_id="s1")
        stream = llm.stream_fast_action([{"role": "user", "content": "x"}])
        first = await anext(stream)
        rids = await llm.pause_active("barge_in")
        rid = rids[0]
        for _ in range(200):
            if llm._active.get(rid, {}).get("paused"):
                break
            await asyncio.sleep(0.005)
        await llm.cancel_active("new_input")
        raised = False
        try:
            await anext(stream)
        except LLMRequestCancelled:
            raised = True
        await stream.aclose()
        await llm.aclose()
        return first, raised

    first, raised = asyncio.run(run())
    assert first == "a" and raised is True
    assert any(m["type"] == "cancel" for m in ws.sent)
