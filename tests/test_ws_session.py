"""Tests for P1-1/P1-2 stateful WS session manager (serve/ws_session.py)."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import pytest

WS_SESSION_PATH = Path(
    os.environ.get("SKYDIVE_WS_SESSION_PATH")
    or (Path(__file__).resolve().parents[2] / "skydive" / "gray_serve" / "ws_session.py")
)
WS_CHAT_PATH = WS_SESSION_PATH.with_name("ws_chat.py")


def _load_ws_session():
    if not WS_SESSION_PATH.exists():
        pytest.skip(f"Strata serve ws_session.py not found at {WS_SESSION_PATH} (set SKYDIVE_WS_SESSION_PATH)")
    if "ws_chat" not in sys.modules and WS_CHAT_PATH.exists():
        chat_spec = importlib.util.spec_from_file_location("ws_chat", WS_CHAT_PATH)
        chat_mod = importlib.util.module_from_spec(chat_spec)
        assert chat_spec.loader is not None
        chat_spec.loader.exec_module(chat_mod)
        sys.modules["ws_chat"] = chat_mod
    spec = importlib.util.spec_from_file_location("skydive_gray_ws_session", WS_SESSION_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    mod.reset_registry()
    return mod


class _Ev:
    def __init__(self, kind, text):
        self.kind = kind
        self.text = text


class _FakeSvc:
    api_key = None

    def __init__(self, events, done, *, hold_after: int | None = None):
        self.events = events
        self.done_payload = done
        self.hold_after = hold_after
        self.prepared_messages = None
        self.prepared_kw = None
        self.prepared_reqs = []

    def prepare(self, messages, tools, kw, max_new=None, cancel=None):
        self.prepared_messages = messages
        self.prepared_kw = kw
        return [11, 12, 13], False, 16

    def run(self, ids, thinking, tools, max_new, sampling, cancel):
        n = 0
        for kind, text in self.events:
            if cancel is not None and cancel.is_set():
                return
            yield "event", _Ev(kind, text)
            n += 1
            if self.hold_after is not None and n >= self.hold_after:
                # simulate engine window: wait until cancel/pause is set, then stop
                end = time.time() + 3.0
                while time.time() < end and not cancel.is_set():
                    time.sleep(0.005)
                return
        yield "done", dict(self.done_payload)


class _BlockingSvc(_FakeSvc):
    def run(self, ids, thinking, tools, max_new, sampling, cancel):
        yield "event", _Ev("content", "a")
        if cancel is not None:
            end = time.time() + 3.0
            while time.time() < end and not cancel.is_set():
                time.sleep(0.005)
        return


def _wait_for(pred, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def test_session_append_sync_version_conflict_and_trim():
    mod = _load_ws_session()
    state, created = mod.REGISTRY.get_or_create("s1")
    assert created is True
    cache = OrderedDict()
    ok, info = mod._apply_context_op(
        state, {"base_version": 0, "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]},
        cache, op="append",
    )
    assert ok and info["version"] == 1 and info["messages"] == 2
    # stale base_version -> version_conflict with server version
    ok, err = mod._apply_context_op(
        state, {"base_version": 0, "messages": [{"role": "user", "content": "x"}]}, cache, op="append",
    )
    assert ok is False and err["code"] == "version_conflict" and err["session_version"] == 1
    # sync replaces and bumps version
    ok, info = mod._apply_context_op(
        state, {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "a"},
                             {"role": "assistant", "content": "b"}]}, cache, op="sync",
    )
    assert ok and info["version"] == 2 and info["messages"] == 3
    # trim keeps leading system message and newest tail
    mod.REGISTRY.max_messages = 3
    ok, info = mod._apply_context_op(
        state, {"base_version": 2, "messages": [{"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]},
        cache, op="append",
    )
    assert ok and info["trimmed"] >= 1
    with state.cond:
        assert state.messages[0]["content"] == "sys"
        assert state.messages[-1]["content"] == "d"
        assert len(state.messages) <= 3


def test_session_gen_reuses_stored_context_and_reports_version():
    mod = _load_ws_session()
    state, _ = mod.REGISTRY.get_or_create("s-gen")
    cache = OrderedDict()
    ok, _info = mod._apply_context_op(
        state, {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "first"}]}, cache, op="sync",
    )
    assert ok
    out = mod._DirectOut()
    svc = _FakeSvc([("content", "click "), ("content", "1 2")],
                   {"finish": "stop", "completion_tokens": 2, "reused": 11, "prompt_tokens": 13})
    mod._run_session_gen(svc, "rid1", {
        "session_id": "s-gen", "base_version": 1, "append": [{"role": "user", "content": "next"}],
        "max_tokens": 8, "reasoning_effort": "off",
    }, out, None, cache)
    kinds = [f["type"] for f in out.frames]
    assert kinds == ["token", "token", "done"]
    done = out.frames[-1]
    assert done["finish"] == "stop" and done["cancelled"] is False and done["paused"] is False
    assert done["resumed"] is False and done["engine_stopped"] is True
    assert done["usage"]["prompt_tokens"] == 13 and done["usage"]["completion_tokens"] == 2
    assert done["usage"]["prompt_tokens_details"]["cached_tokens"] == 11
    assert done["session"]["version"] == 2 and done["session"]["messages"] == 3
    assert done["session"]["appended"] == 1
    # served messages come from server session (system + first + appended next)
    assert [m["content"] for m in svc.prepared_messages] == ["sys", "first", "next"]


def test_session_gen_errors_unknown_version_conflict_empty_and_missing_images():
    mod = _load_ws_session()
    mod.reset_registry()
    cache = OrderedDict()
    out = mod._DirectOut()
    svc = _FakeSvc([("content", "x")], {"finish": "stop", "completion_tokens": 1})
    # unknown session with append-only gen -> unknown_session
    mod._run_session_gen(svc, "r1", {"session_id": "nope", "append": [{"role": "user", "content": "x"}]},
                         out, None, cache)
    assert out.frames[-1]["code"] == "unknown_session"
    # create session + gen with stale base_version -> version_conflict
    mod._apply_context_op(mod.REGISTRY.get_or_create("s2")[0],
                          {"messages": [{"role": "user", "content": "one"}]}, cache, op="sync")
    out.frames.clear()
    mod._run_session_gen(svc, "r2", {"session_id": "s2", "base_version": 0,
                                     "append": [{"role": "user", "content": "two"}]}, out, None, cache)
    assert out.frames[-1]["code"] == "version_conflict" and out.frames[-1]["session_version"] == 1
    # empty session gen -> empty_session
    mod.REGISTRY.get_or_create("s3")
    out.frames.clear()
    mod._run_session_gen(svc, "r3", {"session_id": "s3"}, out, None, cache)
    assert out.frames[-1]["code"] == "empty_session"
    # missing sdimg refs -> missing_images with keys
    out.frames.clear()
    mod._run_session_gen(svc, "r4", {
        "session_id": "s3",
        "sync": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "sdimg://deadbeef"}}]}],
    }, out, None, cache)
    err = out.frames[-1]
    assert err["code"] == "missing_images" and err["missing_keys"] == ["deadbeef"]


def test_session_pause_and_resume_continues_partial_with_continue_final_message(monkeypatch):
    mod = _load_ws_session()
    mod.reset_registry()
    cache = OrderedDict()
    state, _ = mod.REGISTRY.get_or_create("s-pause")
    mod._apply_context_op(state, {"messages": [{"role": "system", "content": "sys"},
                                               {"role": "user", "content": "do it"}]}, cache, op="sync")
    seen = {}

    def fake_oai(req):
        seen["req"] = req
        return list(req["messages"]), None, {}

    monkeypatch.setattr(mod, "openai_to_messages", fake_oai)

    out = mod._DirectOut()
    blocker = _BlockingSvc([], {"finish": "stop", "completion_tokens": 1})
    th = threading.Thread(
        target=mod._run_session_gen,
        args=(blocker, "r-pause", {"session_id": "s-pause", "max_tokens": 8}, out, None, cache),
        daemon=True,
    )
    th.start()
    assert _wait_for(lambda: any(f.get("type") == "token" for f in out.frames))
    found, kind = out.pause("r-pause")
    assert found is True and kind == "active"
    th.join(timeout=3.0)
    done = [f for f in out.frames if f.get("type") == "done"][-1]
    assert done["finish"] == "pause" and done["paused"] is True
    assert done["cancelled"] is False and done["engine_stopped"] is True
    assert done["paused_chars"] == 1
    with state.cond:
        assert state.paused is not None and state.paused["partial_text"] == "a"
    assert state.version == 1  # paused partial not committed to session messages

    # resume -> continuation prompt ends with assistant partial + continue_final_message=True
    out.frames.clear()
    svc2 = _FakeSvc([("content", "b"), ("content", "c")],
                    {"finish": "stop", "completion_tokens": 2, "reused": 5, "prompt_tokens": 9})
    ack = mod._start_resume(svc2, "r-pause", out, None, cache)
    assert ack["state"] == "RESUME_ACK" and ack["found"] is True
    assert ack["partial_chars"] == 1 and ack["continue"] is True
    assert _wait_for(lambda: any(f.get("type") == "done" for f in out.frames))
    frames = out.frames
    resumed_tokens = [f["text"] for f in frames if f.get("type") == "token"]
    assert resumed_tokens == ["b", "c"]
    assert all(f.get("resumed") is True for f in frames if f.get("type") == "token")
    done2 = [f for f in frames if f.get("type") == "done"][-1]
    assert done2["resumed"] is True and done2["paused"] is False and done2["cancelled"] is False
    assert done2["usage"]["prompt_tokens"] == 9 and done2["usage"]["completion_tokens"] == 2
    # prepared resume prompt: original messages + assistant partial, continue_final_message=True
    assert seen["req"].get("continue_final_message") is True
    assert svc2.prepared_messages[-1] == {"role": "assistant", "content": "a"}


def test_session_pause_before_any_token_resume_reruns_same_request(monkeypatch):
    mod = _load_ws_session()
    mod.reset_registry()
    cache = OrderedDict()
    state, _ = mod.REGISTRY.get_or_create("s-prefill")
    mod._apply_context_op(state, {"messages": [{"role": "user", "content": "go"}]}, cache, op="sync")
    seen = {}

    def fake_oai(req):
        seen["req"] = req
        return list(req["messages"]), None, {}

    monkeypatch.setattr(mod, "openai_to_messages", fake_oai)

    class _SlowPrepareSvc(_FakeSvc):
        def prepare(self, messages, tools, kw, max_new=None, cancel=None):
            end = time.time() + 2.0
            while time.time() < end and not cancel.is_set():
                time.sleep(0.005)
            if cancel.is_set():
                raise RuntimeError("client gone")
            return [1], False, 4

    out = mod._DirectOut()
    svc = _SlowPrepareSvc([("content", "ok")], {"finish": "stop", "completion_tokens": 1})
    th = threading.Thread(target=mod._run_session_gen,
                          args=(svc, "r-pre", {"session_id": "s-prefill", "max_tokens": 4}, out, None, cache),
                          daemon=True)
    th.start()
    assert _wait_for(lambda: "r-pre" in out.events)
    found, kind = out.pause("r-pre")
    assert found is True and kind == "active"
    th.join(timeout=3.0)
    done = [f for f in out.frames if f.get("type") == "done"][-1]
    assert done["finish"] == "pause" and done["paused"] is True and done["paused_chars"] == 0
    # resume with empty partial: reruns the same request without continue_final_message
    out.frames.clear()
    svc2 = _FakeSvc([("content", "ok")], {"finish": "stop", "completion_tokens": 1})
    ack = mod._start_resume(svc2, "r-pre", out, None, cache)
    assert ack["found"] is True and ack["partial_chars"] == 0 and ack["continue"] is False
    assert _wait_for(lambda: any(f.get("type") == "done" for f in out.frames))
    assert "continue_final_message" not in seen["req"]
    assert [m["content"] for m in svc2.prepared_messages] == ["go"]


def test_session_cancel_active_and_paused():
    mod = _load_ws_session()
    mod.reset_registry()
    cache = OrderedDict()
    state, _ = mod.REGISTRY.get_or_create("s-cancel")
    mod._apply_context_op(state, {"messages": [{"role": "user", "content": "hi"}]}, cache, op="sync")
    out = mod._DirectOut()
    svc = _BlockingSvc([], {"finish": "stop", "completion_tokens": 1})
    th = threading.Thread(target=mod._run_session_gen,
                          args=(svc, "r-cancel", {"session_id": "s-cancel"}, out, None, cache), daemon=True)
    th.start()
    assert _wait_for(lambda: any(f.get("type") == "token" for f in out.frames))
    found, kind = out.cancel("r-cancel")
    assert found is True and kind == "active"
    th.join(timeout=3.0)
    done = [f for f in out.frames if f.get("type") == "done"][-1]
    assert done["finish"] == "cancel" and done["cancelled"] is True and done["paused"] is False
    with state.cond:
        assert state.paused is None
        assert state.active is None

    # paused -> cancel emits done cancelled now and clears paused; resume after cancel is not found
    out2 = mod._DirectOut()
    svc2 = _BlockingSvc([], {"finish": "stop", "completion_tokens": 1})
    th2 = threading.Thread(target=mod._run_session_gen,
                           args=(svc2, "r-pause2", {"session_id": "s-cancel"}, out2, None, cache), daemon=True)
    th2.start()
    assert _wait_for(lambda: any(f.get("type") == "token" for f in out2.frames))
    found, kind = out2.pause("r-pause2")
    assert found is True
    th2.join(timeout=3.0)
    assert any(f.get("paused") is True for f in out2.frames if f.get("type") == "done")
    found, kind = out2.cancel("r-pause2")
    assert found is True and kind == "paused"
    done_c = [f for f in out2.frames if f.get("type") == "done"][-1]
    assert done_c["cancelled"] is True and done_c["engine_stopped"] is True
    ack = mod._start_resume(svc2, "r-pause2", out2, None, cache)
    assert ack["found"] is False


def test_handle_session_protocol_open_append_sync_close():
    mod = _load_ws_session()
    mod.reset_registry()
    sent: list[dict] = []

    class _Conn:
        def __init__(self, items):
            self.items = list(items)
            self.i = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            await asyncio.sleep(0.05)
            if self.i >= len(self.items):
                raise StopAsyncIteration
            item = self.items[self.i]
            self.i += 1
            return item

        async def send(self, data):
            sent.append(json.loads(data))

    svc = _FakeSvc([("content", "ok")], {"finish": "stop", "completion_tokens": 1})
    items = [
        '{"type":"session_open","session_id":"s-proto"}',
        '{"type":"append","session_id":"s-proto","base_version":0,"messages":[{"role":"user","content":"one"}]}',
        '{"type":"append","session_id":"s-proto","base_version":0,"messages":[{"role":"user","content":"stale"}]}',
        '{"type":"sync","session_id":"s-proto","messages":[{"role":"user","content":"fresh"}]}',
        '{"type":"session_info","session_id":"s-proto"}',
        '{"type":"session_close","session_id":"s-proto"}',
    ]
    asyncio.run(mod._handle(_Conn(items), svc))
    states = [f for f in sent if f.get("type") == "state"]
    names = [f.get("state") for f in states]
    assert "SESSION_OPEN" in names and "APPEND_ACK" in names and "SYNC_ACK" in names
    assert "SESSION_CLOSED" in names
    err = [f for f in sent if f.get("type") == "error"]
    assert err and err[0]["code"] == "version_conflict"
    append_ack = next(f for f in states if f.get("state") == "APPEND_ACK")
    assert append_ack["version"] == 1 and append_ack["messages"] == 1
    sync_ack = next(f for f in states if f.get("state") == "SYNC_ACK")
    assert sync_ack["version"] == 2 and sync_ack["messages"] == 1
    info = [f for f in states if f.get("state") == "SESSION_INFO"][0]
    assert info["exists"] is True and info["version"] == 2
