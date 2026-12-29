"""Tests for P0-5 incremental screenshot upload: binary WS image cache, refs, fallback, explicit deployment."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
import json
import os
from collections import OrderedDict
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, LLMConfig, load_config
from skydive_agent.llm.ws_client import WsDualModeLLM

WS_CHAT_PATH = Path(
    os.environ.get("SKYDIVE_WS_CHAT_PATH")
    or (Path(__file__).resolve().parents[2] / "skydive" / "gray_serve" / "ws_chat.py")
)


def _load_ws_chat():
    if not WS_CHAT_PATH.exists():
        pytest.skip(f"Strata serve ws_chat.py not found at {WS_CHAT_PATH} (set SKYDIVE_WS_CHAT_PATH)")
    spec = importlib.util.spec_from_file_location("skydive_gray_ws_chat_img", WS_CHAT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _jpeg(color=(40, 80, 140), size=(320, 180), quality=75) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _data_url(raw: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


class _ImageAwareWS:
    """In-memory WS server side supporting SDIMG1 binary frames + sdimg:// references."""

    def __init__(self, ws_chat_mod, *, drop_cache_on_first_gen: bool = False):
        self.mod = ws_chat_mod
        self.images: dict[str, bytes] = {}
        self.sent_text: list[dict] = []
        self.binary_count = 0
        self.binary_bytes = 0
        self.closed = False
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self.drop_cache_on_first_gen = drop_cache_on_first_gen
        self._dropped = False

    async def push(self, frame: dict) -> None:
        self._incoming.put_nowait(json.dumps(frame, ensure_ascii=False))

    async def send(self, data):
        if isinstance(data, (bytes, bytearray)):
            frame = bytes(data)
            assert frame[:6] == b"SDIMG1"
            digest, code, payload = frame[6:38], frame[38], frame[39:]
            assert code == 1 and hashlib.sha256(payload).digest() == digest
            self.images[digest.hex()] = payload
            self.binary_count += 1
            self.binary_bytes += len(frame)
            return
        msg = json.loads(data)
        self.sent_text.append(msg)
        if msg.get("type") != "gen":
            return
        rid = msg["rid"]
        if self.drop_cache_on_first_gen and not self._dropped:
            self._dropped = True
            self.images.clear()
        cache = OrderedDict(
            (k, "data:image/jpeg;base64," + base64.b64encode(v).decode("ascii"))
            for k, v in self.images.items()
        )
        resolved, missing, refs, inline = self.mod._resolve_image_refs(msg.get("messages", []), cache)
        if missing:
            await self.push({
                "type": "error", "rid": rid, "text": "missing_images",
                "code": "missing_images", "missing_keys": missing,
            })
            return
        # Transparent refs: no inline base64 image should ever be sent on the wire once cached.
        assert "data:image" not in json.dumps(msg, ensure_ascii=False)
        await self.push({"type": "token", "rid": rid, "kind": "content", "text": "ok\n"})
        await self.push({
            "type": "done", "rid": rid, "finish": "stop", "cancelled": False,
            "engine_stopped": True,
            "usage": {"prompt_tokens": 10, "completion_tokens": 1,
                      "prompt_tokens_details": {"cached_tokens": 9}},
            "images": {"refs": refs, "inline": inline},
            "vision": {"cache_hits": refs, "cache_misses": 0},
        })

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


def test_ws_chat_image_frame_and_ref_helpers():
    mod = _load_ws_chat()
    raw = _jpeg()
    key = hashlib.sha256(raw).hexdigest()
    frame = b"SDIMG1" + bytes.fromhex(key) + bytes([1]) + raw
    cache: OrderedDict = OrderedDict()
    got_key, err = mod._ingest_image_frame(cache, frame)
    assert err is None and got_key == key
    assert cache[key] == _data_url(raw)
    # corrupted digest is rejected
    bad = b"SDIMG1" + bytes.fromhex("00" * 32) + bytes([1]) + raw
    _, err2 = mod._ingest_image_frame(OrderedDict(), bad)
    assert err2 == "sha256 mismatch"
    # ref expands back to the exact original data URL
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "screen"},
        {"type": "image_url", "image_url": {"url": f"sdimg://{key}"}},
    ]}]
    resolved, missing, refs, inline = mod._resolve_image_refs(msgs, cache)
    assert not missing and refs == 1 and inline == 0
    assert resolved[0]["content"][1]["image_url"]["url"] == _data_url(raw)
    # missing key is reported for client re-upload
    resolved2, missing2, _, _ = mod._resolve_image_refs(msgs, OrderedDict())
    assert resolved2 is None and missing2 == [key]


def _patch_connect_seq(monkeypatch, ws_list):
    seq = iter(ws_list)

    async def fake_connect(url, **kwargs):
        return next(seq)

    monkeypatch.setattr("skydive_agent.llm.ws_client.websockets.connect", fake_connect)


def test_ws_client_uploads_image_once_then_uses_refs(monkeypatch):
    mod = _load_ws_chat()
    ws = _ImageAwareWS(mod)
    _patch_connect_seq(monkeypatch, [ws])
    raw1, raw2 = _jpeg((40, 80, 140)), _jpeg((180, 60, 20))

    def msgs(raw: bytes):
        return [{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": _data_url(raw)}},
        ]}]

    async def run():
        llm = WsDualModeLLM(LLMConfig(transport="ws", ws_url="ws://127.0.0.1:8004"), session_id="s_img")
        c1 = [c async for c in llm.stream_fast_action(msgs(raw1))]
        assert "".join(c1) == "ok\n"
        assert llm.last_vision_stats == {"cache_hits": 1, "cache_misses": 0}
        assert ws.binary_count == 1 and ws.binary_bytes == 39 + len(raw1)
        gen1 = ws.sent_text[-1]
        assert gen1["messages"][0]["content"][1]["image_url"]["url"] == f"sdimg://{hashlib.sha256(raw1).hexdigest()}"
        # second call with the same screenshot: only a ref, zero image bytes uploaded
        c2 = [c async for c in llm.stream_fast_action(msgs(raw1))]
        assert "".join(c2) == "ok\n"
        assert ws.binary_count == 1
        gen2 = ws.sent_text[-1]
        assert gen2["messages"][0]["content"][1]["image_url"]["url"].startswith("sdimg://")
        # reflect with the same history also reuses the cached image
        res = await llm.reflect_low_thinking(msgs(raw1))
        assert res.content == "ok"
        assert ws.binary_count == 1
        # a brand-new screenshot is uploaded as a binary frame (raw JPEG, no base64 inflation)
        c3 = [c async for c in llm.stream_fast_action(msgs(raw2))]
        assert "".join(c3) == "ok\n"
        assert ws.binary_count == 2
        await llm.aclose()

    asyncio.run(run())


def test_ws_client_retries_on_missing_image_cache(monkeypatch):
    mod = _load_ws_chat()
    ws = _ImageAwareWS(mod, drop_cache_on_first_gen=True)
    _patch_connect_seq(monkeypatch, [ws])
    raw = _jpeg((20, 160, 90))
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _data_url(raw)}},
    ]}]

    async def run():
        llm = WsDualModeLLM(LLMConfig(transport="ws", ws_url="ws://127.0.0.1:8004"), session_id="s_miss")
        chunks = [c async for c in llm.stream_fast_action(messages)]
        assert "".join(chunks) == "ok\n"
        gens = [m for m in ws.sent_text if m.get("type") == "gen"]
        assert len(gens) == 2 and gens[0]["rid"] != gens[1]["rid"]
        assert ws.binary_count == 2  # first upload lost by server -> auto re-uploaded once
        assert hashlib.sha256(raw).hexdigest() in llm._uploaded_images
        await llm.aclose()

    asyncio.run(run())


def test_ws_client_reconnect_invalidates_and_reuploads(monkeypatch):
    mod = _load_ws_chat()
    ws1, ws2 = _ImageAwareWS(mod), _ImageAwareWS(mod)
    _patch_connect_seq(monkeypatch, [ws1, ws2])
    raw = _jpeg((90, 30, 170))
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _data_url(raw)}},
    ]}]

    async def run():
        llm = WsDualModeLLM(LLMConfig(transport="ws", ws_url="ws://127.0.0.1:8004"), session_id="s_rc")
        assert "".join([c async for c in llm.stream_fast_action(messages)]) == "ok\n"
        assert ws1.binary_count == 1 and ws2.binary_count == 0
        ws1.closed = True  # simulate server restart / connection drop: ws2 has an empty image cache
        assert "".join([c async for c in llm.stream_fast_action(messages)]) == "ok\n"
        assert ws2.binary_count == 1
        gens2 = [m for m in ws2.sent_text if m.get("type") == "gen"]
        assert len(gens2) == 2  # first gen on ws2 hit missing_images -> retried with upload
        await llm.aclose()

    asyncio.run(run())


def test_ws_chat_run_gen_converts_openai_messages_for_vision():
    mod = _load_ws_chat()
    seen = {}

    def fake_convert(req):
        seen["raw"] = req["messages"]
        msgs = []
        for m in req["messages"]:
            content = m.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if part.get("type") == "image_url":
                        parts.append({"type": "image", "source": part["image_url"]["url"]})
                    else:
                        parts.append(part)
                msgs.append({"role": m["role"], "content": parts})
            else:
                msgs.append(m)
        return msgs, None, {"enable_thinking": False}

    mod.openai_to_messages = fake_convert

    class _Out:
        def __init__(self):
            self.frames = []
            self.lock = __import__("threading").Lock()

        def put(self, fr):
            self.frames.append(fr)

        def register(self, rid, ev):
            pass

        def unregister(self, rid):
            pass

    class _Svc:
        def __init__(self):
            self.prepared_messages = None
            self.prepared_tools = "unset"
            self.prepared_kw = None

        def prepare(self, messages, tools, kw, max_new=None, cancel=None):
            self.prepared_messages = messages
            self.prepared_tools = tools
            self.prepared_kw = kw
            return [1, 2], False, 8

        def run(self, ids, thinking, tools, max_new, sampling, cancel):
            yield "done", {"finish": "stop", "completion_tokens": 0}

    out, svc = _Out(), _Svc()
    url = _data_url(_jpeg())
    mod._run_gen(svc, "rid_img", {
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": url}},
        ]}],
        "max_tokens": 8, "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False},
    }, out, None)
    assert svc.prepared_messages[0]["content"][1] == {"type": "image", "source": url}
    assert svc.prepared_tools is None
    assert svc.prepared_kw["enable_thinking"] is False
    assert svc.prepared_kw["reasoning_effort"] == "off"
    assert any(f.get("type") == "done" for f in out.frames)


def test_explicit_deployment_config_and_prune_guard(tmp_path, monkeypatch):
    # env override plumbed into LLMConfig
    toml = tmp_path / "c.toml"
    toml.write_text("[llm]\ntransport = 'ws'\n", encoding="utf-8")
    monkeypatch.setenv("SKYDIVE_LLM_DEPLOYMENT", "remote")
    assert load_config(str(toml)).llm.deployment == "remote"

    class _StubLLM:
        def __init__(self, cfg: LLMConfig, *, supports: bool, dedup: bool):
            self.cfg = cfg
            self._supports_image_cache = supports
            self._dedup_enabled = dedup

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    llm = _StubLLM(LLMConfig(base_url="http://8.160.124.134:8001/v1", deployment="local"), supports=False, dedup=False)
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=DryRunExecutor())  # type: ignore[arg-type]
    # explicit local wins over a remote-looking URL (SSH tunnel / public IP won't be misjudged)
    assert rt._llm_is_remote() is False and rt._should_prune_old_images() is False
    # explicit remote wins even with a loopback URL; prune only when no image cache/dedup
    llm.cfg.deployment = "remote"
    llm.cfg.base_url = "http://127.0.0.1:8000/v1"
    assert rt._llm_is_remote() is True and rt._should_prune_old_images() is True
    llm._supports_image_cache = True
    assert rt._should_prune_old_images() is False
    llm._supports_image_cache = False
    llm._dedup_enabled = True
    assert rt._should_prune_old_images() is False
    # auto keeps legacy URL heuristic for backward compatibility
    llm.cfg.deployment = "auto"
    llm._dedup_enabled = False
    llm.cfg.base_url = "http://127.0.0.1:8000/v1"
    assert rt._llm_is_remote() is False
    llm.cfg.base_url = "http://8.160.124.134:8001/v1"
    assert rt._llm_is_remote() is True
