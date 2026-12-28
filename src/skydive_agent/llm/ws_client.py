"""WS transport DualModeLLM（档2）：把 fast/reflect 调用走 Strata WS chat 端点。

上下文仍由 MiniSkydive 管理（System1/2 + 压缩），本类只做传输：
- 持久 WS 连接，gen 帧发完整 messages，token/done 帧流式回；
- 任务被 cancel（stop_current）时发**带内 cancel 帧** → 引擎窗口边界即停，
  不用断流、不用等 serve 的断流 watcher。这是相对 HTTP 路径的延迟收益所在。

实现 DualModeLLM 协议：stream_fast_action / reflect_low_thinking / aclose / for_session。
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator

import websockets

from ..config import LLMConfig
from .client import LLMCallResult, _valid_temperature


class WsDualModeLLM:
    def __init__(self, cfg: LLMConfig, *, session_id: str | None = None):
        self.cfg = cfg
        self.session_id = session_id or f"s_{uuid.uuid4().hex[:16]}"
        self.ws_url = cfg.ws_url or "ws://127.0.0.1:18004"
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = None
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._queues: dict[str, asyncio.Queue] = {}

    def for_session(self, session_id: str) -> "WsDualModeLLM":
        self.session_id = session_id
        return self

    async def _ensure(self) -> None:
        if self._ws is not None:
            return
        self._ws = await websockets.connect(self.ws_url, max_size=64 * 1024 * 1024,
                                            open_timeout=15)
        self._reader = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        try:
            async for raw in self._ws:
                m = json.loads(raw)
                q = self._queues.get(m.get("rid"))
                if q is not None:
                    q.put_nowait(m)
        except websockets.ConnectionClosed:
            pass
        except Exception:  # noqa: BLE001
            pass
        finally:
            for q in list(self._queues.values()):
                q.put_nowait({"type": "error", "text": "ws connection closed"})
            self._ws = None

    async def _start(self, messages: list[dict], params: dict) -> tuple[str, asyncio.Queue]:
        await self._ensure()
        rid = uuid.uuid4().hex
        q: asyncio.Queue = asyncio.Queue()
        self._queues[rid] = q
        frame = {"type": "gen", "rid": rid, "messages": messages, **params}
        await self._ws.send(json.dumps(frame, ensure_ascii=False))
        return rid, q

    async def _send_cancel(self, rid: str) -> None:
        try:
            if self._ws is not None:
                await asyncio.shield(self._ws.send(json.dumps({"type": "cancel", "rid": rid})))
        except Exception:  # noqa: BLE001
            pass

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.last_usage = {}
        self.last_ttft_ms = None
        t0 = time.perf_counter()
        params: dict[str, Any] = {"max_tokens": self.cfg.action_max_tokens,
                                  "reasoning_effort": "off", "stream": True}
        if _valid_temperature(self.cfg.action_temperature):
            params["temperature"] = self.cfg.action_temperature
        rid, q = await self._start(messages, params)
        try:
            while True:
                m = await q.get()
                t = m.get("type")
                if t == "token" and m.get("kind") == "content":
                    if self.last_ttft_ms is None:
                        self.last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                    yield m.get("text", "")
                elif t == "done":
                    self.last_usage = m.get("usage") or {}
                    break
                elif t == "error":
                    raise RuntimeError(f"WS fast error: {m.get('text', '')}")
        except asyncio.CancelledError:
            await self._send_cancel(rid)
            raise
        finally:
            self._queues.pop(rid, None)

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        t0 = time.perf_counter()
        params: dict[str, Any] = {"max_tokens": self.cfg.reflect_max_tokens,
                                  "reasoning_effort": self.cfg.reflect_reasoning_effort or "low",
                                  "stream": True, "response_format": {"type": "json_object"}}
        if _valid_temperature(self.cfg.reflect_temperature):
            params["temperature"] = self.cfg.reflect_temperature
        rid, q = await self._start(messages, params)
        content: list[str] = []
        reasoning: list[str] = []
        try:
            while True:
                m = await q.get()
                t = m.get("type")
                if t == "token":
                    (reasoning if m.get("kind") == "reasoning" else content).append(m.get("text", ""))
                elif t == "done":
                    self.last_usage = m.get("usage") or {}
                    break
                elif t == "error":
                    raise RuntimeError(f"WS reflect error: {m.get('text', '')}")
        except asyncio.CancelledError:
            await self._send_cancel(rid)
            raise
        finally:
            self._queues.pop(rid, None)
        return LLMCallResult(
            content="".join(content).strip(),
            reasoning_content="".join(reasoning).strip(),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            usage=self.last_usage,
        )

    async def prefill_cache(self, messages: list[dict[str, Any]]) -> float:
        # WS 路径不做独立 warm-prefill；前缀复用由引擎 conversation cache 自动处理
        return 0.0

    async def aclose(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:  # noqa: BLE001
                pass
        self._ws = None