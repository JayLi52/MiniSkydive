"""WS transport DualModeLLM（档2）：把 fast/reflect 调用走 Strata WS 端点。

两种端点：
- `transport=ws` → 8004 `ws_chat`（无状态）：每次 gen 发完整 messages + session/turn/trace 关联；
- `transport=ws_session` → 8003 `ws_session`（有状态 Session Manager，P1-1/P1-2）：服务端按
  `session_id` 保存上下文与版本；客户端只发增量 `append`（前缀一致时）或 `sync`（分叉/重连），
  支持 `pause`/`resume`（引擎窗口停→保留 partial→continue_final_message 续写）；
- 任务被 cancel（stop_current / VAD 立即打断）时发**带内 cancel 帧** → 引擎窗口边界即停；
  `state CANCEL_ACK` 表示服务端已收到，`done cancelled engine_stopped=true` 表示引擎真正停止；
- 结构化输出：与服务端 `response_format` 对齐（json_object 由服务端校验后整段返回）；
- 断线检测 / 单次重连 / 提前 break 兜底 cancel。

实现 DualModeLLM 协议：stream_fast_action / reflect_low_thinking / prefill_cache / aclose / for_session。
"""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
import time
import uuid
from typing import Any, AsyncIterator

import websockets

from .. import telemetry as perf
from ..config import LLMConfig
from .client import LLMCallResult, LLMRequestCancelled, _valid_temperature
from .strata_metrics import build_strata_metrics

_IMG_MAGIC = b"SDIMG1"  # binary upload frame: magic(6) + sha256(32) + mime(1) + raw JPEG/PNG
_IMG_MIME_TO_CODE = {"image/jpeg": 1, "image/jpg": 1, "image/png": 2}


class WsDualModeLLM:
    def __init__(self, cfg: LLMConfig, *, session_id: str | None = None):
        self.cfg = cfg
        self.session_id = session_id or f"s_{uuid.uuid4().hex[:16]}"
        self._stateful = str(getattr(cfg, "transport", "") or "").lower() == "ws_session"
        self._transport_name = "ws_session" if self._stateful else "ws"
        if self._stateful:
            self.ws_url = getattr(cfg, "ws_session_url", "") or cfg.ws_url or "ws://127.0.0.1:18003"
        else:
            self.ws_url = cfg.ws_url or "ws://127.0.0.1:18004"
        # P1-1: per-session client-side view of server state (message hashes + server version)
        self._session_track: dict[str, dict[str, Any]] = {}
        self._pending_session: dict[str, dict[str, Any]] = {}
        self.last_session_info: dict[str, Any] = {}
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = None
        self.last_resume_first_token_ms: float | None = None
        self.last_timings: dict[str, Any] = {}
        self.last_strata_metrics: dict[str, Any] = {}
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._queues: dict[str, asyncio.Queue] = {}
        self._session_ops: dict[str, str] = {}
        self._active: dict[str, dict[str, Any]] = {}
        self._recent: dict[str, dict[str, Any]] = {}
        # P0-5: content-addressed image cache on this WS connection (sha256 -> server-side bytes)
        self._supports_image_cache = True
        self._uploaded_images: set[str] = set()
        self.last_image_stats: dict[str, Any] = {}
        self.last_gen_bytes: int | None = None
        # P2 multi-model routing: optional HTTP cloud fallback when the primary WS endpoint fails
        self._fallback: Any = None
        self._primary_down_until: float = 0.0
        self.last_route: str = "primary"
        self.last_fallback_reason: str | None = None
        # P2 adaptive load routing: recent primary fast TTFT samples drive a short fallback window
        self._load_until: float = 0.0
        self._load_active: bool = False
        self._slow_streak: int = 0
        self._last_fast_ttft_ms: float | None = None

    def for_session(self, session_id: str) -> "WsDualModeLLM":
        self.session_id = session_id
        return self

    # ------------------------------------------------------------------ P2 cloud fallback routing
    def _fallback_url(self) -> str:
        fb = (getattr(self.cfg, "fallback_base_url", "") or "").strip().rstrip("/")
        if not fb:
            return ""
        primary = (getattr(self.cfg, "base_url", "") or "").strip().rstrip("/")
        if fb == primary:
            return ""
        if not fb.endswith("/v1"):
            fb = f"{fb}/v1"
        return fb

    def _fallback_ready(self) -> bool:
        return bool(self._fallback_url())

    def _get_fallback(self):
        """Lazily create the OpenAI-compatible HTTP fallback client (e.g. Bailian qwen4-max / qwen3.8-flash)."""
        if not self._fallback_ready():
            return None
        if self._fallback is None:
            from .client import UnifiedDualModeLLM
            fb_url = self._fallback_url()
            fb_key = self.cfg.fallback_api_key() or ""
            fb_cfg = dataclasses.replace(
                self.cfg,
                base_url=fb_url,
                model=(getattr(self.cfg, "fallback_model", "") or self.cfg.model).strip(),
                api_key_value=fb_key,
                api_key_cleared=False,
                api_key_ignore_env=True,
                transport="http",
                fallback_base_url="",
                fallback_model="",
                fallback_api_key_value="",
            )
            self._fallback = UnifiedDualModeLLM(fb_cfg, session_id=self.session_id)
            # cloud endpoints do not expose the local image-dedup health probe
            self._fallback._dedup_checked = True
            self._fallback._dedup_enabled = False
            print(f"[WS FALLBACK] configured cloud fallback -> {fb_url} ({fb_cfg.model})", flush=True)
        return self._fallback

    def _adaptive_settings(self) -> tuple[bool, float, int, float]:
        enabled = bool(getattr(self.cfg, "adaptive_routing", True))
        threshold = float(getattr(self.cfg, "adaptive_fast_ttft_ms", 2500.0) or 0.0)
        streak = max(1, int(getattr(self.cfg, "adaptive_slow_streak", 2) or 1))
        cooldown = max(0.0, float(getattr(self.cfg, "adaptive_cooldown_s", 20.0) or 0.0))
        return enabled, threshold, streak, cooldown

    def _adaptive_enabled(self) -> bool:
        enabled, threshold, _streak, cooldown = self._adaptive_settings()
        return enabled and threshold > 0 and cooldown > 0

    def _direct_fallback_reason(self) -> str | None:
        if not self._fallback_ready():
            return None
        now = time.monotonic()
        if now < self._primary_down_until:
            return "primary_down_cooldown"
        if self._adaptive_enabled() and now < self._load_until:
            return "primary_overloaded"
        return None

    def _should_use_fallback_direct(self) -> bool:
        return self._direct_fallback_reason() is not None

    def _note_primary_latency(self, call: str, ttft_ms: float | None) -> None:
        """Track primary latency samples to dynamically switch models under real-time load."""
        now = time.monotonic()
        if self._load_active and now >= self._load_until:
            self._load_active = False
            self._load_until = 0.0
            self._slow_streak = 0
            perf.perf_event("llm.route.recover", call=call, transport=self._transport_name)
            print("[WS ROUTE] primary recovered after load cooldown; routing back to primary", flush=True)
        if not self._adaptive_enabled() or ttft_ms is None:
            return
        _enabled, threshold, need_streak, cooldown = self._adaptive_settings()
        self._last_fast_ttft_ms = round(float(ttft_ms), 1)
        if float(ttft_ms) >= threshold:
            self._slow_streak += 1
            if self._slow_streak >= need_streak and now >= self._load_until:
                self._load_until = now + cooldown
                self._load_active = True
                self._slow_streak = 0
                fb_model = (self._fallback.cfg.model if self._fallback is not None
                            else (getattr(self.cfg, "fallback_model", "") or self.cfg.model))
                perf.perf_event(
                    "llm.route.load", call=call, transport=self._transport_name,
                    ttft_ms=self._last_fast_ttft_ms, threshold_ms=threshold,
                    streak=need_streak, cooldown_s=cooldown, to_model=fb_model,
                )
                print(
                    f"[WS ROUTE] primary slow ({self._last_fast_ttft_ms}ms >= {threshold}ms x{need_streak}); "
                    f"routing to {fb_model} for {cooldown:.0f}s",
                    flush=True,
                )
        else:
            self._slow_streak = 0

    def _mark_primary_failure(self, call: str, exc: BaseException, *, yielded: bool = False) -> None:
        cooldown = float(getattr(self.cfg, "fallback_cooldown_s", 30.0) or 0.0)
        if cooldown > 0:
            self._primary_down_until = time.monotonic() + cooldown
        self._slow_streak = 0
        reason = f"{type(exc).__name__}: {str(exc)[:120]}"
        self.last_route = "fallback"
        self.last_fallback_reason = reason
        fb_model = (self._fallback.cfg.model if self._fallback is not None
                    else (getattr(self.cfg, "fallback_model", "") or self.cfg.model))
        perf.perf_event(
            "llm.fallback", call=call, from_transport=self._transport_name, to="http",
            model=fb_model, reason=reason, cooldown_s=cooldown, yielded=yielded,
        )
        print(f"[WS FALLBACK] {call} primary failed ({reason}); routing to {fb_model} for {cooldown:.0f}s", flush=True)

    async def _stream_fallback_fast(self, messages: list[dict[str, Any]], reason: str):
        fb = self._get_fallback()
        if fb is None:
            raise RuntimeError("fallback LLM not configured")
        self.last_route = "fallback"
        self.last_fallback_reason = reason
        self.last_usage = {}
        self.last_ttft_ms = None
        self.last_vision_stats = {}
        t0 = time.perf_counter()
        child = fb.for_session(self.session_id)
        perf.perf_event("llm.fallback.start", call="fast", from_transport=self._transport_name,
                        model=fb.cfg.model, reason=str(reason)[:160])
        status = "ok"
        try:
            async for chunk in child.stream_fast_action(messages):
                yield chunk
        except (asyncio.CancelledError, LLMRequestCancelled):
            status = "cancelled"
            raise
        except Exception:
            status = "error"
            raise
        finally:
            self.last_usage = dict(child.last_usage or {})
            self.last_ttft_ms = child.last_ttft_ms
            perf.perf_event(
                "llm.fallback.end", call="fast", from_transport=self._transport_name,
                model=fb.cfg.model, status=status,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ttft_ms=round(child.last_ttft_ms, 1) if child.last_ttft_ms is not None else None,
            )

    async def _reflect_fallback(self, messages: list[dict[str, Any]], lightweight: bool, reason: str) -> LLMCallResult:
        fb = self._get_fallback()
        if fb is None:
            raise RuntimeError("fallback LLM not configured")
        self.last_route = "fallback"
        self.last_fallback_reason = reason
        self.last_vision_stats = {}
        t0 = time.perf_counter()
        child = fb.for_session(self.session_id)
        perf.perf_event("llm.fallback.start", call="reflect", from_transport=self._transport_name,
                        model=fb.cfg.model, reason=str(reason)[:160], lightweight=bool(lightweight))
        status = "ok"
        try:
            res = await child.reflect_low_thinking(messages, lightweight=lightweight)
            self.last_usage = dict(child.last_usage or {})
            return res
        except (asyncio.CancelledError, LLMRequestCancelled):
            status = "cancelled"
            raise
        except Exception:
            status = "error"
            raise
        finally:
            perf.perf_event(
                "llm.fallback.end", call="reflect", from_transport=self._transport_name,
                model=fb.cfg.model, status=status,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 1), lightweight=bool(lightweight),
            )

    async def _ensure(self) -> None:
        if self._ws is not None and getattr(self._ws, "closed", False):
            self._ws = None
        if self._ws is not None:
            return
        self._ws = await websockets.connect(
            self.ws_url,
            max_size=64 * 1024 * 1024,
            open_timeout=15,
            ping_interval=20,
            ping_timeout=20,
        )
        # A new connection has a fresh server-side image cache: re-upload on demand.
        self._uploaded_images.clear()
        self._reader = asyncio.create_task(self._read_loop())

    async def _reconnect(self) -> None:
        old = self._ws
        self._ws = None
        if old is not None:
            try:
                await old.close()
            except Exception:  # noqa: BLE001
                pass
        if self._reader is not None and not self._reader.done():
            self._reader.cancel()
        self._reader = None
        await self._ensure()

    @staticmethod
    def _trace_fields(info: dict[str, Any] | None) -> dict[str, Any]:
        """Tie reader-task telemetry back to the trace/turn that issued the request."""
        tr = (info or {}).get("trace") or {}
        out: dict[str, Any] = {}
        for key in ("session_id", "trace_id", "turn_id"):
            if tr.get(key):
                out[key] = tr[key]
        return out

    def _apply_session_done(self, rid: str, msg: dict[str, Any]) -> None:
        pend = self._pending_session.pop(rid, None)
        if not pend or msg.get("type") != "done":
            return
        sess = msg.get("session") if isinstance(msg.get("session"), dict) else {}
        if sess.get("version") is not None:
            try:
                ver = int(sess["version"])
            except Exception:  # noqa: BLE001
                ver = None
            if ver is not None:
                self._session_track[pend["sid"]] = {"hashes": pend["hashes"], "version": ver}
                self.last_session_info = {
                    "session_id": pend["sid"],
                    "version": ver,
                    "messages": sess.get("messages"),
                    "appended": sess.get("appended"),
                    "synced": bool(sess.get("synced")),
                    "trimmed": sess.get("trimmed"),
                    "mode": pend.get("mode"),
                }

    def _resolve_pending(self, rid: str, msg: dict[str, Any]) -> None:
        info = self._active.get(rid)
        t = msg.get("type")
        if not info:
            if t in ("done", "error") and not msg.get("paused"):
                self._pending_session.pop(rid, None)
            return
        if t == "state" and msg.get("state") in ("CANCEL_ACK", "PAUSE_ACK", "RESUME_ACK"):
            if msg.get("state") == "CANCEL_ACK":
                found = bool(msg.get("found"))
                self._recent.setdefault(rid, {})["ack_found"] = found
                fut = info.get("ack")
                if fut is not None and not fut.done():
                    fut.set_result(found)
                if info.get("t_cancel") is not None and not info.get("ack_logged"):
                    info["ack_logged"] = True
                    info["t_cancel_ack"] = time.perf_counter()
                    perf.perf_event(
                        "llm.cancel.ack",
                        request_id=rid,
                        transport=self._transport_name,
                        ack_ms=round((time.perf_counter() - info["t_cancel"]) * 1000.0, 1),
                        found=found,
                        **self._trace_fields(info),
                    )
            elif msg.get("state") == "PAUSE_ACK":
                info["pause_ack_at"] = time.perf_counter()
                self._recent.setdefault(rid, {})["pause_ack"] = True
                perf.perf_event(
                    "llm.pause.ack",
                    request_id=rid,
                    transport=self._transport_name,
                    found=bool(msg.get("found")),
                    matched_kind=msg.get("kind"),
                    ack_ms=round((info["pause_ack_at"] - info["t_pause"]) * 1000.0, 1)
                    if info.get("t_pause") is not None else None,
                    **self._trace_fields(info),
                )
            return
        if t == "done":
            if msg.get("paused") and not msg.get("cancelled"):
                # pause ack: engine stopped and partial is kept by the server; keep the stream alive
                info["paused"] = True
                info["pause_done_at"] = time.perf_counter()
                self._apply_session_done(rid, msg)
                self._recent.setdefault(rid, {})["paused"] = msg
                perf.perf_event(
                    "llm.pause.done",
                    request_id=rid,
                    transport=self._transport_name,
                    finish=msg.get("finish"),
                    paused_chars=msg.get("paused_chars"),
                    engine_stopped=bool(msg.get("engine_stopped")),
                    **self._trace_fields(info),
                )
                if info.get("resume_requested"):
                    info["resume_requested"] = False
                    info["paused"] = False
                    info["t_resume"] = time.perf_counter()
                    asyncio.create_task(self._send_control("resume", rid))
                return
            info["done_seen"] = True
            info["paused"] = False
            self._apply_session_done(rid, msg)
            self._recent.setdefault(rid, {})["done"] = msg
            if len(self._recent) > 64:
                for old in list(self._recent)[: len(self._recent) - 64]:
                    self._recent.pop(old, None)
            fut = info.get("done")
            if fut is not None and not fut.done():
                fut.set_result(msg)
            if info.get("t_cancel") is not None and not info.get("done_logged"):
                info["done_logged"] = True
                perf.perf_event(
                    "llm.cancel.done",
                    request_id=rid,
                    transport=self._transport_name,
                    done_ms=round((time.perf_counter() - info["t_cancel"]) * 1000.0, 1),
                    cancelled=bool(msg.get("cancelled")),
                    engine_stopped=bool(msg.get("engine_stopped")),
                    finish=msg.get("finish"),
                    **self._trace_fields(info),
                )
            _rec = self._recent.setdefault(rid, {})
            _rec["cancel_t"] = info.get("t_cancel")
            _rec["cancel_ack_t"] = info.get("t_cancel_ack")
            _rec["cancel_done_t"] = time.perf_counter()
            _rec["engine_stopped"] = bool(msg.get("engine_stopped"))
            self._active.pop(rid, None)
            return
        if t == "error":
            self._pending_session.pop(rid, None)
            info["done_seen"] = True
            self._recent.setdefault(rid, {})["done"] = msg
            if len(self._recent) > 64:
                for old in list(self._recent)[: len(self._recent) - 64]:
                    self._recent.pop(old, None)
            fut = info.get("done")
            if fut is not None and not fut.done():
                fut.set_result(msg)
            if info.get("t_cancel") is not None and not info.get("done_logged"):
                info["done_logged"] = True
                perf.perf_event(
                    "llm.cancel.done",
                    request_id=rid,
                    transport=self._transport_name,
                    done_ms=round((time.perf_counter() - info["t_cancel"]) * 1000.0, 1),
                    cancelled=True,
                    engine_stopped=bool(msg.get("engine_stopped")),
                    finish="error",
                    **self._trace_fields(info),
                )
            self._active.pop(rid, None)
            return
        # any other frame (token) passes through to the queue in _read_loop

    async def _read_loop(self) -> None:
        ws = self._ws
        try:
            async for raw in ws:
                try:
                    m = json.loads(raw)
                except Exception:  # noqa: BLE001
                    continue
                rid = m.get("rid")
                self._resolve_pending(rid, m)
                if m.get("type") == "state":
                    continue
                q = self._queues.get(rid)
                if q is not None:
                    q.put_nowait(m)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            pass
        finally:
            if self._ws is ws:
                self._ws = None
            for rid, q in list(self._queues.items()):
                q.put_nowait({"type": "error", "text": "ws connection closed"})
            for rid, info in list(self._active.items()):
                for key in ("ack", "done"):
                    fut = info.get(key)
                    if fut is not None and not fut.done():
                        fut.set_result({"type": "error", "text": "ws connection closed"})
                self._active.pop(rid, None)

    @staticmethod
    def _msg_hash(msg: dict[str, Any]) -> str:
        try:
            blob = json.dumps(msg, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except Exception:  # noqa: BLE001
            blob = str(msg)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]

    async def _start(self, messages: list[dict], params: dict, *, force_sync: bool = False) -> tuple[str, asyncio.Queue]:
        await self._ensure()
        rid = uuid.uuid4().hex
        q: asyncio.Queue = asyncio.Queue()
        frame: dict[str, Any] = {"type": "gen", "rid": rid, **params}
        sid = self.session_id
        if sid:
            frame["session_id"] = sid
        pending: dict[str, Any] | None = None
        if self._stateful and sid:
            # P1-1: incremental context — send only the suffix appended since the server's known prefix,
            # or a full sync when the prefix diverged (compaction/rollover/reconnect/new request).
            hashes = [self._msg_hash(m) for m in messages]
            track = self._session_track.get(sid)
            prefix = (track or {}).get("hashes") or []
            can_append = (
                not force_sync
                and track is not None
                and len(hashes) >= len(prefix)
                and hashes[: len(prefix)] == prefix
            )
            if can_append:
                suffix = messages[len(prefix):]
                frame["base_version"] = int(track.get("version", 0))
                if suffix:
                    frame["append"] = suffix
                pending = {"sid": sid, "hashes": hashes, "mode": "append"}
            else:
                frame["sync"] = messages
                pending = {"sid": sid, "hashes": hashes, "mode": "sync"}
        else:
            frame["messages"] = messages
        ctx = perf.current_trace()
        if ctx.get("turn_id"):
            frame["turn_id"] = ctx["turn_id"]
        if ctx.get("trace_id"):
            frame["trace_id"] = ctx["trace_id"]
        payload = json.dumps(frame, ensure_ascii=False)
        self.last_gen_bytes = len(payload.encode("utf-8"))
        loop = asyncio.get_running_loop()
        self._session_ops[rid] = (pending.get("mode") if pending is not None else "none")
        self._active[rid] = {
            "ack": loop.create_future(),
            "done": loop.create_future(),
            "t_cancel": None,
            "ts": time.perf_counter(),
            "trace": ctx,
            "session_op": (pending.get("mode") if pending is not None else "none"),
        }
        self._queues[rid] = q
        if pending is not None:
            self._pending_session[rid] = pending
        try:
            await self._ws.send(payload)
        except Exception:  # noqa: BLE001
            # connection died between ensure and send: one reconnect attempt
            self._queues.pop(rid, None)
            self._pending_session.pop(rid, None)
            await self._reconnect()
            self._queues[rid] = q
            if pending is not None:
                self._pending_session[rid] = pending
            await self._ws.send(payload)
        return rid, q

    async def _send_control(self, kind: str, rid: str) -> bool:
        """Send a control frame (cancel / pause / resume) for one request id."""
        try:
            if self._ws is not None:
                await asyncio.shield(self._ws.send(json.dumps({"type": kind, "rid": rid})))
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    async def _send_cancel(self, rid: str) -> bool:
        info = self._active.get(rid)
        if info is not None and info.get("t_cancel") is None:
            info["t_cancel"] = time.perf_counter()
        ok = await self._send_control("cancel", rid)
        if ok:
            perf.perf_event("llm.cancel.sent", request_id=rid, transport=self._transport_name, **self._trace_fields(info))
        return ok

    async def pause_active(self, reason: str = "") -> list[str]:
        """P1-2: pause every in-flight generation at the next engine window, keeping partial text.

        Server replies `state PAUSE_ACK` (control received) then `done paused=true
        engine_stopped=true` (engine actually stopped; partial buffered server-side). The
        stream stays open; call `resume_active()` to continue or `cancel_active()` to drop.
        """
        rids = [rid for rid in list(self._active) if rid in self._queues]
        for rid in rids:
            info = self._active.get(rid)
            if info is not None:
                info["self_pause"] = True
                info["resume_requested"] = False
                info["pause_reason"] = reason
                if info.get("t_pause") is None:
                    info["t_pause"] = time.perf_counter()
            perf.perf_event("llm.pause.sent", request_id=rid, transport=self._transport_name,
                            reason=reason, **self._trace_fields(info))
            await self._send_control("pause", rid)
        return rids

    async def resume_active(self, rid: str | None = None) -> list[str]:
        """P1-2: resume a paused generation on the same rid (continues partial or reruns)."""
        if rid is not None:
            targets = [rid] if rid in self._active else []
        else:
            targets = [r for r, i in list(self._active.items())
                       if i.get("paused") or i.get("self_pause") or i.get("resume_requested")]
        sent: list[str] = []
        for r in targets:
            info = self._active.get(r)
            if info is None:
                continue
            if info.get("paused"):
                info["paused"] = False
                info["self_pause"] = False
                info["t_resume"] = time.perf_counter()
                if await self._send_control("resume", r):
                    sent.append(r)
                    perf.perf_event("llm.pause.resume", request_id=r, transport=self._transport_name,
                                    **self._trace_fields(info))
            else:
                # pause done not seen yet: send resume as soon as the server confirms paused
                info["resume_requested"] = True
                sent.append(r)
        return sent

    async def cancel_active(self, reason: str = "") -> list[str]:
        """Send in-band cancel for every in-flight generation on this connection.

        Returns the cancelled request ids. The server replies `state CANCEL_ACK`
        (received) and later `done cancelled engine_stopped=true` (engine stopped);
        consumers that are still awaiting the stream receive `LLMRequestCancelled`.
        """
        rids = [rid for rid in list(self._active) if rid in self._queues]
        for rid in rids:
            info = self._active.get(rid)
            if info is not None:
                info["self_cancel"] = False
                info["cancel_reason"] = reason
            await self._send_cancel(rid)
        return rids

    async def cancel_and_wait(self, rid: str, *, timeout: float = 2.0) -> dict[str, Any]:
        """Wait until the engine confirms it stopped for this rid (best effort)."""
        info = self._active.get(rid)
        if info is None:
            recent = self._recent.get(rid) or {}
            done = recent.get("done")
            if isinstance(done, dict):
                return {"found": bool(recent.get("ack_found", False)),
                        "engine_stopped": bool(done.get("engine_stopped")), "msg": done}
            return {"found": False, "engine_stopped": False, "error": "unknown_or_finished_rid"}
        try:
            await self._send_cancel(rid)
            ack = await asyncio.wait_for(asyncio.shield(info["ack"]), timeout=timeout)
            done = await asyncio.wait_for(asyncio.shield(info["done"]), timeout=timeout)
            recent = self._recent.get(rid) or {}
            if ack in (None, asyncio.CancelledError):
                ack = recent.get("ack_found", False)
            return {"found": bool(ack) if not isinstance(ack, dict) else ack,
                    "engine_stopped": bool(isinstance(done, dict) and done.get("engine_stopped")),
                    "msg": done}
        except Exception as exc:  # noqa: BLE001
            recent = self._recent.get(rid) or {}
            done = recent.get("done")
            if isinstance(done, dict):
                return {"found": bool(recent.get("ack_found", False)),
                        "engine_stopped": bool(done.get("engine_stopped")), "msg": done}
            return {"found": False, "engine_stopped": False, "error": f"{type(exc).__name__}: {exc}"}

    def _prepare_image_refs(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[tuple[str, bytes, int]], dict[str, Any]]:
        """Replace inline base64 screenshots with `sdimg://<sha256>` refs; collect only new raw uploads."""
        t0 = time.perf_counter()
        out_msgs: list[dict[str, Any]] = []
        new_images: list[tuple[str, bytes, int]] = []
        queued: set[str] = set()
        total = cached = 0
        upload_bytes = 0
        data_url_bytes = 0
        for msg in messages:
            content = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(content, list):
                out_msgs.append(msg)
                continue
            parts: list[Any] = []
            changed = False
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    iu = part.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else None
                    if isinstance(url, str) and url.startswith("sdimg://"):
                        total += 1
                        cached += 1
                        parts.append(part)
                        continue
                    if isinstance(url, str) and url.startswith("data:image/"):
                        try:
                            head, b64 = url.split(",", 1)
                            mime = head[5:].split(";", 1)[0].strip().lower() or "image/jpeg"
                            raw = base64.b64decode(b64)
                            key = hashlib.sha256(raw).hexdigest()
                        except Exception:  # noqa: BLE001
                            parts.append(part)
                            continue
                        total += 1
                        data_url_bytes += len(url)
                        ref_part = {"type": "image_url", "image_url": {"url": f"sdimg://{key}"}}
                        if key in self._uploaded_images or key in queued:
                            cached += 1
                        else:
                            queued.add(key)
                            code = _IMG_MIME_TO_CODE.get(mime, 1)
                            new_images.append((key, raw, code))
                            upload_bytes += len(_IMG_MAGIC) + 32 + 1 + len(raw)
                        parts.append(ref_part)
                        changed = True
                        continue
                parts.append(part)
            out_msgs.append({**msg, "content": parts} if changed else msg)
        stats = {
            "images": total,
            "images_sent": len(new_images),
            "images_cached": cached,
            "upload_bytes": upload_bytes,
            "data_url_bytes": data_url_bytes,
            "inline_bytes_saved": max(0, data_url_bytes - upload_bytes - total * 100),
            "encode_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return out_msgs, new_images, stats

    async def _prepare_and_upload(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Send only uncached screenshots as binary frames, then return ref-substituted messages."""
        async def attempt() -> tuple[list[dict[str, Any]], dict[str, Any]]:
            wire, new_images, stats = self._prepare_image_refs(messages)
            for key, raw, mime_code in new_images:
                frame = _IMG_MAGIC + bytes.fromhex(key) + bytes([mime_code]) + raw
                await self._ensure()
                await self._ws.send(frame)
                self._uploaded_images.add(key)
            return wire, stats

        try:
            wire, stats = await attempt()
        except Exception:  # noqa: BLE001
            # connection died mid-upload: new connection has an empty server cache -> resend all once
            self._uploaded_images.clear()
            await self._reconnect()
            wire, stats = await attempt()
        self.last_image_stats = dict(stats)
        if stats.get("images"):
            perf.perf_event("image.transfer", transport=self._transport_name, **stats)
        return wire, stats

    def _transfer_fields(self) -> dict[str, Any]:
        st = self.last_image_stats or {}
        return {
            "payload_bytes": self.last_gen_bytes,
            "images": st.get("images"),
            "images_sent": st.get("images_sent"),
            "images_cached": st.get("images_cached"),
            "upload_bytes": st.get("upload_bytes"),
        }

    async def _retry_missing_images(
        self,
        *,
        rid: str,
        missing: list[str],
        original_messages: list[dict[str, Any]],
        params: dict[str, Any],
        call: str,
        label: str,
    ) -> tuple[str, asyncio.Queue]:
        """Server image cache lost keys (eviction/restart): resend them and retry the gen once."""
        perf.perf_event("llm.request.end", request_id=rid, transport=self._transport_name, call=call, status="retry", error="missing_images")
        perf.perf_event("image.cache.miss", request_id=rid, transport=self._transport_name, call=call, missing=len(missing))
        self._queues.pop(rid, None)
        self._pending_session.pop(rid, None)
        old_info = self._active.pop(rid, None)
        if old_info:
            for key_f in ("ack", "done"):
                fut = old_info.get(key_f)
                if fut is not None and not fut.done():
                    fut.set_result({"type": "error", "text": "missing_images_retry"})
        if missing:
            self._uploaded_images.difference_update(missing)
        else:
            self._uploaded_images.clear()
        wire, _stats = await self._prepare_and_upload(original_messages)
        new_rid, new_q = await self._start(wire, params)
        perf.perf_event(
            "llm.request.start", request_id=new_rid, transport=self._transport_name, call=call,
            messages=len(wire), max_tokens=params.get("max_tokens"), stream=True, image_retry=True,
            **self._transfer_fields(),
        )
        print(f"[WS {label}] image cache miss ({len(missing)} keys) -> re-uploaded and retried rid={new_rid[:8]}", flush=True)
        return new_rid, new_q

    async def _session_resync_start(
        self, *, rid: str, wire_messages: list[dict], params: dict[str, Any], call: str, label: str
    ) -> tuple[str, asyncio.Queue]:
        """Server lost the session or versions diverged: drop local view and resend full context once."""
        perf.perf_event("llm.request.end", request_id=rid, transport=self._transport_name, call=call,
                        status="retry", error="session_resync")
        perf.perf_event("llm.session.resync", request_id=rid, transport=self._transport_name, call=call)
        self._queues.pop(rid, None)
        self._pending_session.pop(rid, None)
        old_info = self._active.pop(rid, None)
        if old_info:
            for key_f in ("ack", "done"):
                fut = old_info.get(key_f)
                if fut is not None and not fut.done():
                    fut.set_result({"type": "error", "text": "session_resync_retry"})
        self._session_track.pop(self.session_id, None)
        new_rid, new_q = await self._start(wire_messages, params, force_sync=True)
        perf.perf_event(
            "llm.request.start", request_id=new_rid, transport=self._transport_name, call=call,
            messages=len(wire_messages), max_tokens=params.get("max_tokens"), stream=True,
            session_resync=True, **self._transfer_fields(),
        )
        print(f"[WS {label}] session state conflict -> resynced full context rid={new_rid[:8]}", flush=True)
        return new_rid, new_q

    def _fast_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "max_tokens": self.cfg.action_max_tokens,
            "reasoning_effort": "off",
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if _valid_temperature(self.cfg.action_temperature):
            params["temperature"] = self.cfg.action_temperature
        return params

    async def _stream_fast_primary(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.last_usage = {}
        self.last_ttft_ms = None
        self.last_resume_first_token_ms = None
        self.last_vision_stats = {}
        self.last_timings = {}
        self.last_strata_metrics = {}
        t0 = time.perf_counter()
        params = self._fast_params()
        original_messages = messages
        wire_messages, _img_stats = await self._prepare_and_upload(original_messages)
        rid, q = await self._start(wire_messages, params)
        perf.perf_event(
            "llm.request.start", request_id=rid, transport=self._transport_name, call="fast",
            messages=len(wire_messages), max_tokens=params.get("max_tokens"), stream=True,
            session_op=self._session_ops.get(rid),
            **self._transfer_fields(),
        )
        finished = False
        image_retry = False
        session_retry = False
        try:
            while True:
                m = await q.get()
                t = m.get("type")
                if t == "token" and m.get("kind") == "content":
                    if m.get("resumed") and self.last_resume_first_token_ms is None:
                        info_r = self._active.get(rid) or {}
                        if info_r.get("t_resume") is not None:
                            self.last_resume_first_token_ms = (time.perf_counter() - info_r["t_resume"]) * 1000.0
                    if self.last_ttft_ms is None:
                        self.last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                        perf.perf_event(
                            "llm.first_token", request_id=rid, transport=self._transport_name, call="fast",
                            ttft_ms=round(self.last_ttft_ms, 1),
                        )
                    yield m.get("text", "")
                elif t == "done":
                    if m.get("paused") and not m.get("cancelled"):
                        # paused: server kept partial text; keep waiting for resumed tokens on this rid
                        continue
                    finished = True
                    self.last_usage = m.get("usage") or {}
                    usage = self.last_usage if isinstance(self.last_usage, dict) else {}
                    vision_info = m.get("vision") if isinstance(m.get("vision"), dict) else {}
                    self.last_vision_stats = dict(vision_info)
                    cancelled = bool(m.get("cancelled"))
                    timings = m.get("timings") if isinstance(m.get("timings"), dict) else {}
                    self.last_timings = dict(timings)
                    rec = self._recent.get(rid) or {}
                    cancel_t = rec.get("cancel_t")
                    cancel_ack_ms = (
                        round((rec["cancel_ack_t"] - cancel_t) * 1000.0, 1)
                        if cancel_t is not None and rec.get("cancel_ack_t") is not None else None
                    )
                    cancel_done_ms = (
                        round((rec["cancel_done_t"] - cancel_t) * 1000.0, 1)
                        if cancel_t is not None and rec.get("cancel_done_t") is not None else None
                    )
                    cancel_stop_ms = cancel_done_ms if (cancel_done_ms is not None and rec.get("engine_stopped")) else None
                    metrics = build_strata_metrics(
                        usage, timings,
                        total_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        cancel_ack_ms=cancel_ack_ms,
                        cancel_done_ms=cancel_done_ms,
                        cancel_stop_ms=cancel_stop_ms,
                        vision=vision_info,
                    )
                    self.last_strata_metrics = metrics
                    perf.perf_event(
                        "llm.request.end", request_id=rid, transport=self._transport_name, call="fast",
                        status="cancelled" if cancelled else "ok",
                        ttft_ms=round(self.last_ttft_ms, 1) if self.last_ttft_ms is not None else None,
                        **metrics,
                        session_op=self._session_ops.get(rid),
                    )
                    perf.perf_event(
                        "llm.strata.stats", request_id=rid, transport=self._transport_name, call="fast",
                        **metrics,
                    )
                    info = self._active.get(rid) or {}
                    if cancelled and not info.get("self_cancel"):
                        raise LLMRequestCancelled("fast request cancelled by server")
                    break
                elif t == "error":
                    if m.get("code") == "missing_images" and not image_retry:
                        image_retry = True
                        rid, q = await self._retry_missing_images(
                            rid=rid,
                            missing=[str(k) for k in (m.get("missing_keys") or [])],
                            original_messages=original_messages,
                            params=params,
                            call="fast",
                            label="fast",
                        )
                        continue
                    if m.get("code") in ("version_conflict", "unknown_session") and self._stateful and not session_retry:
                        session_retry = True
                        rid, q = await self._session_resync_start(
                            rid=rid, wire_messages=wire_messages, params=params, call="fast", label="fast",
                        )
                        continue
                    finished = True
                    perf.perf_event(
                        "llm.request.end", request_id=rid, transport=self._transport_name, call="fast",
                        status="error", total_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        error=str(m.get("text", ""))[:80],
                        session_op=self._session_ops.get(rid),
                    )
                    raise RuntimeError(f"WS fast error: {m.get('text', '')}")
        except asyncio.CancelledError:
            info = self._active.get(rid)
            if info is not None:
                info["self_cancel"] = True
            await self._send_cancel(rid)
            raise
        finally:
            self._queues.pop(rid, None)
            self._session_ops.pop(rid, None)
            info = self._active.get(rid)
            if not finished and info is not None and not info.get("self_cancel") and not info.get("done_seen"):
                # consumer stopped early (break / aclose): best-effort in-band cancel
                info["self_cancel"] = True
                try:
                    await self._send_cancel(rid)
                except Exception:  # noqa: BLE001
                    pass

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        """Route to primary WS, falling back to the configured cloud HTTP model on failure."""
        self.last_route = "primary"
        self.last_fallback_reason = None
        direct_reason = self._direct_fallback_reason()
        if direct_reason:
            self.last_route = "fallback"
            self.last_fallback_reason = direct_reason
            fb_model = (self._fallback.cfg.model if self._fallback is not None
                        else (getattr(self.cfg, "fallback_model", "") or self.cfg.model))
            perf.perf_event("llm.fallback", call="fast", from_transport=self._transport_name, to="http",
                            model=fb_model, reason=direct_reason, direct=True)
            async for chunk in self._stream_fallback_fast(messages, direct_reason):
                yield chunk
            return
        yielded = False
        inner = self._stream_fast_primary(messages)
        try:
            async for chunk in inner:
                yielded = True
                yield chunk
            self._primary_down_until = 0.0
            self._note_primary_latency("fast", self.last_ttft_ms)
        except (asyncio.CancelledError, LLMRequestCancelled):
            raise
        except Exception as exc:  # noqa: BLE001
            if yielded or not self._fallback_ready():
                raise
            self._mark_primary_failure("fast", exc, yielded=False)
            async for chunk in self._stream_fallback_fast(messages, self.last_fallback_reason or "primary_error"):
                yield chunk
        finally:
            # Ensure early consumer break/close still runs the primary generator's cancel-in-finally.
            aclose = getattr(inner, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:  # noqa: BLE001
                    pass

    async def _reflect_primary(self, messages: list[dict[str, Any]], *, lightweight: bool = False) -> LLMCallResult:
        t0 = time.perf_counter()
        self.last_vision_stats = {}
        self.last_timings = {}
        self.last_strata_metrics = {}
        reflect_mode = "lightweight" if lightweight else "full"
        if lightweight:
            # P0-6/P0-7: share the exact fast-action template prefix (no thinking, no response_format
            # system-prompt rewrite) so reflect reuses fast-action KV cache; JSON is requested in the prompt.
            params: dict[str, Any] = {
                "max_tokens": self.cfg.reflect_max_tokens,
                "reasoning_effort": "off",
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        else:
            effort = self.cfg.reflect_reasoning_effort or "low"
            params = {
                "max_tokens": self.cfg.reflect_max_tokens,
                "reasoning_effort": effort,
                "stream": True,
                "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": effort},
            }
        if _valid_temperature(self.cfg.reflect_temperature):
            params["temperature"] = self.cfg.reflect_temperature
        original_messages = messages
        wire_messages, _img_stats = await self._prepare_and_upload(original_messages)
        rid, q = await self._start(wire_messages, params)
        perf.perf_event(
            "llm.request.start", request_id=rid, transport=self._transport_name, call="reflect",
            reflect_mode=reflect_mode, messages=len(wire_messages), max_tokens=params.get("max_tokens"), stream=True,
            session_op=self._session_ops.get(rid),
            **self._transfer_fields(),
        )
        content: list[str] = []
        reasoning: list[str] = []
        finished = False
        image_retry = False
        session_retry = False
        try:
            while True:
                m = await q.get()
                t = m.get("type")
                if t == "token":
                    (reasoning if m.get("kind") == "reasoning" else content).append(m.get("text", ""))
                elif t == "done":
                    if m.get("paused") and not m.get("cancelled"):
                        continue
                    finished = True
                    self.last_usage = m.get("usage") or {}
                    cancelled = bool(m.get("cancelled"))
                    usage = self.last_usage if isinstance(self.last_usage, dict) else {}
                    vision_info = m.get("vision") if isinstance(m.get("vision"), dict) else {}
                    self.last_vision_stats = dict(vision_info)
                    timings = m.get("timings") if isinstance(m.get("timings"), dict) else {}
                    self.last_timings = dict(timings)
                    rec = self._recent.get(rid) or {}
                    cancel_t = rec.get("cancel_t")
                    cancel_ack_ms = (
                        round((rec["cancel_ack_t"] - cancel_t) * 1000.0, 1)
                        if cancel_t is not None and rec.get("cancel_ack_t") is not None else None
                    )
                    cancel_done_ms = (
                        round((rec["cancel_done_t"] - cancel_t) * 1000.0, 1)
                        if cancel_t is not None and rec.get("cancel_done_t") is not None else None
                    )
                    cancel_stop_ms = cancel_done_ms if (cancel_done_ms is not None and rec.get("engine_stopped")) else None
                    metrics = build_strata_metrics(
                        usage, timings,
                        total_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        cancel_ack_ms=cancel_ack_ms,
                        cancel_done_ms=cancel_done_ms,
                        cancel_stop_ms=cancel_stop_ms,
                        vision=vision_info,
                    )
                    self.last_strata_metrics = metrics
                    perf.perf_event(
                        "llm.request.end", request_id=rid, transport=self._transport_name, call="reflect",
                        reflect_mode=reflect_mode,
                        status="cancelled" if cancelled else "ok",
                        **metrics,
                        session_op=self._session_ops.get(rid),
                    )
                    perf.perf_event(
                        "llm.strata.stats", request_id=rid, transport=self._transport_name, call="reflect",
                        reflect_mode=reflect_mode,
                        **metrics,
                    )
                    info = self._active.get(rid) or {}
                    if cancelled and not info.get("self_cancel"):
                        raise LLMRequestCancelled("reflect request cancelled by server")
                    break
                elif t == "error":
                    if m.get("code") == "missing_images" and not image_retry:
                        image_retry = True
                        rid, q = await self._retry_missing_images(
                            rid=rid,
                            missing=[str(k) for k in (m.get("missing_keys") or [])],
                            original_messages=original_messages,
                            params=params,
                            call="reflect",
                            label="reflect",
                        )
                        continue
                    if m.get("code") in ("version_conflict", "unknown_session") and self._stateful and not session_retry:
                        session_retry = True
                        rid, q = await self._session_resync_start(
                            rid=rid, wire_messages=wire_messages, params=params, call="reflect", label="reflect",
                        )
                        continue
                    finished = True
                    perf.perf_event(
                        "llm.request.end", request_id=rid, transport=self._transport_name, call="reflect",
                        reflect_mode=reflect_mode,
                        status="error", total_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        error=str(m.get("text", ""))[:80],
                        session_op=self._session_ops.get(rid),
                    )
                    raise RuntimeError(f"WS reflect error: {m.get('text', '')}")
        except asyncio.CancelledError:
            info = self._active.get(rid)
            if info is not None:
                info["self_cancel"] = True
            await self._send_cancel(rid)
            raise
        finally:
            self._queues.pop(rid, None)
            self._session_ops.pop(rid, None)
            info = self._active.get(rid)
            if not finished and info is not None and not info.get("self_cancel") and not info.get("done_seen"):

                info["self_cancel"] = True
                try:
                    await self._send_cancel(rid)
                except Exception:  # noqa: BLE001
                    pass
        return LLMCallResult(
            content="".join(content).strip(),
            reasoning_content="".join(reasoning).strip(),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            usage=self.last_usage,
        )

    async def reflect_low_thinking(self, messages: list[dict[str, Any]], *, lightweight: bool = False) -> LLMCallResult:
        """Route reflect to primary WS, falling back to the configured cloud HTTP model on failure."""
        self.last_route = "primary"
        self.last_fallback_reason = None
        direct_reason = self._direct_fallback_reason()
        if direct_reason:
            self.last_route = "fallback"
            self.last_fallback_reason = direct_reason
            fb_model = (self._fallback.cfg.model if self._fallback is not None
                        else (getattr(self.cfg, "fallback_model", "") or self.cfg.model))
            perf.perf_event("llm.fallback", call="reflect", from_transport=self._transport_name, to="http",
                            model=fb_model, reason=direct_reason, direct=True, lightweight=bool(lightweight))
            return await self._reflect_fallback(messages, lightweight, direct_reason)
        try:
            res = await self._reflect_primary(messages, lightweight=lightweight)
            self._primary_down_until = 0.0
            self._note_primary_latency("reflect", None)
            return res
        except (asyncio.CancelledError, LLMRequestCancelled):
            raise
        except Exception as exc:  # noqa: BLE001
            if not self._fallback_ready():
                raise
            self._mark_primary_failure("reflect", exc)
            return await self._reflect_fallback(messages, lightweight, self.last_fallback_reason or "primary_error")

    async def reflect_lightweight(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        """Prefix-sharing, no-thinking reflect (same template kwargs as fast actions)."""
        return await self.reflect_low_thinking(messages, lightweight=True)

    async def prefill_cache(self, messages: list[dict[str, Any]]) -> float:
        """Warm the conversation-cache prefix with a max_tokens=1 request over the same WS."""
        direct_reason = self._direct_fallback_reason()
        if direct_reason:
            self.last_route = "fallback"
            self.last_fallback_reason = direct_reason
            return 0.0
        t0 = time.perf_counter()
        try:
            params = {
                "max_tokens": 1,
                "reasoning_effort": "off",
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            wire_messages, _img_stats = await self._prepare_and_upload(messages)
            rid, q = await self._start(wire_messages, params)
            try:
                while True:
                    m = await asyncio.wait_for(q.get(), timeout=120)
                    if m.get("type") in ("done", "error"):
                        break
            finally:
                self._queues.pop(rid, None)
        except Exception:  # noqa: BLE001
            pass
        return (time.perf_counter() - t0) * 1000.0

    async def aclose(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
            self._reader = None
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:  # noqa: BLE001
                pass
        self._ws = None
        if self._fallback is not None:
            try:
                await self._fallback.aclose()
            except Exception:  # noqa: BLE001
                pass
            self._fallback = None
        for info in list(self._active.values()):
            for key in ("ack", "done"):
                fut = info.get(key)
                if fut is not None and not fut.done():
                    fut.set_result({"type": "error", "text": "closed"})
        self._active.clear()
