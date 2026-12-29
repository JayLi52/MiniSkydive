"""Unified OpenAI-compatible Vision LLM client supporting fast chat & low-thinking modes.

Supports two execution modes against the SAME deployed model & shared KV-cache prefix:
1. `stream_fast_action(messages)`:
   - Disables CoT/thinking (`enable_thinking=False`) for sub-second token streaming.
   - Streams content deltas immediately so actions execute line-by-line without waiting for full generation.
2. `reflect_low_thinking(messages)`:
   - Enables thinking at `low` effort (`enable_thinking=True`, `reasoning_effort="low"`).
   - Requests JSON output (`response_format={"type": "json_object"}`) to decide whether to continue and plan the next step.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol
from urllib.parse import urlparse

import httpx

from .. import telemetry as perf
from ..config import LLMConfig, sanitize_api_token, sanitize_ascii_field


def _is_temperature_rejection(status_code: int, body: str) -> bool:
    if status_code != 400 or "temperature" not in body.lower():
        return False
    low = body.lower()
    return any(k in low for k in ("invalid temperature", "only 1 is allowed", "unsupported", "not supported", "does not support"))


def _valid_temperature(value: float | None) -> bool:
    return value is not None and value >= 0


def _encode_json_payload(payload: dict[str, Any]) -> bytes:
    """Encode the request body once (same settings httpx uses for `json=payload`)."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _payload_media_stats(messages: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Return (image_count, image_data_chars, text_chars) without copying payload data."""
    n_img = 0
    img_chars = 0
    text_chars = 0
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str):
            text_chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image_url":
                    n_img += 1
                    iu = part.get("image_url")
                    if isinstance(iu, dict) and isinstance(iu.get("url"), str):
                        img_chars += len(iu["url"])
                elif part.get("type") == "text" and isinstance(part.get("text"), str):
                    text_chars += len(part["text"])
    return n_img, img_chars, text_chars


def _ensure_loopback_no_proxy() -> None:
    """Prevent macOS system proxies (e.g. ClashX/Surge) from intercepting local 127.0.0.1/localhost LLM tunnels."""
    for key in ("NO_PROXY", "no_proxy"):
        cur = os.environ.get(key, "")
        items = [x.strip() for x in cur.split(",") if x.strip()]
        changed = False
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in items:
                items.append(host)
                changed = True
        if changed:
            os.environ[key] = ",".join(items)


def _with_rescue_instruction(messages: list[dict[str, Any]], instruction: str) -> list[dict[str, Any]]:
    """Append a rescue instruction without creating two consecutive `user` messages.

    Strict chat templates (e.g. Qwen) reject user/user alternation violations with HTTP 400.
    Reflection prompts always end with a user turn, so the rescue text is merged into it instead.
    """
    msgs = list(messages)
    if msgs and msgs[-1].get("role") == "user":
        last = dict(msgs[-1])
        content = last.get("content")
        if isinstance(content, list):
            last["content"] = [*content, {"type": "text", "text": instruction}]
        elif isinstance(content, str) and content:
            last["content"] = f"{content}\n\n{instruction}"
        else:
            last["content"] = instruction
        msgs[-1] = last
        return msgs
    msgs.append({"role": "user", "content": instruction})
    return msgs


@dataclass
class LLMCallResult:
    content: str
    reasoning_content: str = ""
    elapsed_ms: float = 0.0
    ttft_ms: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)


class LLMRequestCancelled(RuntimeError):
    """The server cancelled an in-flight generation (barge-in / cancel_active)."""


class DualModeLLM(Protocol):
    last_usage: dict[str, Any]
    last_ttft_ms: float | None

    def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]: ...
    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult: ...
    async def aclose(self) -> None: ...


class UnifiedDualModeLLM:
    def __init__(
        self,
        cfg: LLMConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        session_id: str | None = None,
    ):
        self.cfg = cfg
        self.session_id: str = session_id or f"s_{uuid.uuid4().hex[:16]}"
        _ensure_loopback_no_proxy()
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.timeout_s, connect=10.0),
        )
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = None
        self._dedup_checked: bool = False
        self._dedup_enabled: bool = False
        self._uploaded_img_keys: set[str] = set()
        self._fallback_active: bool = False
        self._omit_temperature: bool = False

    def for_session(self, session_id: str) -> "UnifiedDualModeLLM":
        """Create a lightweight session-isolated client sharing the underlying HTTP pool."""
        child = UnifiedDualModeLLM(self.cfg, http_client=self._client, session_id=session_id)
        child._dedup_checked = self._dedup_checked
        child._dedup_enabled = self._dedup_enabled
        child._fallback_active = self._fallback_active
        child._omit_temperature = self._omit_temperature
        return child

    def _can_fallback(self) -> bool:
        fb_url = (self.cfg.fallback_base_url or "").strip().rstrip("/")
        return bool(fb_url) and not self._fallback_active and fb_url != self.cfg.base_url.rstrip("/")

    def _activate_fallback(self, reason: str) -> bool:
        if not self._can_fallback():
            return False
        fb_url = self.cfg.fallback_base_url.strip().rstrip("/")
        if not fb_url.endswith("/v1"):
            fb_url = f"{fb_url}/v1"
        self.cfg.base_url = fb_url
        if self.cfg.fallback_model:
            self.cfg.model = self.cfg.fallback_model.strip()
        if self.cfg.fallback_api_key_value:
            self.cfg.api_key_value = self.cfg.fallback_api_key_value.strip()
            self.cfg.api_key_cleared = False
        self._fallback_active = True
        self._dedup_checked = True
        self._dedup_enabled = False
        self._uploaded_img_keys.clear()
        print(
            f"[LLM FALLBACK] Primary unreachable ({reason}) -> switched to {self.cfg.base_url} ({self.cfg.model})",
            flush=True,
        )
        return True

    def _base_root(self) -> str:
        b = self.cfg.base_url.rstrip("/")
        return b[:-3] if b.endswith("/v1") else b

    async def _ensure_dedup_probe(self) -> bool:
        if self._dedup_checked:
            return self._dedup_enabled
        self._dedup_checked = True
        try:
            resp = await self._client.get(f"{self._base_root()}/_dedup_health", timeout=1.5)
            if resp.status_code == 200 and resp.json().get("image_dedup") is True:
                self._dedup_enabled = True
                print(f"[LLM] Image-dedup proxy detected at {self._base_root()} (1x upload per frame)", flush=True)
        except Exception:
            self._dedup_enabled = False
        return self._dedup_enabled

    def _compress_images(self, messages: list[dict[str, Any]], *, force_upload_keys: set[str] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
        """Replace previously uploaded base64 screenshots with `cache://<sha256>` references."""
        if not self._dedup_enabled:
            return messages, []
        force = force_upload_keys or set()
        newly_sent: list[str] = []
        out_msgs: list[dict[str, Any]] = []
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                out_msgs.append(msg)
                continue
            new_parts: list[Any] = []
            changed = False
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    iu = part.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else None
                    if isinstance(url, str) and url.startswith("data:image/"):
                        key = hashlib.sha256(url.encode("ascii")).hexdigest()[:24]
                        changed = True
                        if key in self._uploaded_img_keys and key not in force:
                            new_parts.append({"type": "image_url", "image_url": {"url": f"cache://{key}"}})
                        else:
                            new_parts.append({"type": "image_url", "image_url": {"url": url, "cache_key": key}})
                            newly_sent.append(key)
                        continue
                new_parts.append(part)
            out_msgs.append({**msg, "content": new_parts} if changed else msg)
        return out_msgs, newly_sent

    def _is_opencode_endpoint(self) -> bool:
        u = (self.cfg.base_url or "").strip().lower()
        key = sanitize_api_token(self.cfg.api_key())
        return ("opencode.ai" in u) or key.startswith("oc_sk_")

    def _is_kimi_endpoint(self) -> bool:
        if (self.cfg.dialect or "").strip().lower() == "kimi":
            return True
        u = (self.cfg.base_url or "").strip().lower()
        return any(h in u for h in ("api.kimi.com", "api.kimi.ai", "api.moonshot.cn", "api.moonshot.ai"))

    def _headers(self, *, request_id: str | None = None) -> dict[str, str]:
        safe_sid = sanitize_ascii_field(self.session_id) or "default"
        headers = {
            "Content-Type": "application/json",
            "X-SkyDive-Session-Id": safe_sid,
        }
        if key := sanitize_api_token(self.cfg.api_key()):
            headers["Authorization"] = f"Bearer {key}"
        if request_id:
            headers["X-SkyDive-Request-Id"] = sanitize_ascii_field(request_id) or request_id
        ctx = perf.current_trace()
        if ctx.get("trace_id"):
            tid = sanitize_ascii_field(str(ctx["trace_id"])) or str(ctx["trace_id"])
            headers["X-SkyDive-Trace-Id"] = tid
        if ctx.get("turn_id"):
            turn = sanitize_ascii_field(str(ctx["turn_id"])) or str(ctx["turn_id"])
            headers["X-SkyDive-Turn-Id"] = turn
        if self._is_opencode_endpoint():
            headers["x-opencode-session"] = safe_sid if safe_sid.startswith("ses_") else f"ses_{safe_sid}"
        return headers

    def _endpoint(self) -> str:
        base = sanitize_ascii_field(self.cfg.base_url).rstrip("/")
        return f"{base}/chat/completions"

    def _supports_template_kwargs(self) -> bool:
        d = (self.cfg.dialect or "").strip().lower()
        u = (self.cfg.base_url or "").strip().lower()
        if d in ("openai", "gemini", "openai_realtime", "gemini_live"):
            return False
        if self._is_deepseek_official():
            return False
        if "api.openai.com" in u or "generativelanguage.googleapis.com" in u or self._is_opencode_endpoint():
            return False
        return True

    def _is_deepseek_official(self) -> bool:
        """api.deepseek.com ignores `chat_template_kwargs`; it needs top-level `thinking` / `reasoning_effort`."""
        try:
            return urlparse((self.cfg.base_url or "").strip()).hostname == "api.deepseek.com"
        except ValueError:
            return False

    def _is_dashscope_endpoint(self) -> bool:
        """Bailian/DashScope compatible-mode uses top-level `enable_thinking` (not chat_template_kwargs)."""
        u = (self.cfg.base_url or "").strip().lower()
        return "dashscope" in u or "aliyuncs.com" in u

    def build_fast_action_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": self.cfg.action_max_tokens,
        }
        if self._is_kimi_endpoint():
            payload["reasoning_effort"] = self.cfg.fast_reasoning_effort
            return payload
        if _valid_temperature(self.cfg.action_temperature) and not self._omit_temperature:
            payload["temperature"] = self.cfg.action_temperature
        if self._is_deepseek_official():
            payload["thinking"] = {"type": "disabled"}
        elif self._is_dashscope_endpoint():
            payload["enable_thinking"] = False
        elif self._supports_template_kwargs():
            template_kwargs: dict[str, Any] = {"enable_thinking": False}
            if self.cfg.dialect.lower() == "deepseek":
                template_kwargs["thinking_mode"] = "chat"
            payload["chat_template_kwargs"] = template_kwargs
        return payload

    def build_low_reflect_payload(self, messages: list[dict[str, Any]], *, lightweight: bool = False) -> dict[str, Any]:
        if lightweight:
            # Prefix-sharing reflect: same template kwargs as fast actions and NO response_format directive
            # (which rewrites the system prompt and breaks KV-cache prefix reuse).
            payload: dict[str, Any] = {
                "model": self.cfg.model,
                "messages": messages,
                "stream": False,
                "max_tokens": self.cfg.reflect_max_tokens,
            }
            if self._is_kimi_endpoint():
                payload["reasoning_effort"] = self.cfg.fast_reasoning_effort
                return payload
            if _valid_temperature(self.cfg.reflect_temperature) and not self._omit_temperature:
                payload["temperature"] = self.cfg.reflect_temperature
            if self._is_deepseek_official():
                payload["thinking"] = {"type": "disabled"}
            elif self._is_dashscope_endpoint():
                payload["enable_thinking"] = False
            elif self._supports_template_kwargs():
                template_kwargs: dict[str, Any] = {"enable_thinking": False}
                if self.cfg.dialect.lower() == "deepseek":
                    template_kwargs["thinking_mode"] = "chat"
                payload["chat_template_kwargs"] = template_kwargs
            return payload
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "max_tokens": self.cfg.reflect_max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self._is_kimi_endpoint():
            payload["reasoning_effort"] = self.cfg.reflect_reasoning_effort
            return payload
        if _valid_temperature(self.cfg.reflect_temperature) and not self._omit_temperature:
            payload["temperature"] = self.cfg.reflect_temperature
        if self._is_deepseek_official():
            # `thinking.type` wins over `reasoning_effort`, and an empty effort is rejected with HTTP 422.
            effort = (self.cfg.reflect_reasoning_effort or "").strip().lower()
            if effort in ("none", "disabled"):
                payload["thinking"] = {"type": "disabled"}
            else:
                payload["thinking"] = {"type": "enabled"}
                if effort:
                    payload["reasoning_effort"] = effort
        elif self._is_dashscope_endpoint():
            payload["enable_thinking"] = True
        elif self._supports_template_kwargs():
            template_kwargs: dict[str, Any] = {
                "enable_thinking": True,
                "reasoning_effort": self.cfg.reflect_reasoning_effort,
            }
            if self.cfg.dialect.lower() == "deepseek":
                template_kwargs["thinking_mode"] = "thinking"
            else:
                payload["reasoning_effort"] = self.cfg.reflect_reasoning_effort
            payload["chat_template_kwargs"] = template_kwargs
        return payload

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        await self._ensure_dedup_probe()
        self.last_usage = {}
        self.last_ttft_ms = None
        t0 = time.perf_counter()
        request_id = perf.new_request_id()
        end_state: dict[str, Any] = {
            "attempts": 0, "payload_stats": (0, 0, 0), "encode_ms": None,
            "headers_ms": None, "http_status": None, "ok": False, "ended": False,
        }

        def _emit_end(status: str, *, error: str | None = None) -> None:
            if end_state["ended"]:
                return
            end_state["ended"] = True
            usage = self.last_usage if isinstance(self.last_usage, dict) else {}
            details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
            n_img, img_chars, txt_chars = end_state["payload_stats"]
            perf.perf_event(
                "llm.request.end",
                request_id=request_id,
                transport="http",
                call="fast",
                status=status,
                attempts=end_state["attempts"],
                http_status=end_state["http_status"],
                total_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ttft_ms=round(self.last_ttft_ms, 1) if self.last_ttft_ms is not None else None,
                headers_ms=round(end_state["headers_ms"], 1) if end_state["headers_ms"] is not None else None,
                encode_ms=round(end_state["encode_ms"], 1) if end_state["encode_ms"] is not None else None,
                images=n_img,
                image_chars=img_chars,
                text_chars=txt_chars,
                prompt_tokens=usage.get("prompt_tokens") if isinstance(usage, dict) else None,
                cached_tokens=details.get("cached_tokens") if isinstance(details, dict) else None,
                completion_tokens=usage.get("completion_tokens") if isinstance(usage, dict) else None,
                error=error,
            )

        force_keys: set[str] | None = None
        dedup_retried = False
        try:
            for attempt in range(3):
                end_state["attempts"] = attempt + 1
                wire_msgs, newly_sent = self._compress_images(messages, force_upload_keys=force_keys)
                payload = self.build_fast_action_payload(wire_msgs)
                end_state["payload_stats"] = _payload_media_stats(wire_msgs)
                t_enc = time.perf_counter()
                body = _encode_json_payload(payload)
                end_state["encode_ms"] = (time.perf_counter() - t_enc) * 1000.0
                perf.perf_event(
                    "llm.request.start",
                    request_id=request_id,
                    transport="http",
                    call="fast",
                    attempt=attempt + 1,
                    payload_bytes=len(body),
                    messages=len(wire_msgs),
                    images=end_state["payload_stats"][0],
                    encode_ms=round(end_state["encode_ms"], 1),
                    stream=True,
                    dialect=self.cfg.dialect,
                    model=self.cfg.model,
                    base_host=urlparse(self.cfg.base_url).hostname,
                )
                yielded_any = False
                t_send = time.perf_counter()
                try:
                    async with self._client.stream(
                        "POST", self._endpoint(), headers=self._headers(request_id=request_id), content=body
                    ) as resp:
                        end_state["http_status"] = resp.status_code
                        end_state["headers_ms"] = (time.perf_counter() - t_send) * 1000.0
                        if resp.status_code == 409 and not dedup_retried:
                            dedup_retried = True
                            raw_err = await resp.aread()
                            try:
                                missing = set(json.loads(raw_err).get("missing_keys") or [])
                            except Exception:
                                missing = set(self._uploaded_img_keys)
                            self._uploaded_img_keys.difference_update(missing)
                            force_keys = missing or set(self._uploaded_img_keys)
                            continue
                        if resp.status_code in (502, 503, 504) and self._activate_fallback(f"HTTP {resp.status_code}"):
                            force_keys = None
                            continue
                        if resp.status_code >= 400:
                            body_err = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                            if "temperature" in payload and _is_temperature_rejection(resp.status_code, body_err):
                                self._omit_temperature = True
                                continue
                            raise RuntimeError(f"Fast action LLM HTTP {resp.status_code}: {body_err}")
                        self._uploaded_img_keys.update(newly_sent)
                        async for line in resp.aiter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                ev = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            if ev.get("error") is not None:
                                # Normal stream completion would flush a potentially truncated action.
                                raise RuntimeError("Fast action LLM stream error")
                            if isinstance(ev.get("usage"), dict):
                                self.last_usage = ev["usage"]
                            choices = ev.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}
                            content = delta.get("content")
                            if content:
                                if self.last_ttft_ms is None:
                                    self.last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                                    perf.perf_event(
                                        "llm.first_token",
                                        request_id=request_id,
                                        transport="http",
                                        call="fast",
                                        ttft_ms=round(self.last_ttft_ms, 1),
                                        headers_ms=round(end_state["headers_ms"], 1) if end_state["headers_ms"] is not None else None,
                                    )
                                yielded_any = True
                                yield content
                        end_state["ok"] = True
                        break
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadTimeout) as exc:
                    if not yielded_any and self._activate_fallback(type(exc).__name__):
                        force_keys = None
                        continue
                    raise
            _emit_end("ok" if end_state["ok"] else "exhausted")
        except asyncio.CancelledError:
            perf.perf_event("llm.request.cancelled", request_id=request_id, transport="http", call="fast")
            _emit_end("cancelled")
            raise
        except GeneratorExit:
            _emit_end("closed")
            raise
        except Exception as exc:
            _emit_end("error", error=type(exc).__name__)
            raise

    async def reflect_low_thinking(self, messages: list[dict[str, Any]], *, lightweight: bool = False) -> LLMCallResult:
        await self._ensure_dedup_probe()
        t0 = time.perf_counter()
        request_id = perf.new_request_id()
        reflect_attempts = 0
        reflect_stats = (0, 0, 0)
        force_keys: set[str] | None = None
        resp: httpx.Response | None = None
        dedup_retried = False
        try:
            for attempt in range(3):
                reflect_attempts = attempt + 1
                wire_msgs, newly_sent = self._compress_images(messages, force_upload_keys=force_keys)
                payload = self.build_low_reflect_payload(wire_msgs, lightweight=lightweight)
                reflect_stats = _payload_media_stats(wire_msgs)
                t_enc = time.perf_counter()
                body = _encode_json_payload(payload)
                encode_ms = (time.perf_counter() - t_enc) * 1000.0
                perf.perf_event(
                    "llm.request.start",
                    request_id=request_id,
                    transport="http",
                    call="reflect",
                    attempt=reflect_attempts,
                    payload_bytes=len(body),
                    messages=len(wire_msgs),
                    images=reflect_stats[0],
                    encode_ms=round(encode_ms, 1),
                    stream=False,
                    dialect=self.cfg.dialect,
                    model=self.cfg.model,
                    base_host=urlparse(self.cfg.base_url).hostname,
                )
                try:
                    resp = await self._client.post(
                        self._endpoint(), headers=self._headers(request_id=request_id), content=body
                    )
                except asyncio.CancelledError:
                    perf.perf_event("llm.request.cancelled", request_id=request_id, transport="http", call="reflect")
                    raise
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadTimeout) as exc:
                    if self._activate_fallback(type(exc).__name__):
                        force_keys = None
                        continue
                    raise
                if resp.status_code == 409 and not dedup_retried:
                    dedup_retried = True
                    try:
                        missing = set(resp.json().get("missing_keys") or [])
                    except Exception:
                        missing = set(self._uploaded_img_keys)
                    self._uploaded_img_keys.difference_update(missing)
                    force_keys = missing or set(self._uploaded_img_keys)
                    continue
                if resp.status_code in (502, 503, 504) and self._activate_fallback(f"HTTP {resp.status_code}"):
                    force_keys = None
                    continue
                if "temperature" in payload and _is_temperature_rejection(resp.status_code, resp.text[:300]):
                    self._omit_temperature = True
                    continue
                if resp.status_code < 400:
                    self._uploaded_img_keys.update(newly_sent)
                break
        except Exception as exc:
            perf.perf_event(
                "llm.request.end", request_id=request_id, transport="http", call="reflect",
                status="error", attempts=reflect_attempts, images=reflect_stats[0],
                total_ms=round((time.perf_counter() - t0) * 1000.0, 1), error=type(exc).__name__,
            )
            raise
        assert resp is not None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            perf.perf_event(
                "llm.request.end", request_id=request_id, transport="http", call="reflect",
                status="error", attempts=reflect_attempts, http_status=resp.status_code,
                images=reflect_stats[0], total_ms=round(elapsed_ms, 1),
                error=f"http_{resp.status_code}",
            )
            raise RuntimeError(f"Reflection LLM HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        self.last_usage = usage
        details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
        perf.perf_event(
            "llm.request.end", request_id=request_id, transport="http", call="reflect",
            status="ok", attempts=reflect_attempts, http_status=resp.status_code,
            total_ms=round(elapsed_ms, 1), images=reflect_stats[0],
            prompt_tokens=usage.get("prompt_tokens") if isinstance(usage, dict) else None,
            cached_tokens=details.get("cached_tokens") if isinstance(details, dict) else None,
            completion_tokens=usage.get("completion_tokens") if isinstance(usage, dict) else None,
        )
        choices = data.get("choices") or []
        msg = choices[0].get("message") if choices else {}
        content = (msg.get("content") or "").strip() if isinstance(msg, dict) else ""
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip() if isinstance(msg, dict) else ""
        if not content:
            # Reasoning hit reflect_max_tokens inside <think>; rescue strict JSON immediately with thinking disabled.
            rescue_instruction = (
                f"[Completed reasoning excerpt]\n{reasoning[-2000:]}\n\n"
                "Output ONLY the final valid JSON object with exact keys: "
                "task_completed, should_continue, next_action_plan."
            )
            rescue_msgs = _with_rescue_instruction(wire_msgs, rescue_instruction)
            rescue_payload = self.build_fast_action_payload(rescue_msgs)
            rescue_payload["stream"] = False
            rescue_payload.pop("stream_options", None)
            rescue_payload["max_tokens"] = 512
            rescue_payload["response_format"] = {"type": "json_object"}
            r2 = await self._client.post(self._endpoint(), headers=self._headers(), json=rescue_payload)
            if r2.status_code < 400:
                c2 = r2.json().get("choices") or []
                m2 = c2[0].get("message") if c2 else {}
                content = (m2.get("content") or "").strip() if isinstance(m2, dict) else ""
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LLMCallResult(
            content=content,
            reasoning_content=reasoning,
            elapsed_ms=elapsed_ms,
            usage=usage,
        )

    async def reflect_lightweight(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        """Prefix-sharing, no-thinking reflect (same template as fast actions)."""
        return await self.reflect_low_thinking(messages, lightweight=True)

    async def prefill_cache(self, messages: list[dict[str, Any]]) -> float:
        """Warm-up prefill request (max_tokens=1) to populate GPU KV cache after a window rollover.

        For dual-template endpoints where `chat` and `thinking` templates use distinct prefix headers,
        warms BOTH the fast (`chat`) and slow (`thinking/low`) prefix trees so the next fast AND
        slow calls both hit 100% of the rolled-over KV cache immediately.
        """
        import asyncio

        if self._is_deepseek_official():
            return 0.0  # long uncached prompts are already fast there; two extra full-context requests only add cost
        await self._ensure_dedup_probe()
        req_msgs = list(messages)
        if not req_msgs or req_msgs[-1].get("role") != "user":
            req_msgs.append({"role": "user", "content": "[PREFILL]"})
        req_msgs, newly_sent = self._compress_images(req_msgs)

        async def _send(payload: dict[str, Any]) -> None:
            resp = await self._client.post(self._endpoint(), headers=self._headers(), json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Prefill HTTP {resp.status_code}: {resp.text[:200]}")

        fast_payload = self.build_fast_action_payload(req_msgs)
        fast_payload["stream"] = False
        fast_payload.pop("stream_options", None)
        fast_payload["max_tokens"] = 1

        t0 = time.perf_counter()
        if self.cfg.dialect.lower() == "deepseek":
            slow_payload = self.build_low_reflect_payload(req_msgs)
            slow_payload.pop("response_format", None)
            slow_payload["max_tokens"] = 1
            await asyncio.gather(_send(fast_payload), _send(slow_payload))
        else:
            await _send(fast_payload)
        self._uploaded_img_keys.update(newly_sent)
        return (time.perf_counter() - t0) * 1000.0

    async def detect_max_model_len(self) -> int | None:
        """Query OpenAI-compatible `/v1/models` to read deployed server `max_model_len` (best-effort)."""
        try:
            url = f"{self.cfg.base_url.rstrip('/')}/models"
            resp = await self._client.get(url, headers=self._headers(), timeout=3.0)
            if resp.status_code >= 400:
                return None
            items = resp.json().get("data") or []
            for item in items:
                if isinstance(item, dict) and item.get("id") == self.cfg.model:
                    val = item.get("max_model_len")
                    if isinstance(val, int) and val > 0:
                        return val
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("max_model_len"), int):
                    return int(item["max_model_len"])
        except Exception:
            return None
        return None

    async def release_remote_session(self) -> None:
        """Best-effort cleanup of this session's image-dedup bucket on the remote proxy."""
        if not self._dedup_enabled or not self._uploaded_img_keys:
            return
        try:
            await self._client.delete(
                f"{self._base_root()}/_dedup_session/{self.session_id}",
                headers=self._headers(),
                timeout=2.0,
            )
        except Exception:
            pass
        finally:
            self._uploaded_img_keys.clear()

    async def aclose(self) -> None:
        await self.release_remote_session()
        if self._owns_client:
            await self._client.aclose()
