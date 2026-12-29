#!/usr/bin/env python3
"""P1-1/P1-2 real probe: stateful WS session manager (8003 ws_session) against ECS Strata.

Verifies with the real WsDualModeLLM (transport=ws_session):
1. sync (full context) -> append delta (payload bytes & TTFT & KV reuse);
2. reconnect persistence (session_info from a fresh connection);
3. version conflict -> automatic full resync;
4. pause -> engine stopped with partial kept -> resume (continue_final_message) -> completion;
5. cancel while paused -> LLMRequestCancelled + engine_stopped.

Usage:
  .venv/bin/python scripts/ws_session_probe.py --url ws://8.160.124.134:8003 \
      --out ../reports/ws_session_probe_result.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import websockets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SKYDIVE_PERF_DISABLED", "1")  # keep probe traffic out of the production regression timeline

from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import LLMRequestCancelled
from skydive_agent.llm.ws_client import WsDualModeLLM


def _filler(idx: int, paragraphs: int = 3) -> str:
    """~200 tokens of deterministic English prose per message (unique index prevents dedup)."""
    base = (
        "The desktop automation assistant inspects the current window, plans the next action, "
        "executes it carefully, and checks that the visible result matches expectations. "
        "Each step records a short observation about buttons, text fields, menus and dialogs. "
    )
    return f"[turn {idx}] " + (base * paragraphs)


def _build_long_context(n_pairs: int) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a concise desktop agent. Answer with one short line."}
    ]
    for i in range(n_pairs):
        msgs.append({"role": "user", "content": _filler(i * 2)})
        msgs.append({"role": "assistant", "content": f"ok {i}. " + ("Acknowledged. " * 10)})
    return msgs


async def _session_info(url: str, sid: str) -> dict[str, Any]:
    async with websockets.connect(url, max_size=64 * 1024 * 1024, open_timeout=15) as ws:
        await ws.send(json.dumps({"type": "session_info", "session_id": sid}))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=10)
            if isinstance(raw, (bytes, bytearray)):
                continue
            m = json.loads(raw)
            if m.get("type") == "state" and m.get("state") in ("SESSION_INFO", "SESSION_OPEN"):
                return m


async def _raw_sync_bump(url: str, sid: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    async with websockets.connect(url, max_size=64 * 1024 * 1024, open_timeout=15) as ws:
        await ws.send(json.dumps({"type": "sync", "session_id": sid, "messages": messages}))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=10)
            if isinstance(raw, (bytes, bytearray)):
                continue
            m = json.loads(raw)
            if m.get("type") == "state" and m.get("state") == "SYNC_ACK":
                return m


async def probe_basic(args, token: str) -> dict[str, Any]:
    cfg = LLMConfig(
        transport="ws_session",
        ws_session_url=args.url,
        model=args.model,
        api_key_value=token,
        dialect="qwen4",
        action_max_tokens=24,
        reflect_max_tokens=512,
        action_temperature=0.1,
    )
    sid = f"probe_{int(time.time())}"
    llm = WsDualModeLLM(cfg, session_id=sid)
    out: dict[str, Any] = {"session_id": sid, "url": args.url}
    try:
        long_msgs = _build_long_context(args.pairs)
        out["long_messages"] = len(long_msgs)
        t0 = time.perf_counter()
        chunks1 = [c async for c in llm.stream_fast_action(long_msgs)]
        sync_total = (time.perf_counter() - t0) * 1000.0
        u1 = dict(llm.last_usage or {})
        d1 = u1.get("prompt_tokens_details") if isinstance(u1.get("prompt_tokens_details"), dict) else {}
        out["sync"] = {
            "payload_bytes": llm.last_gen_bytes,
            "ttft_ms": round(llm.last_ttft_ms or 0.0, 1),
            "total_ms": round(sync_total, 1),
            "prompt_tokens": u1.get("prompt_tokens"),
            "cached_tokens": d1.get("cached_tokens"),
            "completion_tokens": u1.get("completion_tokens"),
            "session": dict(llm.last_session_info),
            "text": "".join(chunks1)[:200],
        }
        # append delta: one small user message
        m2 = long_msgs + [{"role": "user", "content": "Reply with the single word: pong"}]
        t0 = time.perf_counter()
        chunks2 = [c async for c in llm.stream_fast_action(m2)]
        append_total = (time.perf_counter() - t0) * 1000.0
        u2 = dict(llm.last_usage or {})
        d2 = u2.get("prompt_tokens_details") if isinstance(u2.get("prompt_tokens_details"), dict) else {}
        out["append"] = {
            "payload_bytes": llm.last_gen_bytes,
            "ttft_ms": round(llm.last_ttft_ms or 0.0, 1),
            "total_ms": round(append_total, 1),
            "prompt_tokens": u2.get("prompt_tokens"),
            "cached_tokens": d2.get("cached_tokens"),
            "completion_tokens": u2.get("completion_tokens"),
            "session": dict(llm.last_session_info),
            "text": "".join(chunks2)[:200],
        }
        b1 = out["sync"]["payload_bytes"] or 1
        b2 = out["append"]["payload_bytes"] or 1
        out["append_payload_ratio"] = round(b1 / b2, 2)
        out["append_payload_saved_pct"] = round((1 - b2 / b1) * 100.0, 1)
        pt = out["append"]["prompt_tokens"] or 0
        ct = out["append"]["cached_tokens"] or 0
        out["append_kv_hit_pct"] = round(100.0 * ct / pt, 1) if pt else None

        # reconnect: fresh connection must still see the server-side session
        out["reconnect_info"] = await _session_info(args.url, sid)

        # version conflict: another connection bumps the session, next client append must auto-resync
        bump = list(m2)
        await _raw_sync_bump(args.url, sid, bump)
        m3 = m2 + [{"role": "assistant", "content": "pong"}, {"role": "user", "content": "Say: ok"}]
        t0 = time.perf_counter()
        chunks3 = [c async for c in llm.stream_fast_action(m3)]
        out["resync"] = {
            "text": "".join(chunks3)[:200],
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "session": dict(llm.last_session_info),
            "server_info": await _session_info(args.url, sid),
        }
        await llm.aclose()
        # final server state must contain m3
        out["final_info"] = await _session_info(args.url, sid)
        out["ok"] = bool(
            out["final_info"].get("version", 0) >= 4
            and abs(out["final_info"].get("messages", 0) - len(m3)) <= 1
            and (out["append_payload_ratio"] or 0) > 5
        )
    finally:
        try:
            await llm.aclose()
        except Exception:
            pass
    return out


async def _wait_until(pred, timeout: float = 5.0) -> bool:
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if pred():
            return True
        await asyncio.sleep(0.005)
    return pred()


async def probe_pause(args, token: str) -> dict[str, Any]:
    cfg = LLMConfig(
        transport="ws_session",
        ws_session_url=args.url,
        model=args.model,
        api_key_value=token,
        dialect="qwen4",
        action_max_tokens=512,
        action_temperature=0.1,
    )
    sid = f"probe_pause_{int(time.time())}"
    llm = WsDualModeLLM(cfg, session_id=sid)
    out: dict[str, Any] = {"session_id": sid}
    prompt = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Count from 1 to 200, one number per line, digits only, no explanation."},
    ]
    try:
        stream = llm.stream_fast_action(prompt)
        first_tokens: list[str] = []
        first_tokens.append(await asyncio.wait_for(anext(stream), timeout=60))
        for _ in range(4):
            first_tokens.append(await asyncio.wait_for(anext(stream), timeout=10))
        rid = next(iter(llm._active))
        t_pause_send = time.perf_counter()
        rids = await llm.pause_active("probe_pause")
        assert rids and rids[0] == rid
        seen_ack = await _wait_until(lambda: llm._active.get(rid, {}).get("pause_ack_at") is not None, timeout=5)
        ack_at = llm._active.get(rid, {}).get("pause_ack_at")
        t_ack = ((ack_at - t_pause_send) * 1000.0) if ack_at else None
        paused = await _wait_until(lambda: bool(llm._active.get(rid, {}).get("paused")), timeout=10)
        done_at = llm._active.get(rid, {}).get("pause_done_at")
        t_done = ((done_at - t_pause_send) * 1000.0) if done_at else None
        paused_frame = (llm._recent.get(rid) or {}).get("paused") or {}
        out["pause"] = {
            "rid": rid,
            "pause_ack": seen_ack,
            "pause_ack_ms": round(t_ack, 1) if t_ack is not None else None,
            "paused": paused,
            "paused_done_ms": round(t_done, 1) if t_done is not None else None,
            "engine_stopped": bool(paused_frame.get("engine_stopped")),
            "finish": paused_frame.get("finish"),
            "paused_chars": paused_frame.get("paused_chars"),
            "first_part_tokens": len(first_tokens),
            "first_part": "".join(first_tokens)[:120],
        }
        if not paused:
            out["ok"] = False
            return out
        # resume continuation on the same rid
        t_resume = time.perf_counter()
        resumed = await llm.resume_active()
        resumed_tokens: list[str] = []
        first_resumed_ms: float | None = None
        while True:
            try:
                tok = await asyncio.wait_for(anext(stream), timeout=120)
            except StopAsyncIteration:
                break
            if first_resumed_ms is None:
                first_resumed_ms = (time.perf_counter() - t_resume) * 1000.0
            resumed_tokens.append(tok)
        usage = dict(llm.last_usage or {})
        details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
        full_text = "".join(first_tokens) + "".join(resumed_tokens)
        out["resume"] = {
            "resume_ids": resumed,
            "first_resumed_token_ms": round(llm.last_resume_first_token_ms or 0.0, 1),
            "total_after_resume_ms": round((time.perf_counter() - t_resume) * 1000.0, 1),
            "resumed_tokens": len(resumed_tokens),
            "resumed_text_head": "".join(resumed_tokens)[:160],
            "full_text_len": len(full_text),
            "full_text_tail": full_text[-120:],
            "usage": usage,
            "cached_tokens": details.get("cached_tokens"),
            "session": dict(llm.last_session_info),
        }
        # cancel while paused
        stream2 = llm.stream_fast_action(prompt)
        t1 = await asyncio.wait_for(anext(stream2), timeout=60)
        rid2 = next(iter(llm._active))
        await llm.pause_active("probe_pause2")
        await _wait_until(lambda: bool(llm._active.get(rid2, {}).get("paused")), timeout=10)
        t_cancel = time.perf_counter()
        await llm.cancel_active("probe_new_input")
        cancelled_ok = False
        drained_tokens = 0
        try:
            while True:
                await asyncio.wait_for(anext(stream2), timeout=5)
                drained_tokens += 1
        except LLMRequestCancelled:
            cancelled_ok = True
        except StopAsyncIteration:
            cancelled_ok = True
        except asyncio.TimeoutError:
            cancelled_ok = False
        cancel_ms = (time.perf_counter() - t_cancel) * 1000.0
        for _ in range(200):
            if (llm._recent.get(rid2) or {}).get("done"):
                break
            await asyncio.sleep(0.005)
        await stream2.aclose()
        out["cancel_while_paused"] = {
            "rid": rid2,
            "first_token": t1[:40],
            "cancelled": cancelled_ok,
            "drained_tokens": drained_tokens,
            "cancel_ms": round(cancel_ms, 1),
            "recent_done": (llm._recent.get(rid2) or {}).get("done"),
        }
        await llm.aclose()
        out["ok"] = bool(
            out["pause"]["paused"]
            and out["pause"]["engine_stopped"]
            and out["resume"]["resumed_tokens"] > 0
            and cancelled_ok
        )
    finally:
        try:
            await llm.aclose()
        except Exception:
            pass
    return out


async def main_async(args) -> dict[str, Any]:
    token = args.token or os.environ.get("SKYDIVE_API_TOKEN", "")
    result: dict[str, Any] = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "url": args.url, "model": args.model}
    if args.mode in ("all", "basic"):
        result["basic"] = await probe_basic(args, token)
    if args.mode in ("all", "pause"):
        result["pause"] = await probe_pause(args, token)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://8.160.124.134:8003")
    ap.add_argument("--model", default="qwen4-35b-a3b-custom-qwen4-q4km")
    ap.add_argument("--token", default="")
    ap.add_argument("--pairs", type=int, default=100, help="long-context user/assistant pairs (~200 msg)")
    ap.add_argument("--mode", choices=["all", "basic", "pause"], default="all")
    ap.add_argument("--out", default=str(ROOT.parent / "reports" / "ws_session_probe_result.json"))
    args = ap.parse_args()
    res = asyncio.run(main_async(args))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    ok = all(v.get("ok") for k, v in res.items() if isinstance(v, dict))
    print(f"\n== ws_session probe {'PASS' if ok else 'FAIL'} -> {out_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
