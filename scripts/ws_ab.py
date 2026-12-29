#!/usr/bin/env python3
"""P0-3 A/B: HTTP (8001 /v1/chat/completions) vs WS (8004 ws_chat) with identical requests.

Measures client-observed TTFT (short cold/warm, 42K append), reflect latency+JSON validity,
and cancel behaviour (WS in-band cancel: ACK/done confirmations; HTTP: task cancel) + follow-up TTFT.
Writes reports/ws_ab_result.json.
"""
from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from skydive_agent.config import LLMConfig  # noqa: E402
from skydive_agent.llm.client import LLMRequestCancelled, UnifiedDualModeLLM  # noqa: E402
from skydive_agent.llm.ws_client import WsDualModeLLM  # noqa: E402


def load_env() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (ROOT / ".env.local").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def nonce() -> str:
    return uuid.uuid4().hex[:10]


def p(vals: list[float], q: float):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))], 1)


def stat(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "p50": p(vals, 0.5), "p95": p(vals, 0.95), "max": round(max(vals), 1),
            "mean": round(statistics.fmean(vals), 1)}


async def count_tokens(base: str, token: str, model: str, messages: list[dict]) -> int:
    async with httpx.AsyncClient(timeout=60, trust_env=False) as c:
        r = await c.post(f"{base}/messages/count_tokens",
                         headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                         content=json.dumps({"model": model, "messages": messages}, ensure_ascii=False).encode())
        r.raise_for_status()
        return int(r.json().get("input_tokens") or 0)


async def make_long_text(base: str, token: str, model: str, target: int) -> tuple[str, int]:
    unit = "请检查当前屏幕上可见窗口的标题以及状态栏中的时间显示，然后确认输入框是否处于聚焦状态。\n"
    probe = await count_tokens(base, token, model, [{"role": "user", "content": unit * 4}])
    per = max(1.0, probe / 4.0)
    n = max(1, int(target / per))
    text = unit * n
    actual = await count_tokens(base, token, model, [{"role": "user", "content": text}])
    for _ in range(3):
        if abs(actual - target) <= target * 0.015:
            break
        n = max(1, int(n * target / max(1, actual)))
        text = unit * n
        actual = await count_tokens(base, token, model, [{"role": "user", "content": text}])
    return text, actual


async def run_stream(llm, messages) -> dict:
    t0 = time.perf_counter()
    n = 0
    ttft = None
    try:
        async for chunk in llm.stream_fast_action(messages):
            if not chunk:
                continue
            n += 1
            if ttft is None:
                ttft = llm.last_ttft_ms if llm.last_ttft_ms is not None else (time.perf_counter() - t0) * 1000
    except LLMRequestCancelled:
        pass
    return {"ttft_ms": ttft, "total_ms": (time.perf_counter() - t0) * 1000.0, "chunks": n,
            "usage": dict(getattr(llm, "last_usage", {}) or {})}


async def cancel_case(llm, is_ws: bool) -> dict:
    prompt = "请从 1 开始，用空格分隔连续输出数字 1 到 300，不要输出任何其他内容。"
    partial_parts: list[str] = []
    t0 = time.perf_counter()
    ttft = None
    task = None
    res: dict[str, Any] = {}

    async def consume():
        nonlocal ttft
        try:
            async for chunk in llm.stream_fast_action([{"role": "user", "content": prompt}]):
                if not chunk:
                    continue
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                partial_parts.append(chunk)
            return "done"
        except asyncio.CancelledError:
            return "cancelled"
        except LLMRequestCancelled:
            return "server_cancelled"

    task = asyncio.create_task(consume())
    deadline = time.perf_counter() + 15.0
    while len(partial_parts) < 6 and not task.done() and time.perf_counter() < deadline:
        await asyncio.sleep(0.003)
    res["ttft_ms"] = ttft
    res["tokens_before_cancel"] = len(partial_parts)
    res["partial_text"] = "".join(partial_parts)[:40]
    if is_ws:
        rids = list(llm._queues)
        t_cancel = time.perf_counter()
        await llm.cancel_active("ws_ab")
        outcome = await task
        res["stream_outcome"] = outcome
        res["stream_after_cancel_ms"] = round((time.perf_counter() - t_cancel) * 1000.0, 1)
        if rids:
            conf = await llm.cancel_and_wait(rids[0], timeout=3.0)
            res["ack_found"] = conf.get("found")
            res["engine_stopped"] = conf.get("engine_stopped")
            res["confirm_ms"] = round((time.perf_counter() - t_cancel) * 1000.0, 1)
        await asyncio.sleep(0.05)
    else:
        t_cancel = time.perf_counter()
        task.cancel()
        try:
            outcome = await task
        except asyncio.CancelledError:
            outcome = "cancelled"
        res["stream_outcome"] = outcome
        res["stream_after_cancel_ms"] = round((time.perf_counter() - t_cancel) * 1000.0, 1)
    # follow-up request (same conversation prefix)
    partial = (res["partial_text"] or "1 2 3").strip()
    await asyncio.sleep(0.2)
    fu = await run_stream(llm, [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": partial},
        {"role": "user", "content": "请继续输出后续数字。"},
    ])
    res["followup_ttft_ms"] = fu["ttft_ms"]
    res["followup_total_ms"] = fu["total_ms"]
    return res


async def main() -> int:
    env = load_env()
    base = env["SKYDIVE_API_BASE_URL"].rstrip("/")
    token = env["SKYDIVE_API_TOKEN"]
    model = env["SKYDIVE_MODEL"]
    ws_url = env.get("SKYDIVE_WS_URL") or "ws://8.160.124.134:8004"

    def http_cfg() -> LLMConfig:
        return LLMConfig(base_url=base, model=model, api_key_value=token, dialect="qwen4",
                         action_max_tokens=32, action_temperature=0.1,
                         reflect_max_tokens=1024, reflect_reasoning_effort="low", reflect_temperature=0.2)

    def ws_cfg() -> LLMConfig:
        return LLMConfig(transport="ws", ws_url=ws_url, model=model, api_key_value=token, dialect="qwen4",
                         action_max_tokens=32, action_temperature=0.1,
                         reflect_max_tokens=1024, reflect_reasoning_effort="low", reflect_temperature=0.2)

    http_llm = UnifiedDualModeLLM(http_cfg(), session_id=f"ab_http_{nonce()}")
    ws_llm = WsDualModeLLM(ws_cfg(), session_id=f"ab_ws_{nonce()}")

    out: dict[str, Any] = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "base": base, "ws": ws_url, "model": model}

    # A/B short cold/warm
    for name, llm in (("http", http_llm), ("ws", ws_llm)):
        cold, warm = [], []
        for _ in range(5):
            r = await run_stream(llm, [{"role": "user", "content": f"[nonce {nonce()}] Reply with one word: pong"}])
            cold.append(r)
        warm_msgs = [{"role": "user", "content": f"[nonce {nonce()}] Reply with one word: pong"}]
        await run_stream(llm, warm_msgs)
        for _ in range(5):
            warm.append(await run_stream(llm, warm_msgs))
        out.setdefault("short", {})[name] = {
            "cold_ttft_ms": stat([x["ttft_ms"] for x in cold if x["ttft_ms"]]),
            "warm_ttft_ms": stat([x["ttft_ms"] for x in warm if x["ttft_ms"]]),
            "warm_cached_tokens": [x["usage"].get("prompt_tokens_details", {}).get("cached_tokens") for x in warm],
        }
        print(f"[{name}] short cold={out['short'][name]['cold_ttft_ms']} warm={out['short'][name]['warm_ttft_ms']}", flush=True)

    # 42K append
    long_text, est = await make_long_text(base, token, model, 41000)
    out["long_est_tokens"] = est
    for name, llm in (("http", http_llm), ("ws", ws_llm)):
        sys_m = {"role": "system", "content": "You are a concise assistant."}
        u1 = {"role": "user", "content": f"[nonce {nonce()}]\n{long_text}\n请只回复一个汉字：好"}
        r0 = await run_stream(llm, [sys_m, u1])
        rows = []
        for i in range(3):
            r = await run_stream(llm, [sys_m, u1, {"role": "assistant", "content": "好"},
                                       {"role": "user", "content": f"第{i+2}轮：请只回复一个汉字：行"}])
            rows.append({"ttft_ms": r["ttft_ms"], "cached_tokens": r["usage"].get("prompt_tokens_details", {}).get("cached_tokens"),
                         "prompt_tokens": r["usage"].get("prompt_tokens")})
        out.setdefault("long42k", {})[name] = {"prime_ttft_ms": r0["ttft_ms"], "append_ttft_ms": stat([x["ttft_ms"] for x in rows if x["ttft_ms"]]), "rows": rows}
        print(f"[{name}] 42K prime={r0['ttft_ms']} append={rows}", flush=True)

    # reflect json_object
    for name, llm in (("http", http_llm), ("ws", ws_llm)):
        rows = []
        for _ in range(3):
            t0 = time.perf_counter()
            try:
                res = await llm.reflect_low_thinking([{"role": "user", "content": "判断 1+1=2 是否成立，输出 JSON: {\"ok\": true/false}"}])
                elapsed = (time.perf_counter() - t0) * 1000.0
                try:
                    json.loads(res.content)
                    ok = True
                except Exception:
                    ok = False
                rows.append({"elapsed_ms": round(elapsed, 1), "json_ok": ok, "chars": len(res.content),
                             "reasoning_chars": len(res.reasoning_content),
                             "usage": res.usage})
            except Exception as exc:  # noqa: BLE001
                rows.append({"elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1), "error": f"{type(exc).__name__}: {str(exc)[:100]}"})
        out.setdefault("reflect", {})[name] = {
            "elapsed_ms": stat([x["elapsed_ms"] for x in rows]),
            "json_ok": sum(1 for x in rows if x.get("json_ok")),
            "n": len(rows),
            "rows": rows,
        }
        print(f"[{name}] reflect={out['reflect'][name]['elapsed_ms']} json_ok={out['reflect'][name]['json_ok']}/{len(rows)}", flush=True)

    # cancel behaviour (longer outputs: separate cfg with action_max_tokens=200)
    http_cancel = UnifiedDualModeLLM(LLMConfig(base_url=base, model=model, api_key_value=token, dialect="qwen4",
                                               action_max_tokens=200, action_temperature=0.1), session_id=f"ab_c_{nonce()}")
    ws_cancel = WsDualModeLLM(LLMConfig(transport="ws", ws_url=ws_url, model=model, api_key_value=token, dialect="qwen4",
                                        action_max_tokens=200, action_temperature=0.1), session_id=f"ab_c_{nonce()}")
    out["cancel"] = {}
    for name, llm, is_ws in (("http", http_cancel, False), ("ws", ws_cancel, True)):
        rows = [await cancel_case(llm, is_ws) for _ in range(3)]
        out["cancel"][name] = {
            "confirm_ms": stat([x["confirm_ms"] for x in rows if x.get("confirm_ms")]),
            "engine_stopped": [x.get("engine_stopped") for x in rows],
            "stream_after_cancel_ms": stat([x["stream_after_cancel_ms"] for x in rows]),
            "followup_ttft_ms": stat([x["followup_ttft_ms"] for x in rows if x.get("followup_ttft_ms")]),
            "rows": rows,
        }
        print(f"[{name}] cancel={out['cancel'][name]['stream_after_cancel_ms']} confirm={out['cancel'][name]['confirm_ms']} followup={out['cancel'][name]['followup_ttft_ms']}", flush=True)

    await http_llm.aclose()
    await ws_llm.aclose()
    await http_cancel.aclose()
    await ws_cancel.aclose()

    (WORKSPACE / "reports").mkdir(exist_ok=True)
    (WORKSPACE / "reports" / "ws_ab_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("short",)}, ensure_ascii=False, indent=1)[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
