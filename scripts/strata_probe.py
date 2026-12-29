#!/usr/bin/env python3
"""Strata engine capability + engine-side latency probe (P0-1 baseline).

Runs on the ECS host so it can talk to the serve on loopback (127.0.0.1:8001 HTTP,
127.0.0.1:8004 ws_chat) and tail the engine/server logs for exact engine-side facts
(reused/read tokens, prefill ms, cancel detection, conversation cache park/restore).

Usage:
  SKYDIVE_API_TOKEN_FILE=/tmp/.skydive_probe_token \
    /root/.local/share/strata/terminal/0.1.94/python/bin/python3.12 strata_probe.py --out /tmp/strata_probe.json

Covers:
  - short context cold/warm + KV reuse
  - ~42K long context: cold, warm-append, identical, branch-edit, rewind
  - mid-decode HTTP cancel -> engine stop latency, KV retention, resume/append, cold control
  - mid-prefill HTTP cancel -> stop latency, engine availability afterward
  - 8004 ws_chat: TTFT, in-band cancel latency, ACK & done timing
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import socket
import ssl
import sys
import threading
import time
import uuid

ENGINE_LOG = os.environ.get("STRATA_ENGINE_LOG", "/root/.local/state/strata/launch/qwen4-q4km-1m-vision.engine.log")
SERVER_LOG = os.environ.get("STRATA_SERVER_LOG", "/root/.local/state/strata/runtime/launch-qwen4-q4km-1m-vision.server.log")
BASE_HOST = os.environ.get("STRATA_PROBE_HOST", "127.0.0.1")
BASE_PORT = int(os.environ.get("STRATA_PROBE_PORT", "8001"))
WS_URL = os.environ.get("STRATA_PROBE_WS", "ws://127.0.0.1:8004")
MODEL = os.environ.get("STRATA_MODEL", "qwen4-35b-a3b-custom-qwen4-q4km")

PROMPT_RE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of \d+)? read in (\d+) ms.*?(\d+) generated in (\d+) ms"
    r".*?drafts accepted (\d+) of (\d+), (\d+) checkpoints( \(cancelled\))?"
)
READING_RE = re.compile(r"reading the prompt: ([\d,]+) of ([\d,]+) tokens, (\d+) s so far")
CACHE_RE = re.compile(r"conversation cache: (parked|restored) (\d+) tokens.*?in ([\d.]+) ms")
SKIP_PARK_RE = re.compile(r"conversation cache: (skip parking \([^)]*\)|allocation failed; skip parking)")
PREFILL_STOP_RE = re.compile(r"strata prefill: stopped in the chunk from token (\d+)")


def _token() -> str:
    path = os.environ.get("SKYDIVE_API_TOKEN_FILE", "")
    if path and os.path.exists(path):
        return open(path).read().strip()
    return os.environ.get("SKYDIVE_API_TOKEN", "")


TOKEN = _token()


class LogTail:
    def __init__(self, path: str):
        self.path = path
        self.pos = 0
        self.seek_end()

    def seek_end(self) -> None:
        try:
            self.pos = os.path.getsize(self.path)
        except OSError:
            self.pos = 0

    def poll(self) -> list[tuple[float, str]]:
        try:
            with open(self.path, "r", errors="replace") as f:
                f.seek(self.pos)
                data = f.read()
                self.pos = f.tell()
        except OSError:
            return []
        now = time.monotonic()
        out = []
        for ln in data.splitlines():
            if ln.strip():
                out.append((now, ln))
        return out


def wait_log(tail: LogTail, pred, timeout: float = 6.0, interval: float = 0.005):
    """Poll tail until a line matches pred; returns (latency_from_call_ms, line) or (None, None)."""
    t0 = time.monotonic()
    deadline = t0 + timeout
    seen = []
    while time.monotonic() < deadline:
        for ts, line in tail.poll():
            seen.append(line)
            if pred(line):
                return (ts - t0) * 1000.0, line
        time.sleep(interval)
    return None, seen[-1] if seen else None


def parse_prompt_line(line: str) -> dict | None:
    if not line:
        return None
    m = PROMPT_RE.search(line)
    if not m:
        return None
    return {
        "prompt_tokens": int(m.group(1)),
        "reused": int(m.group(2)),
        "read": int(m.group(3)),
        "read_ms": int(m.group(4)),
        "generated": int(m.group(5)),
        "gen_ms": int(m.group(6)),
        "drafts_accepted": int(m.group(7)),
        "drafts_total": int(m.group(8)),
        "checkpoints": int(m.group(9)),
        "cancelled": bool(m.group(10)),
        "line": line.strip()[:220],
    }


def collect_prompt_facts(engine_tail: LogTail, timeout: float = 3.0, want_cancel_line: bool = False,
                         server_tail: LogTail | None = None) -> dict:
    """Wait for the next prompt stats line (and optionally cancel/server done line)."""
    t0 = time.monotonic()
    facts: dict = {}
    eng_deadline = t0 + timeout
    while time.monotonic() < eng_deadline:
        for ts, line in engine_tail.poll():
            if "strata serve:" in line or "strata batch:" in line:
                p = parse_prompt_line(line)
                if p is not None and "prompt" not in facts:
                    facts["prompt"] = p
                    facts["prompt_seen_ms"] = round((ts - t0) * 1000.0, 1)
                m = PREFILL_STOP_RE.search(line)
                if m and "prefill_stop" not in facts:
                    facts["prefill_stop"] = line.strip()[:200]
            if "conversation cache:" in line:
                cm = CACHE_RE.search(line)
                if cm:
                    facts.setdefault("cache_events", []).append({
                        "event": cm.group(1), "tokens": int(cm.group(2)), "ms": float(cm.group(3)),
                    })
                elif SKIP_PARK_RE.search(line):
                    facts.setdefault("cache_events", []).append({"event": "skip_park", "line": line.strip()[:160]})
        if server_tail is not None:
            for ts, line in server_tail.poll():
                if "[strata] done:" in line:
                    facts.setdefault("server_done", line.strip()[:220])
                    if want_cancel_line and "cancel=True" in line and "cancel_detect_ms" not in facts:
                        facts["cancel_detect_ms"] = round((ts - t0) * 1000.0, 1)
        if "prompt" in facts and (not want_cancel_line or "cancel_detect_ms" in facts or "server_done" in facts):
            # small grace to capture trailing cache lines
            deadline = time.monotonic() + 0.15
            while time.monotonic() < deadline:
                for ts, line in engine_tail.poll():
                    cm = CACHE_RE.search(line)
                    if cm:
                        facts.setdefault("cache_events", []).append({
                            "event": cm.group(1), "tokens": int(cm.group(2)), "ms": float(cm.group(3)),
                        })
                if server_tail is not None:
                    for ts, line in server_tail.poll():
                        if "[strata] done:" in line and "server_done" not in facts:
                            facts["server_done"] = line.strip()[:220]
                time.sleep(0.02)
            break
        time.sleep(0.005)
    # final drain
    for ts, line in engine_tail.poll():
        p = parse_prompt_line(line)
        if p is not None and "prompt" not in facts:
            facts["prompt"] = p
        cm = CACHE_RE.search(line)
        if cm:
            facts.setdefault("cache_events", []).append({
                "event": cm.group(1), "tokens": int(cm.group(2)), "ms": float(cm.group(3)),
            })
    return facts


class StreamResult:
    def __init__(self):
        self.status = None
        self.ttft_ms = None
        self.headers_ms = None
        self.total_ms = None
        self.content = ""
        self.tokens_seen = 0
        self.usage = None
        self.t_closed = None
        self.error = None


def http_stream(messages: list[dict], *, max_tokens: int = 16, temperature: float = 0.1,
                effort: str = "off", stop_after_tokens: int | None = None,
                stop_after_ms: float | None = None) -> StreamResult:
    """POST /v1/chat/completions (stream) on loopback; optionally close socket early (cancel)."""
    res = StreamResult()
    body = json.dumps({
        "model": MODEL, "messages": messages, "stream": True, "stream_options": {"include_usage": True},
        "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": effort,
    }, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}
    conn = http.client.HTTPConnection(BASE_HOST, BASE_PORT, timeout=120)
    t0 = time.perf_counter()
    timer = None
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        res.status = resp.status
        res.headers_ms = (time.perf_counter() - t0) * 1000.0
        if stop_after_ms is not None:
            # Emulates a client dropping the connection mid-prefill: close the real response socket.
            def _abort():
                for target in (conn.sock, getattr(getattr(resp, "fp", None), "raw", None) and getattr(resp.fp.raw, "_sock", None)):
                    try:
                        if target is not None:
                            target.shutdown(socket.SHUT_RDWR)
                    except Exception:
                        pass
                try:
                    resp.close()
                except Exception:
                    pass
                res.t_closed = time.perf_counter()

            timer = threading.Timer(stop_after_ms / 1000.0, _abort)
            timer.daemon = True
            timer.start()
        while True:
            line = resp.fp.readline()
            if not line:
                break
            s = line.decode("utf-8", "replace").strip()
            if not s.startswith("data:"):
                continue
            data = s[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except Exception:
                continue
            if isinstance(ev.get("usage"), dict):
                res.usage = ev["usage"]
            ch = ev.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                txt = delta.get("content")
                if txt:
                    if res.ttft_ms is None:
                        res.ttft_ms = (time.perf_counter() - t0) * 1000.0
                    res.content += txt
                    res.tokens_seen += 1
                    if stop_after_tokens is not None and res.tokens_seen >= stop_after_tokens:
                        break
        # early close: emulate client disconnect / abort
        if timer is not None:
            timer.cancel()
        if stop_after_tokens is not None or stop_after_ms is not None:
            for target in (conn.sock, getattr(getattr(resp, "fp", None), "raw", None) and getattr(resp.fp.raw, "_sock", None)):
                try:
                    if target is not None:
                        target.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
            try:
                resp.close()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
            if res.t_closed is None:
                res.t_closed = time.perf_counter()
            res.total_ms = (res.t_closed - t0) * 1000.0
        else:
            res.total_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:  # noqa: BLE001
        res.error = f"{type(exc).__name__}: {exc}"
        if res.t_closed is None:
            res.t_closed = time.perf_counter()
        res.total_ms = (res.t_closed - t0) * 1000.0
        try:
            conn.close()
        except Exception:
            pass
    return res


def count_tokens(messages: list[dict]) -> int:
    body = json.dumps({"model": MODEL, "messages": messages}, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}
    conn = http.client.HTTPConnection(BASE_HOST, BASE_PORT, timeout=60)
    conn.request("POST", "/v1/messages/count_tokens", body=body, headers=headers)
    resp = conn.getresponse()
    data = json.loads(resp.read().decode())
    conn.close()
    return int(data.get("input_tokens") or 0)


def make_long_text(target_tokens: int) -> tuple[str, int]:
    """Build a deterministic CJK text sized to ~target tokens (calibrated with the server tokenizer)."""
    line = "请检查当前屏幕上可见窗口的标题以及状态栏中的时间显示，然后确认输入框是否处于聚焦状态。"
    unit = (line + "\n")
    probe = count_tokens([{"role": "user", "content": unit * 5}])
    per_unit = max(1.0, probe / 5.0)
    n = max(1, int(target_tokens / per_unit))
    text = unit * n
    actual = count_tokens([{"role": "user", "content": text}])
    # adjust linearly once
    for _ in range(3):
        if abs(actual - target_tokens) <= target_tokens * 0.02:
            break
        factor = target_tokens / max(1, actual)
        n = max(1, int(n * factor))
        text = unit * n
        actual = count_tokens([{"role": "user", "content": text}])
    return text, actual


def nonce() -> str:
    return uuid.uuid4().hex[:10]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/strata_probe.json")
    ap.add_argument("--long-tokens", type=int, default=42000)
    args = ap.parse_args()

    engine_tail = LogTail(ENGINE_LOG)
    server_tail = LogTail(SERVER_LOG)
    results: dict = {
        "host": {"base": f"http://{BASE_HOST}:{BASE_PORT}", "ws": WS_URL, "model": MODEL,
                 "engine_log": ENGINE_LOG, "server_log": SERVER_LOG},
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    def fresh_tails():
        engine_tail.seek_end()
        server_tail.seek_end()

    # ---------------- T1 short context cold/warm ----------------
    print("[probe] T1 short cold/warm", flush=True)
    t1 = {}
    n1 = nonce()
    msgs_short = [{"role": "user", "content": f"[nonce {n1}] Reply with the single word: pong"}]
    for label in ("cold", "warm"):
        fresh_tails()
        r = http_stream(msgs_short, max_tokens=8)
        facts = collect_prompt_facts(engine_tail, timeout=2.0)
        t1[label] = {
            "ttft_ms": round(r.ttft_ms, 1) if r.ttft_ms else None,
            "total_ms": round(r.total_ms, 1) if r.total_ms else None,
            "usage": r.usage, "status": r.status, "error": r.error,
            "prompt": facts.get("prompt"), "cache_events": facts.get("cache_events"),
        }
    results["short"] = t1

    # ---------------- T2 long ~42K context ----------------
    print("[probe] T2 long context ~42K", flush=True)
    t2: dict = {}
    long_text, est_tokens = make_long_text(args.long_tokens)
    n2 = nonce()
    u1 = {"role": "user", "content": f"[nonce {n2}]\n{long_text}\n请只回复一个汉字：好"}
    sys_msg = {"role": "system", "content": "You are a concise assistant."}
    # A: cold prefill of long history
    fresh_tails()
    rA = http_stream([sys_msg, u1], max_tokens=4)
    fA = collect_prompt_facts(engine_tail, timeout=8.0)
    a1 = (rA.content or "好").strip() or "好"
    t2["cold"] = {
        "est_tokens": est_tokens,
        "ttft_ms": round(rA.ttft_ms, 1) if rA.ttft_ms else None,
        "total_ms": round(rA.total_ms, 1) if rA.total_ms else None,
        "usage": rA.usage, "prompt": fA.get("prompt"), "cache_events": fA.get("cache_events"),
        "reply": rA.content[:40],
    }
    # B: append next turn (warm/continuation)
    u2 = {"role": "user", "content": "继续：请只回复一个汉字：行"}
    convB = [sys_msg, u1, {"role": "assistant", "content": a1}, u2]
    fresh_tails()
    rB = http_stream(convB, max_tokens=4)
    fB = collect_prompt_facts(engine_tail, timeout=8.0)
    a2 = (rB.content or "行").strip() or "行"
    t2["append_turn"] = {
        "ttft_ms": round(rB.ttft_ms, 1) if rB.ttft_ms else None,
        "total_ms": round(rB.total_ms, 1) if rB.total_ms else None,
        "usage": rB.usage, "prompt": fB.get("prompt"), "cache_events": fB.get("cache_events"),
    }
    # C: identical warm repeat of B
    fresh_tails()
    rC = http_stream(convB, max_tokens=4)
    fC = collect_prompt_facts(engine_tail, timeout=8.0)
    t2["identical_warm"] = {
        "ttft_ms": round(rC.ttft_ms, 1) if rC.ttft_ms else None,
        "total_ms": round(rC.total_ms, 1) if rC.total_ms else None,
        "usage": rC.usage, "prompt": fC.get("prompt"),
    }
    # D: branch edit last user message (same prefix, different tail)
    convD = [sys_msg, u1, {"role": "assistant", "content": a1},
             {"role": "user", "content": "换个问题：1+1 等于几？只回复数字。"}]
    fresh_tails()
    rD = http_stream(convD, max_tokens=4)
    fD = collect_prompt_facts(engine_tail, timeout=8.0)
    t2["branch_edit_last_user"] = {
        "ttft_ms": round(rD.ttft_ms, 1) if rD.ttft_ms else None,
        "total_ms": round(rD.total_ms, 1) if rD.total_ms else None,
        "usage": rD.usage, "prompt": fD.get("prompt"),
    }
    # E: rewind (drop the assistant+u2; resend [sys,u1]) -> prompt shorter than held stream
    fresh_tails()
    rE = http_stream([sys_msg, u1], max_tokens=4)
    fE = collect_prompt_facts(engine_tail, timeout=8.0)
    t2["rewind_to_turn1"] = {
        "ttft_ms": round(rE.ttft_ms, 1) if rE.ttft_ms else None,
        "total_ms": round(rE.total_ms, 1) if rE.total_ms else None,
        "usage": rE.usage, "prompt": fE.get("prompt"),
    }
    results["long_context"] = t2

    # ---------------- T3 mid-decode HTTP cancel + resume/append ----------------
    print("[probe] T3 mid-decode cancel + resume", flush=True)
    t3: dict = {}
    enum_prompt = "请从 1 开始，用空格分隔连续输出数字 1 到 300，不要输出任何其他文字。"
    conv3 = [{"role": "user", "content": enum_prompt}]
    fresh_tails()
    r3 = http_stream(conv3, max_tokens=250, stop_after_tokens=6)
    t_close = r3.t_closed or time.perf_counter()
    cancel_ms, cancel_line = wait_log(
        server_tail, lambda l: "[strata] done:" in l and "cancel" in l, timeout=5.0
    )
    engine_after = collect_prompt_facts(engine_tail, timeout=3.0)
    t3["http_cancel"] = {
        "tokens_before_cancel": r3.tokens_seen,
        "partial_text": r3.content[:60],
        "ttft_ms": round(r3.ttft_ms, 1) if r3.ttft_ms else None,
        "close_after_open_ms": round(r3.total_ms, 1) if r3.total_ms else None,
        "cancel_line_seen_after_t0_ms": round(cancel_ms, 1) if cancel_ms is not None else None,
        "cancel_line": (cancel_line or "")[:220],
        "prompt": engine_after.get("prompt"),
        "cache_events": engine_after.get("cache_events"),
    }
    time.sleep(0.3)
    partial = (r3.content or "1 2").strip()
    # F1: follow-up with the partial assistant text (append after pause)
    conv3_cont = [{"role": "user", "content": enum_prompt},
                  {"role": "assistant", "content": partial},
                  {"role": "user", "content": "请继续输出后续数字。"}]
    fresh_tails()
    r3f1 = http_stream(conv3_cont, max_tokens=16)
    f3f1 = collect_prompt_facts(engine_tail, timeout=3.0)
    t3["followup_with_partial"] = {
        "ttft_ms": round(r3f1.ttft_ms, 1) if r3f1.ttft_ms else None,
        "total_ms": round(r3f1.total_ms, 1) if r3f1.total_ms else None,
        "usage": r3f1.usage, "prompt": f3f1.get("prompt"),
    }
    # F2: follow-up WITHOUT the partial (discard半成品)
    conv3_cont2 = [{"role": "user", "content": enum_prompt}, {"role": "user", "content": "请重新开始，只输出 1 到 10。"}]
    fresh_tails()
    r3f2 = http_stream(conv3_cont2, max_tokens=16)
    f3f2 = collect_prompt_facts(engine_tail, timeout=3.0)
    t3["followup_without_partial"] = {
        "ttft_ms": round(r3f2.ttft_ms, 1) if r3f2.ttft_ms else None,
        "total_ms": round(r3f2.total_ms, 1) if r3f2.total_ms else None,
        "usage": r3f2.usage, "prompt": f3f2.get("prompt"),
    }
    # F3: cold control (unique nonce changes prompt prefix)
    cold_conv = [{"role": "user", "content": f"[nonce {nonce()}] {enum_prompt}"},
                 {"role": "assistant", "content": partial},
                 {"role": "user", "content": "请继续输出后续数字。"}]
    fresh_tails()
    r3fc = http_stream(cold_conv, max_tokens=16)
    f3fc = collect_prompt_facts(engine_tail, timeout=3.0)
    t3["cold_control"] = {
        "ttft_ms": round(r3fc.ttft_ms, 1) if r3fc.ttft_ms else None,
        "total_ms": round(r3fc.total_ms, 1) if r3fc.total_ms else None,
        "usage": r3fc.usage, "prompt": f3fc.get("prompt"),
    }
    results["mid_decode_cancel"] = t3

    # ---------------- T4 prefill cancel ----------------
    print("[probe] T4 prefill cancel", flush=True)
    t4: dict = {}
    n4 = nonce()
    conv4 = [{"role": "system", "content": "You are a concise assistant."},
             {"role": "user", "content": f"[nonce {n4}]\n{long_text}\n请只回复一个汉字：好"}]
    fresh_tails()
    r4 = http_stream(conv4, max_tokens=8, stop_after_ms=300.0)
    # measure from close to engine prefill stop / prompt(cancelled) line
    t0p = time.monotonic()
    stop_ms = None
    prefill_stop_line = None
    prompt_line = None
    cancel_done_ms = None
    reading_events: list[str] = []
    deadline = t0p + 8.0
    while time.monotonic() < deadline:
        for ts, line in engine_tail.poll():
            if PREFILL_STOP_RE.search(line) and prefill_stop_line is None:
                prefill_stop_line = line.strip()[:200]
                stop_ms = (ts - t0p) * 1000.0
            p = parse_prompt_line(line)
            if p is not None and prompt_line is None:
                prompt_line = p
        for ts, line in server_tail.poll():
            rm = READING_RE.search(line)
            if rm:
                reading_events.append(line.strip()[:120])
            if "[strata] done:" in line and "cancel=True" in line and cancel_done_ms is None:
                cancel_done_ms = (ts - t0p) * 1000.0
        if prompt_line is not None:
            break
        time.sleep(0.005)
    t4["prefill_cancel"] = {
        "closed_after_ms": round(r4.total_ms, 1) if r4.total_ms else None,
        "tokens_seen": r4.tokens_seen,
        "prefill_stop_line": prefill_stop_line,
        "prefill_stop_after_close_ms": round(stop_ms, 1) if stop_ms is not None else None,
        "cancel_done_after_close_ms": round(cancel_done_ms, 1) if cancel_done_ms is not None else None,
        "reading_events": reading_events[:6],
        "prompt": prompt_line,
    }
    # immediately after cancel: send a short unrelated request to confirm the engine is available
    time.sleep(0.05)
    fresh_tails()
    r4b = http_stream([{"role": "user", "content": f"[nonce {nonce()}] Reply with one word: ok"}], max_tokens=4)
    f4b = collect_prompt_facts(engine_tail, timeout=3.0)
    t4["short_after_prefill_cancel"] = {
        "ttft_ms": round(r4b.ttft_ms, 1) if r4b.ttft_ms else None,
        "total_ms": round(r4b.total_ms, 1) if r4b.total_ms else None,
        "prompt": f4b.get("prompt"),
    }
    results["prefill_cancel"] = t4

    # ---------------- T5 ws_chat 8004: TTFT + in-band cancel ----------------
    print("[probe] T5 ws_chat 8004", flush=True)
    t5: dict = {}
    try:
        import asyncio
        import websockets

        async def ws_basic():
            async with websockets.connect(WS_URL, max_size=64 * 1024 * 1024, open_timeout=10) as ws:
                rid = uuid.uuid4().hex
                t0 = time.perf_counter()
                await ws.send(json.dumps({
                    "type": "gen", "rid": rid,
                    "messages": [{"role": "user", "content": f"[nonce {nonce()}] Reply with the single word: pong"}],
                    "max_tokens": 8, "reasoning_effort": "off", "stream": True, "temperature": 0.1,
                }, ensure_ascii=False))
                ttft = None
                usage = None
                ntok = 0
                while True:
                    m = json.loads(await ws.recv())
                    if m.get("type") == "token" and m.get("kind") == "content":
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000.0
                        ntok += 1
                    elif m.get("type") == "done":
                        usage = m.get("usage")
                        break
                    elif m.get("type") == "error":
                        return {"error": m.get("text")}
                return {"ttft_ms": round(ttft, 1) if ttft else None,
                        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "tokens": ntok, "usage": usage}

        async def ws_cancel():
            async with websockets.connect(WS_URL, max_size=64 * 1024 * 1024, open_timeout=10) as ws:
                rid = uuid.uuid4().hex
                t0 = time.perf_counter()
                await ws.send(json.dumps({
                    "type": "gen", "rid": rid,
                    "messages": [{"role": "user", "content": "请从 1 开始，用空格分隔连续输出数字 1 到 300，不要输出任何其他文字。"}],
                    "max_tokens": 250, "reasoning_effort": "off", "stream": True, "temperature": 0.1,
                }, ensure_ascii=False))
                ttft = None
                ntok = 0
                t_cancel = None
                ack_ms = None
                done_ms = None
                done_cancelled = None
                while True:
                    m = json.loads(await ws.recv())
                    t = m.get("type")
                    if t == "token" and m.get("kind") == "content":
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000.0
                        ntok += 1
                        if ntok >= 6 and t_cancel is None:
                            t_cancel = time.perf_counter()
                            await ws.send(json.dumps({"type": "cancel", "rid": rid}))
                    elif t == "state" and m.get("state") == "CANCEL_ACK":
                        if ack_ms is None and t_cancel is not None:
                            ack_ms = (time.perf_counter() - t_cancel) * 1000.0
                    elif t == "done":
                        if t_cancel is not None:
                            done_ms = (time.perf_counter() - t_cancel) * 1000.0
                        done_cancelled = m.get("cancelled")
                        break
                return {"ttft_ms": round(ttft, 1) if ttft else None,
                        "tokens_before_cancel": ntok,
                        "ack_ms": round(ack_ms, 1) if ack_ms is not None else None,
                        "done_after_cancel_ms": round(done_ms, 1) if done_ms is not None else None,
                        "done_cancelled": done_cancelled}

        t5["basic"] = asyncio.run(ws_basic())
        fresh_tails()
        t5["cancel"] = asyncio.run(ws_cancel())
        cancel_ms, cancel_line = wait_log(server_tail, lambda l: "[strata] done:" in l and "cancel=True" in l, timeout=3.0)
        t5["cancel"]["server_cancel_line"] = (cancel_line or "")[:200]
        t5["cancel"]["cancel_line_after_ws_done_ms"] = round(cancel_ms, 1) if cancel_ms is not None else None
        time.sleep(0.2)
    except Exception as exc:  # noqa: BLE001
        t5["error"] = f"{type(exc).__name__}: {exc}"
    results["ws_chat_8004"] = t5

    # ---------------- T6 engine availability/status snapshot ----------------
    try:
        conn = http.client.HTTPConnection(BASE_HOST, BASE_PORT, timeout=3)
        conn.request("GET", "/v1/status", headers={"Authorization": f"Bearer {TOKEN}"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        conn.close()
        results["status_after"] = {"http": resp.status, "body": raw[:600]}
    except Exception as exc:  # noqa: BLE001
        results["status_after"] = {"error": f"{type(exc).__name__}: {exc}"}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(f"[probe] wrote {args.out}")
    print(json.dumps(results, ensure_ascii=False)[:1200])
    return 0


if __name__ == "__main__":
    sys.exit(main())
