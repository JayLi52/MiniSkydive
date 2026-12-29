#!/usr/bin/env python3
"""P0-4 E2E: VAD `speech_start` -> immediate WS in-band cancel/pause -> false-trigger resume.

Connects to the local brain `/v1/session` in dry-run, sends a text goal that produces a long
fast-action generation, then streams synthesized filler speech ("okay") as 24 kHz PCM16 media
packets at real-time pace. The brain's VAD fires `speech_start` ~100 ms into the audio, which
must (1) send a WS cancel immediately without waiting for ASR, (2) wait for the engine to
confirm `engine_stopped`, (3) when cloud ASR finalizes the filler, resume the paused turn and
retry the fast request from clean state, and (4) finish exactly once without stale actions.

Timings are extracted from `runs/perf/timeline.jsonl` using the unified trace/turn/request ids.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import struct
import subprocess
import sys
import tempfile
import time
import wave
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import websockets
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
DEFAULT_TIMELINE = ROOT / "runs" / "perf" / "timeline.jsonl"
MEDIA_HEADER = struct.Struct(">BdI")
DEFAULT_GOAL = "请用 say 命令说出从 1 到 150 的数字，数字之间用空格分隔，然后输出 done。不要操作电脑。"


def synth_filler_pcm(text: str = "okay", voice: str = "Samantha", tail_silence_s: float = 1.6, rate: int = 24000) -> bytes:
    wav = tempfile.mktemp(suffix=".wav")
    try:
        subprocess.run(
            ["say", "-v", voice, "-o", wav, f"--data-format=LEI16@{rate}", text],
            check=True,
        )
        with wave.open(wav) as w:
            if w.getframerate() != rate or w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise RuntimeError(f"unexpected wav format: rate={w.getframerate()} ch={w.getnchannels()} width={w.getsampwidth()}")
            pcm = w.readframes(w.getnframes())
    finally:
        try:
            Path(wav).unlink()
        except OSError:
            pass
    return pcm + b"\x00\x00" * int(rate * tail_silence_s)


def make_frame_jpeg(seq: int = 1) -> bytes:
    img = Image.new("RGB", (960, 540), (28, 34, 46))
    d = ImageDraw.Draw(img)
    d.rectangle([60, 50, 900, 490], outline=(120, 170, 255), width=4)
    d.rectangle([120, 130, 480, 200], fill=(50, 70, 110))
    d.text((140, 150), f"Skydive E2E dry-run frame seq={seq}", fill=(235, 240, 250))
    d.ellipse([640, 300, 760, 420], fill=(80, 190, 140))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=72)
    return buf.getvalue()


class TimelineTail:
    """Incrementally reads complete JSONL records appended to the telemetry timeline."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = path.stat().st_size if path.exists() else 0
        self.records: list[dict[str, Any]] = []

    def poll(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return out
        if size < self.offset:
            self.offset = 0
        if size == self.offset:
            return out
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return out
        consumed = data.rfind(b"\n") + 1
        if consumed <= 0:
            return out
        self.offset += consumed
        for line in data[:consumed].splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if isinstance(rec, dict):
                self.records.append(rec)
                out.append(rec)
        return out

    def find(self, pred: Callable[[dict[str, Any]], bool]) -> dict[str, Any] | None:
        for rec in self.records:
            if pred(rec):
                return rec
        return None

    def all(self, pred: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
        return [rec for rec in self.records if pred(rec)]


async def run(args: argparse.Namespace) -> int:
    filler_pcm = synth_filler_pcm(args.filler, args.voice, args.tail_silence)
    new_input_pcm = (
        synth_filler_pcm(args.new_input, args.cn_voice, args.tail_silence)
        if args.scenario == "new_input" else b""
    )
    frame = make_frame_jpeg(1)
    tail = TimelineTail(Path(args.timeline))

    send_lock = asyncio.Lock()
    events: list[dict[str, Any]] = []
    task_states: list[dict[str, Any]] = []
    t_conn = time.perf_counter()

    async def send_json(ws, obj: dict[str, Any]) -> None:
        async with send_lock:
            await ws.send(json.dumps(obj, ensure_ascii=False))

    async with websockets.connect(args.url, max_size=32 * 1024 * 1024, open_timeout=10) as ws:
        async def receiver() -> None:
            try:
                async for raw in ws:
                    if isinstance(raw, bytes):
                        continue
                    now = round(time.perf_counter() - t_conn, 3)
                    try:
                        ev = json.loads(raw)
                    except Exception:
                        continue
                    etype = ev.get("type")
                    data = ev.get("data") or {}
                    if etype == "computer.commands":
                        results = []
                        for c in data.get("cmds", []):
                            results.append({
                                "cmd_id": c.get("cmd_id"),
                                "ok": True,
                                "at": round(time.perf_counter() - t_conn, 3),
                                "exec_ms": 1.0,
                            })
                        await send_json(ws, {
                            "type": "computer.command.results",
                            "id": "ack_" + str(ev.get("id") or ""),
                            "ts": now,
                            "data": {"results": results},
                        })
                        events.append({"t": now, "type": etype, "n": len(results), "cmds": [c.get("line") for c in data.get("cmds", [])]})
                        print(f"  event t={now:6.2f} {etype} n={len(results)} cmds={[c.get('line') for c in data.get('cmds', [])]}", flush=True)
                        continue
                    if etype == "media.frame.request":
                        await send_json(ws, {
                            "type": "media.frame.result",
                            "id": "ack_" + str(ev.get("id") or ""),
                            "ts": now,
                            "data": {"request_id": data.get("request_id"), "ok": False},
                        })
                        continue
                    if etype in (
                        "live.transcript", "live.activity", "input.accepted", "task.started",
                        "task.completed", "task.updated", "task.outcome", "task.stopped",
                        "assistant.reply", "error", "session.created",
                    ):
                        rec = {"t": now, "type": etype}
                        for k in ("text", "final", "who", "active", "source", "status", "message",
                                  "reason", "task_id", "state", "outcome"):
                            if k in data:
                                rec[k] = data[k]
                        events.append(rec)
                        if etype in ("task.completed", "task.updated", "task.outcome", "task.stopped", "live.transcript", "error"):
                            print(f"  event t={now:6.2f} {rec}", flush=True)
                        if etype in ("task.completed", "task.outcome", "task.stopped"):
                            task_states.append(rec)
            except websockets.ConnectionClosed:
                pass

        recv_task = asyncio.create_task(receiver())

        async def poller() -> None:
            while True:
                tail.poll()
                await asyncio.sleep(0.02)

        poll_task = asyncio.create_task(poller())

        async def wait_tl(pred: Callable[[dict[str, Any]], bool], timeout_s: float, desc: str) -> dict[str, Any]:
            deadline = time.perf_counter() + timeout_s
            while time.perf_counter() < deadline:
                tail.poll()
                found = tail.find(pred)
                if found is not None:
                    return found
                await asyncio.sleep(0.02)
            raise TimeoutError(f"timed out waiting for {desc}")

        await send_json(ws, {
            "type": "session.create", "id": "e1", "ts": 0.0,
            "data": {
                "client": "e2e_barge_in/0.1",
                "displays": [{"id": 1, "width_pt": 1470, "height_pt": 956, "scale": 2.0, "origin": [0, 0]}],
                "modes": ["dry-run"], "mode": "dry-run", "drive_consent": False,
                "input_backend": "quartz", "live": True, "capabilities": [],
            },
        })
        # wait for session.created in WS events
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline and not any(e["type"] == "session.created" for e in events):
            await asyncio.sleep(0.02)
        await send_json(ws, {"type": "live.start", "id": "live1", "ts": time.perf_counter() - t_conn, "data": {}})
        await asyncio.sleep(0.05)
        # initial dry-run frame (kind=1 JPEG)
        await ws.send(MEDIA_HEADER.pack(1, 0.0, 1) + frame)
        await asyncio.sleep(0.1)
        tail.poll()  # drop anything unrelated from before the goal

        t_goal = time.perf_counter()
        await send_json(ws, {
            "type": "input.text.append", "id": "goal1", "ts": round(t_goal - t_conn, 3),
            "data": {"text": args.goal},
        })

        turn_start = await wait_tl(
            lambda r: r.get("kind") == "turn.start" and r.get("source") == "text" and r.get("goal_chars") == len(args.goal),
            args.start_timeout, "turn.start",
        )
        turn_trace = turn_start.get("trace_id")
        turn_id = turn_start.get("turn_id")
        print(f"[e2e] turn.start trace={turn_trace} turn={turn_id}", flush=True)

        if args.scenario == "prefill":
            first_ev = await wait_tl(
                lambda r: r.get("kind") == "llm.request.start" and r.get("call") == "fast" and r.get("trace_id") == turn_trace,
                args.start_timeout, "llm.request.start",
            )
            print(f"[e2e] fast request.start rid={first_ev.get('request_id')}", flush=True)
            if args.prefill_delay_ms > 0:
                await asyncio.sleep(args.prefill_delay_ms / 1000.0)
        else:
            first_ev = await wait_tl(
                lambda r: r.get("kind") == "llm.first_token" and r.get("call") == "fast" and r.get("trace_id") == turn_trace,
                args.start_timeout, "llm.first_token",
            )
            print(f"[e2e] fast first_token ttft={first_ev.get('ttft_ms')}ms rid={first_ev.get('request_id')}", flush=True)

        pkt_seq = 3

        async def stream_pcm(pcm: bytes) -> None:
            nonlocal pkt_seq
            step = int(24000 * 0.04) * 2
            for i in range(0, len(pcm), step):
                pkt_seq += 1
                async with send_lock:
                    await ws.send(MEDIA_HEADER.pack(2, round(time.perf_counter() - t_goal, 4), pkt_seq) + pcm[i : i + step])
                await asyncio.sleep(0.04)

        first_pcm = new_input_pcm if args.scenario == "new_input" else filler_pcm
        await stream_pcm(first_pcm)
        print(f"[e2e] audio streamed ({len(first_pcm)/2/24000:.2f}s) scenario={args.scenario} at t+{time.perf_counter() - t_goal:.2f}s", flush=True)

        if args.scenario == "double":
            deadline = time.perf_counter() + args.start_timeout
            retry_start_ev = None
            while time.perf_counter() < deadline:
                tail.poll()
                starts = [
                    r for r in tail.records
                    if r.get("kind") == "llm.request.start" and r.get("call") == "fast" and r.get("trace_id") == turn_trace
                ]
                if len(starts) >= 2:
                    retry_start_ev = starts[1]
                    break
                if any(e["type"] in ("task.stopped", "task.outcome") for e in events):
                    break
                await asyncio.sleep(0.02)
            if retry_start_ev is not None:
                await wait_tl(
                    lambda r: r.get("kind") == "llm.first_token" and r.get("request_id") == retry_start_ev.get("request_id"),
                    args.start_timeout, "retry first_token",
                )
                print(f"[e2e] second barge-in while retry decoding rid={retry_start_ev.get('request_id')}", flush=True)
                await stream_pcm(filler_pcm)
                print(f"[e2e] second filler streamed at t+{time.perf_counter() - t_goal:.2f}s", flush=True)

        new_turn_start = None
        new_done_ev = None
        if args.scenario == "new_input":
            try:
                new_turn_start = await wait_tl(
                    lambda r: r.get("kind") == "turn.start" and r.get("source") == "voice"
                    and float(r.get("mono", 0)) > float(first_ev.get("mono", 0)),
                    args.start_timeout, "new voice turn.start",
                )
                print(f"[e2e] new voice turn.start trace={new_turn_start.get('trace_id')} at t+{time.perf_counter() - t_goal:.2f}s", flush=True)
            except TimeoutError as exc:
                print(f"[e2e] {exc}", flush=True)

        # Wait for the turn(s) to end (complete / stopped / timeout)
        deadline = time.perf_counter() + args.complete_timeout
        done_ev = None
        accel_seen = 0
        while time.perf_counter() < deadline:
            tail.poll()
            done_ev = tail.find(lambda r: r.get("kind") == "turn.end" and r.get("trace_id") == turn_trace)
            if args.scenario == "new_input" and new_turn_start is not None:
                new_done_ev = tail.find(lambda r: r.get("kind") == "turn.end" and r.get("trace_id") == new_turn_start.get("trace_id"))
                if done_ev is not None and new_done_ev is not None:
                    break
            else:
                if done_ev is not None:
                    break
                n_term = sum(1 for e in events if e["type"] in ("task.completed", "task.outcome", "task.stopped"))
                if n_term > accel_seen:
                    accel_seen = n_term
                    # give turn.end / teardown events a brief moment to flush
                    await asyncio.sleep(0.3)
                    tail.poll()
                    done_ev = tail.find(lambda r: r.get("kind") == "turn.end" and r.get("trace_id") == turn_trace)
                    if done_ev is not None:
                        break
            await asyncio.sleep(0.05)

        await asyncio.sleep(0.2)
        tail.poll()
        poll_task.cancel()
        recv_task.cancel()
        for t in (poll_task, recv_task):
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass

    # ---- analysis -------------------------------------------------------------
    records = list(tail.records)
    new_turn_trace = new_turn_start.get("trace_id") if new_turn_start else None

    vad_starts = [
        r for r in records
        if r.get("kind") == "vad.speech_start" and float(r.get("mono", 0)) >= float(turn_start.get("mono", 0))
    ]
    extra_traces = {r.get("trace_id") for r in vad_starts if r.get("trace_id") not in (None, turn_trace)}
    if new_turn_trace and new_turn_trace != turn_trace:
        extra_traces.add(new_turn_trace)
    combined = [
        r for r in records
        if r.get("trace_id") == turn_trace
        or r.get("target_trace_id") == turn_trace
        or r.get("trace_id") in extra_traces
        or (new_turn_trace and r.get("target_trace_id") == new_turn_trace)
    ]
    combined.sort(key=lambda r: (float(r.get("mono", 0)), r.get("kind", "")))

    def sel(kind: str, *, trace_scope: str | None = None, pred: Callable[[dict[str, Any]], bool] | None = None) -> list[dict[str, Any]]:
        out = []
        for r in combined:
            if r.get("kind") != kind:
                continue
            if trace_scope is not None and r.get("trace_id") != trace_scope:
                continue
            if pred is not None and not pred(r):
                continue
            out.append(r)
        return out

    def ms(a: dict[str, Any] | None, b: dict[str, Any] | None) -> float | None:
        if not a or not b:
            return None
        return round((float(b.get("mono", 0.0)) - float(a.get("mono", 0.0))) * 1000.0, 1)

    llm_starts = sel("llm.request.start", trace_scope=turn_trace, pred=lambda r: r.get("call") == "fast")
    llm_ends = sel("llm.request.end", trace_scope=turn_trace, pred=lambda r: r.get("call") == "fast")
    first_tokens = sel("llm.first_token", trace_scope=turn_trace, pred=lambda r: r.get("call") == "fast")
    cancel_sents = sel("llm.cancel.sent", trace_scope=turn_trace)
    cancel_acks = sel("llm.cancel.ack", trace_scope=turn_trace)
    cancel_dones = sel("llm.cancel.done", trace_scope=turn_trace)
    pauses = sel("barge_in.pause")
    resumes = sel("barge_in.resume", pred=lambda r: r.get("target_trace_id") == turn_trace)
    waits = sel("barge_in.wait", trace_scope=turn_trace)
    resumed = sel("barge_in.resumed", trace_scope=turn_trace)
    retries = sel("barge_in.retry_request", trace_scope=turn_trace)
    old_actions = sel("action.result", trace_scope=turn_trace)
    _verb_counts: dict[str, int] = {}
    for _a in old_actions:
        _v = str(_a.get("verb") or "")
        _verb_counts[_v] = _verb_counts.get(_v, 0) + 1
    duplicate_action = any(n > 1 for v, n in _verb_counts.items() if v not in ("", "noop"))

    cycles: list[dict[str, Any]] = []
    for i, cd in enumerate(cancel_dones):
        rid = cd.get("request_id")
        cs = next((r for r in cancel_sents if r.get("request_id") == rid), None)
        ca = next((r for r in cancel_acks if r.get("request_id") == rid), None)
        end = next((r for r in llm_ends if r.get("request_id") == rid), None)
        ft = next((r for r in first_tokens if r.get("request_id") == rid), None)
        vs = next((v for v in reversed(vad_starts) if cs and float(v.get("mono", 0)) <= float(cs.get("mono", 0))), None)
        rsm = next((r for r in resumes if float(r.get("mono", 0)) >= float(cd.get("mono", 0))), None)
        next_req = llm_starts[i + 1] if i + 1 < len(llm_starts) else None
        next_end = next((e for e in llm_ends if next_req and e.get("request_id") == next_req.get("request_id")), None)
        cycles.append({
            "cycle": i + 1,
            "request_id": rid,
            "vad_trace_id": vs.get("trace_id") if vs else None,
            "barge_pause_seen": len(pauses) > i,
            "ws_cancel_sent": cs is not None,
            "ws_cancel_ack_found": ca.get("found") if ca else None,
            "ws_cancel_engine_stopped": cd.get("engine_stopped"),
            "ws_cancel_done_cancelled": cd.get("cancelled"),
            "old_request_end_status": end.get("status") if end else None,
            "first_token_before_cancel": bool(ft and cs and float(ft.get("mono", 0)) < float(cd.get("mono", 0))),
            "old_request_first_token_seen": ft is not None,
            "vad_start_to_cancel_sent_ms": ms(vs, cs),
            "vad_start_to_cancel_ack_ms": ms(vs, ca),
            "vad_start_to_cancel_done_ms": ms(vs, cd),
            "cancel_sent_to_ack_ms": ms(cs, ca),
            "cancel_sent_to_done_ms": ms(cs, cd),
            "first_token_to_cancel_done_ms": ms(ft, cd),
            "cancel_done_to_resume_ms": ms(cd, rsm),
            "resume_to_retry_request_ms": ms(rsm, next_req),
            "resume_seen": rsm is not None,
            "retry_request_id": next_req.get("request_id") if next_req else None,
            "retry_request_status": next_end.get("status") if next_end else None,
            "server_ack_ms": ca.get("ack_ms") if ca else None,
            "server_done_ms": cd.get("done_ms") if cd else None,
            "cancel_finish": cd.get("finish") if cd else None,
        })

    first = cycles[0] if cycles else {}
    retry_start = llm_starts[-1] if len(llm_starts) >= 2 else None
    new_end = next((r for r in llm_ends if retry_start and r.get("request_id") == retry_start.get("request_id")), None)
    task_ev = next((e for e in reversed(events) if e["type"] in ("task.outcome", "task.completed", "task.stopped")), None)
    stopped_ev = next((e for e in events if e["type"] == "task.stopped"), None)
    old_turn_end_cancelled = bool(done_ev and done_ev.get("cancelled"))
    stop_current_events = sel("interrupt.stop_current")
    superseded_meta = next((e for e in events if e.get("reason") == "superseded_by_new_input"), None)
    completed = (
        bool(done_ev) and stopped_ev is None
        and (task_ev is None or task_ev.get("type") == "task.outcome" and task_ev.get("outcome") == "completed")
    )

    new_turn: dict[str, Any] = {}
    if new_turn_trace:
        nt_starts = sel("llm.request.start", trace_scope=new_turn_trace, pred=lambda r: r.get("call") == "fast")
        nt_ends = sel("llm.request.end", trace_scope=new_turn_trace)
        nt_actions = sel("action.result", trace_scope=new_turn_trace)
        nt_ended = new_done_ev is not None
        new_turn = {
            "trace_id": new_turn_trace,
            "turn_id": new_turn_start.get("turn_id"),
            "started_mono": new_turn_start.get("mono"),
            "n_fast_requests": len(nt_starts),
            "fast_request_statuses": [e.get("status") for e in nt_ends if e.get("call") == "fast"],
            "n_actions": len(nt_actions),
            "actions": [{"verb": a.get("verb"), "ok": a.get("ok")} for a in nt_actions],
            "turn_ended": nt_ended,
            "turn_end_cancelled": (new_done_ev or {}).get("cancelled") if new_done_ev else None,
            "turn_completed": bool(nt_ended and not (new_done_ev or {}).get("cancelled")),
            "elapsed_ms": ms(new_turn_start, new_done_ev),
        }

    chk = {
        "vad_speech_start_seen": bool(vad_starts),
        "barge_pause_seen": len(pauses) >= 1,
        "barge_pause_cancelled_requests": pauses[0].get("cancelled_requests") if pauses else None,
        "ws_cancel_sent": first.get("ws_cancel_sent", False),
        "ws_cancel_ack_found": first.get("ws_cancel_ack_found"),
        "ws_cancel_engine_stopped": first.get("ws_cancel_engine_stopped"),
        "ws_cancel_done_cancelled": first.get("ws_cancel_done_cancelled"),
        "old_request_end_status": first.get("old_request_end_status"),
        "first_token_before_cancel": first.get("first_token_before_cancel"),
        "old_request_first_token_seen": first.get("old_request_first_token_seen"),
        "false_trigger_resume_seen": len(resumes) >= 1,
        "barge_wait_seen": len(waits) >= 1,
        "barge_resumed_seen": len(resumed) >= 1,
        "retry_request_seen": retry_start is not None,
        "retry_request_status": new_end.get("status") if new_end else None,
        "task_completed": completed,
        "task_event": task_ev,
        "task_stopped": stopped_ev,
        "n_cancel_cycles": len(cycles),
        "all_engine_stopped": bool(cycles) and all(c.get("ws_cancel_engine_stopped") is True for c in cycles),
        "n_fast_requests": len(llm_starts),
        "n_actions_executed": len(old_actions),
        "action_verb_counts": _verb_counts,
        "duplicate_action": duplicate_action,
        "actions": [{"verb": a.get("verb"), "ok": a.get("ok"), "elapsed_ms": a.get("elapsed_ms")} for a in old_actions],
        "cycles": cycles,
    }
    lat = {k: v for k, v in first.items() if k.endswith("_ms")}
    if waits and first.get("vad_start_to_cancel_done_ms") is not None:
        done0 = next((r for r in cancel_dones if r.get("request_id") == first.get("request_id")), None)
        if done0 is not None:
            lat["barge_wait_started_ms"] = round((float(waits[0]["mono"]) - float(done0["mono"])) * 1000.0, 1)

    if args.scenario == "new_input":
        chk["old_turn_end_cancelled"] = old_turn_end_cancelled
        chk["task_stopped_reason"] = (
            stopped_ev.get("reason") if stopped_ev
            else (superseded_meta.get("reason") if superseded_meta else None)
        )
        chk["stop_current_reason"] = next(
            (r.get("reason") for r in stop_current_events if r.get("reason") == "superseded_by_new_input"), None
        )
        chk["old_actions_count"] = len(old_actions)
        chk["new_turn"] = new_turn
        chk["task_completed"] = bool(new_turn.get("turn_completed"))

    report = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scenario": args.scenario,
        "goal": args.goal,
        "filler": args.filler if args.scenario != "new_input" else args.new_input,
        "ws_url": args.url,
        "timeline": args.timeline,
        "turn_trace_id": turn_trace,
        "turn_id": turn_id,
        "vad_trace_id": vad_starts[0].get("trace_id") if vad_starts else None,
        "new_turn": new_turn,
        "checks": chk,
        "latency_ms": lat,
        "server_reported": {
            "cancel_ack_ms": first.get("server_ack_ms"),
            "cancel_done_ms": first.get("server_done_ms"),
            "cancel_finish": first.get("cancel_finish"),
        },
        "events_timeline": [
            {
                k: r.get(k)
                for k in ("mono", "kind", "trace_id", "turn_id", "request_id", "target_trace_id", "target_turn_id",
                          "call", "status", "ttft_ms", "elapsed_ms", "ack_ms", "done_ms", "engine_stopped", "cancelled",
                          "found", "reason", "context", "step", "verb", "ok", "cancelled_requests", "cancel_send_ms",
                          "after_ms", "source")
                if k in r
            }
            for r in combined
        ],
        "ws_events": events,
    }

    out_path = Path(args.out) if args.out else (WORKSPACE / "reports" / f"barge_in_e2e_{args.scenario}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== summary ===")
    print(json.dumps({k: report[k] for k in ("scenario", "turn_trace_id", "vad_trace_id", "new_turn", "checks", "latency_ms", "server_reported")}, ensure_ascii=False, indent=2))
    print(f"[e2e] wrote {out_path}")

    if args.scenario == "new_input":
        ok = bool(
            chk["vad_speech_start_seen"] and chk["barge_pause_seen"]
            and chk["ws_cancel_sent"] and chk["ws_cancel_ack_found"] is True
            and chk["ws_cancel_engine_stopped"] is True
            and chk["old_request_end_status"] == "cancelled"
            and chk["old_turn_end_cancelled"] is True
            and chk["task_stopped_reason"] == "superseded_by_new_input"
            and chk["stop_current_reason"] == "superseded_by_new_input"
            and chk["old_actions_count"] == 0
            and new_turn.get("turn_ended") is True and new_turn.get("turn_completed") is True
        )
    elif args.scenario == "double":
        ok = bool(
            chk["vad_speech_start_seen"] and chk["n_cancel_cycles"] >= 2 and chk["all_engine_stopped"]
            and all(c.get("ws_cancel_ack_found") is True for c in cycles)
            and all(c.get("old_request_end_status") == "cancelled" for c in cycles)
            and len(resumes) >= 2 and len(resumed) >= 2
            and chk["n_fast_requests"] >= 3 and chk["retry_request_status"] == "ok"
            and chk["task_completed"] and chk["n_actions_executed"] >= 1 and not chk["duplicate_action"]
        )
    else:
        ok = bool(
            chk["vad_speech_start_seen"] and chk["barge_pause_seen"] and chk["ws_cancel_sent"]
            and chk["ws_cancel_ack_found"] is True and chk["ws_cancel_engine_stopped"] is True
            and chk["old_request_end_status"] == "cancelled" and chk["false_trigger_resume_seen"]
            and chk["barge_resumed_seen"] and chk["retry_request_seen"] and chk["task_completed"]
            and chk["n_actions_executed"] >= 1 and not chk["duplicate_action"]
        )
    print(f"[e2e] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8790/v1/session")
    ap.add_argument("--timeline", default=str(DEFAULT_TIMELINE))
    ap.add_argument("--scenario", choices=["decode", "prefill", "double", "new_input"], default="decode")
    ap.add_argument("--goal", default=DEFAULT_GOAL)
    ap.add_argument("--filler", default="okay")
    ap.add_argument("--voice", default="Samantha")
    ap.add_argument("--new-input", default="请只回复你好")
    ap.add_argument("--cn-voice", default="Tingting")
    ap.add_argument("--tail-silence", type=float, default=1.6)
    ap.add_argument("--prefill-delay-ms", type=float, default=0.0)
    ap.add_argument("--start-timeout", type=float, default=15.0)
    ap.add_argument("--complete-timeout", type=float, default=45.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
