#!/usr/bin/env python3
"""End-to-end voice check against the local brain (/v1/session) in dry-run mode.

Synthesizes speech with macOS `say`, streams 24 kHz PCM16 as media packets (kind=2),
and reports partial/final transcript events + telemetry timeline confirmation.
Never drives real desktop actions (mode='dry-run').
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
from pathlib import Path

import websockets

MEDIA_HEADER = struct.Struct(">BdI")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="打开计算器")
    ap.add_argument("--url", default="ws://127.0.0.1:8790/v1/session")
    ap.add_argument("--tail-silence-s", type=float, default=1.2)
    ap.add_argument("--wait-after-final-s", type=float, default=2.0)
    args = ap.parse_args()

    wav = tempfile.mktemp(suffix=".wav")
    subprocess.run(["say", "-v", "Tingting", "-o", wav, "--data-format=LEI16@24000", args.text], check=True)
    with wave.open(wav) as w:
        raw = w.readframes(w.getnframes())
    raw += b"\x00\x00" * int(24000 * args.tail_silence_s)
    audio_s = len(raw) / 2 / 24000
    print(f"[e2e] text={args.text!r} audio_ms={audio_s*1000:.0f}")

    events: list[dict] = []
    t_start = time.perf_counter()
    final_at: list[float] = []

    async with websockets.connect(args.url, max_size=16 * 1024 * 1024, open_timeout=10) as ws:
        await ws.send(json.dumps({
            "type": "session.create", "id": "e1", "ts": 0.0,
            "data": {
                "client": "e2e_voice_check/0.1",
                "displays": [{"id": 1, "width_pt": 1470, "height_pt": 956, "scale": 2.0, "origin": [0, 0]}],
                "modes": ["dry-run"], "mode": "dry-run", "drive_consent": False,
                "input_backend": "quartz", "live": True, "capabilities": [],
            },
        }))

        async def receiver():
            try:
                async for msg in ws:
                    now = time.perf_counter() - t_start
                    if isinstance(msg, bytes):
                        continue
                    ev = json.loads(msg)
                    etype = ev.get("type")
                    data = ev.get("data") or {}
                    if etype == "computer.commands":
                        for c in data.get("cmds", []):
                            await ws.send(json.dumps({
                                "type": "computer.command.results", "id": "ack_" + c["cmd_id"], "ts": now,
                                "data": {"results": [{"cmd_id": c["cmd_id"], "ok": True, "at": now}]},
                            }))
                        events.append({"t": now, "type": etype, "n": len(data.get("cmds", []))})
                        continue
                    if etype in ("live.transcript", "live.activity", "input.accepted", "task.started",
                                 "task.completed", "task.stopped", "assistant.reply", "error", "session.created"):
                        rec = {"t": round(now, 3), "type": etype, **{k: data.get(k) for k in ("text", "final", "who", "active", "source", "status", "message") if k in data}}
                        events.append(rec)
                        print("  event", rec, flush=True)
                    if etype == "live.transcript" and data.get("final") is True:
                        final_at.append(now)
            except websockets.ConnectionClosed:
                pass

        recv_task = asyncio.create_task(receiver())
        await asyncio.sleep(0.2)
        # stream 40ms chunks at real-time pace
        step = int(24000 * 0.04) * 2
        t0 = time.perf_counter()
        for i in range(0, len(raw), step):
            await ws.send(MEDIA_HEADER.pack(2, (time.perf_counter() - t0), i // step + 1) + raw[i : i + step])
            await asyncio.sleep(0.04)
        t_sent = time.perf_counter() - t_start
        print(f"[e2e] audio sent at t={t_sent:.2f}s (audio rt {audio_s:.2f}s)")
        deadline = time.perf_counter() + 20
        while time.perf_counter() < deadline:
            if final_at and (time.perf_counter() - t_start - final_at[-1]) > args.wait_after_final_s:
                break
            if not recv_task.done():
                await asyncio.sleep(0.1)
            else:
                break
        recv_task.cancel()
        try:
            await recv_task
        except asyncio.CancelledError:
            pass
    print(f"[e2e] done, final_at={[round(x,2) for x in final_at]}")
    return 0 if final_at else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
