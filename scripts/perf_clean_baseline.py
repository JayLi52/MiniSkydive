#!/usr/bin/env python3
"""P2 clean performance baseline workload (for `perf_regression_check.py --write-baseline`).

Prerequisite: archive the old mixed-load timeline (`runs/perf/timeline.jsonl`) and restart brain
so the timeline only contains this clean workload (the regression baseline is a saved metrics
snapshot; `perf_regression_check.py --timeline ... --write-baseline` writes it).

Workload (all dry-run via `/v1/session` so no real desktop actions are executed):
  1. N click+done tasks (unchanged dry-run frame -> fast request + lightweight reflect + image transfer);
  2. M overlay tasks (fast request, completes without reflect);
  3. optional `--barge-rounds K`: runs `scripts/e2e_barge_in.py --scenario decode` K times to
     collect real cancel ACK / engine-stopped samples (requires 8090 ASR bridge).

Usage:
  .venv/bin/python scripts/perf_clean_baseline.py --barge-rounds 3 --write-baseline
"""
from __future__ import annotations

import argparse
import asyncio
import json
import struct
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import websockets
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from skydive_agent.api.perf_regression import (  # noqa: E402
    default_baseline_path,
    format_regression_report,
    run_regression_check,
)

MEDIA_HEADER = struct.Struct(">BdI")
DEFAULT_TIMELINE = ROOT / "runs" / "perf" / "timeline.jsonl"

CLICK_PROMPTS = [
    "点击屏幕中央的位置，然后输出 done 完成。",
    "点击屏幕左上角的位置，然后输出 done 完成。",
    "点击屏幕右下角的位置，然后输出 done 完成。",
    "点击屏幕中间偏上的按钮，然后输出 done 完成。",
]
OVERLAY_PROMPTS = [
    "在屏幕上画一个红色圆圈，然后输出 done 完成。",
    "在屏幕上用蓝色画笔写一句你好，然后输出 done 完成。",
]
BARGE_GOALS = [
    "请用 say 命令说出从 1 到 150 的数字，数字之间用空格分隔，然后输出 done。不要操作电脑。",
    "请用 say 命令说出从 1 到 140 的数字，数字之间用空格分隔，然后输出 done。不要操作电脑。",
    "请用 say 命令说出从 1 到 160 的数字，数字之间用空格分隔，然后输出 done。不要操作电脑。",
]


def make_frame_jpeg(seq: int = 1) -> bytes:
    img = Image.new("RGB", (960, 540), (28, 34, 46))
    d = ImageDraw.Draw(img)
    d.rectangle([60, 50, 900, 490], outline=(120, 170, 255), width=4)
    d.rectangle([120, 130, 480, 200], fill=(50, 70, 110))
    d.text((140, 150), f"Skydive clean baseline frame seq={seq}", fill=(235, 240, 250))
    d.ellipse([640, 300, 760, 420], fill=(80, 190, 140))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=72)
    return buf.getvalue()


class TimelineTail:
    def __init__(self, path: Path):
        self.path = path
        self.offset = path.stat().st_size if path.exists() else 0
        self.records: list[dict[str, Any]] = []

    def poll(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not self.path.exists():
            return out
        try:
            size = self.path.stat().st_size
            if size < self.offset:
                self.offset = 0
            with self.path.open("rb") as fh:
                fh.seek(self.offset)
                data = fh.read()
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


async def wait_tl(tail: TimelineTail, pred: Callable[[dict[str, Any]], bool], timeout_s: float, desc: str) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        tail.poll()
        found = tail.find(pred)
        if found is not None:
            return found
        await asyncio.sleep(0.05)
    raise TimeoutError(f"timed out waiting for {desc}")


async def run_text_workload(args: argparse.Namespace) -> dict[str, Any]:
    timeline = Path(args.timeline)
    tail = TimelineTail(timeline)
    frame = make_frame_jpeg(1)
    send_lock = asyncio.Lock()
    events: list[dict[str, Any]] = []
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
                    try:
                        ev = json.loads(raw)
                    except Exception:
                        continue
                    etype = ev.get("type")
                    data = ev.get("data") or {}
                    if etype == "computer.commands":
                        results = [{
                            "cmd_id": c.get("cmd_id"), "ok": True,
                            "at": round(time.perf_counter() - t_conn, 3), "exec_ms": 0.5,
                        } for c in data.get("cmds", [])]
                        await send_json(ws, {
                            "type": "computer.command.results",
                            "id": "ack_" + str(ev.get("id") or ""),
                            "ts": round(time.perf_counter() - t_conn, 3),
                            "data": {"results": results},
                        })
                        continue
                    if etype == "media.frame.request":
                        await send_json(ws, {
                            "type": "media.frame.result",
                            "id": "ack_" + str(ev.get("id") or ""),
                            "ts": round(time.perf_counter() - t_conn, 3),
                            "data": {"request_id": data.get("request_id"), "ok": False},
                        })
                        continue
                    if etype in ("task.completed", "task.stopped", "task.outcome", "error", "session.created"):
                        events.append({"type": etype, **{k: data.get(k) for k in ("status", "goal", "message", "reason") if k in data}})
            except websockets.ConnectionClosed:
                pass

        recv_task = asyncio.create_task(receiver())
        await send_json(ws, {
            "type": "session.create", "id": "c1", "ts": 0.0,
            "data": {
                "client": "perf_clean_baseline/0.1",
                "displays": [{"id": 1, "width_pt": 1470, "height_pt": 956, "scale": 2.0, "origin": [0, 0]}],
                "modes": ["dry-run"], "mode": "dry-run", "drive_consent": False,
                "input_backend": "quartz", "live": True, "capabilities": [],
            },
        })
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline and not any(e["type"] == "session.created" for e in events):
            await asyncio.sleep(0.02)
        await send_json(ws, {"type": "live.start", "id": "live1", "ts": 0.0, "data": {}})
        await asyncio.sleep(0.05)
        await ws.send(MEDIA_HEADER.pack(1, 0.0, 1) + frame)
        await asyncio.sleep(0.15)
        tail.poll()

        prompts: list[str] = []
        prompts.extend(CLICK_PROMPTS[: max(0, args.click_tasks)])
        prompts.extend(OVERLAY_PROMPTS[: max(0, args.overlay_tasks)])
        task_results: list[dict[str, Any]] = []
        for idx, goal in enumerate(prompts):
            t0 = time.perf_counter()
            before_turns = sum(1 for r in tail.records if r.get("kind") == "turn.start")
            await send_json(ws, {
                "type": "input.text.append", "id": f"g{idx}", "ts": round(time.perf_counter() - t_conn, 3),
                "data": {"text": goal},
            })
            turn_start = None
            deadline = time.perf_counter() + args.task_timeout
            while time.perf_counter() < deadline:
                tail.poll()
                starts = [r for r in tail.records if r.get("kind") == "turn.start"]
                if len(starts) > before_turns:
                    turn_start = starts[-1]
                    break
                await asyncio.sleep(0.05)
            if turn_start is None:
                task_results.append({"goal": goal, "ok": False, "error": "no turn.start"})
                continue
            trace = turn_start.get("trace_id")
            try:
                end = await wait_tl(
                    tail,
                    lambda r: r.get("kind") == "turn.end" and r.get("trace_id") == trace,
                    args.task_timeout, f"turn.end({goal[:16]})",
                )
                task_results.append({
                    "goal": goal, "ok": True, "trace_id": trace,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "cancelled": bool(end.get("cancelled")),
                })
            except TimeoutError as exc:
                task_results.append({"goal": goal, "ok": False, "error": str(exc)})
            await asyncio.sleep(0.1)

        await asyncio.sleep(0.2)
        recv_task.cancel()
        try:
            await recv_task
        except (asyncio.CancelledError, Exception):
            pass
    tail.poll()
    return {"tasks": task_results, "events": events}


def run_barge_rounds(args: argparse.Namespace) -> list[dict[str, Any]]:
    rounds: list[dict[str, Any]] = []
    for i in range(max(0, args.barge_rounds)):
        goal = BARGE_GOALS[i % len(BARGE_GOALS)]
        out_json = Path(args.out).resolve().parent / f"perf_clean_baseline_barge_{i + 1}.json"
        cmd = [
            sys.executable, str(ROOT / "scripts" / "e2e_barge_in.py"),
            "--url", args.url, "--timeline", str(args.timeline),
            "--scenario", "decode", "--goal", goal,
            "--out", str(out_json),
        ]
        print(f"[clean-baseline] barge round {i + 1}: {goal[:36]}...", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        tail = proc.stdout.strip().splitlines()[-3:] if proc.stdout else []
        print(f"[clean-baseline] barge round {i + 1} rc={proc.returncode} {tail}", flush=True)
        rounds.append({"round": i + 1, "rc": proc.returncode, "out": str(out_json)})
    return rounds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8790/v1/session")
    ap.add_argument("--timeline", default=str(DEFAULT_TIMELINE))
    ap.add_argument("--baseline", default="")
    ap.add_argument("--click-tasks", type=int, default=4)
    ap.add_argument("--overlay-tasks", type=int, default=2)
    ap.add_argument("--task-timeout", type=float, default=45.0)
    ap.add_argument("--barge-rounds", type=int, default=0)
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--out", default=str(ROOT.parent / "reports" / "perf_clean_baseline_result.json"))
    args = ap.parse_args()

    timeline = Path(args.timeline)
    if not timeline.exists():
        print(f"[clean-baseline] timeline not found yet: {timeline} (will be created by workload)")
    baseline_path = Path(args.baseline) if args.baseline else default_baseline_path(timeline)

    barge = run_barge_rounds(args) if args.barge_rounds > 0 else []
    text_res = asyncio.run(run_text_workload(args))

    # Allow telemetry writer thread to flush fully before computing metrics
    time.sleep(1.0)
    report = run_regression_check(
        timeline_path_arg=timeline,
        baseline_path=baseline_path,
        use_baseline=False,
        window=200,
        write_baseline_path=baseline_path if args.write_baseline else None,
    )
    print(format_regression_report(report))
    out = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "barge_rounds": barge,
        "text": text_res,
        "metrics": report.get("metrics"),
        "samples": report.get("samples"),
        "events_considered": report.get("events_considered"),
        "baseline_written": report.get("baseline_written"),
        "baseline_path": str(baseline_path),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[clean-baseline] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
