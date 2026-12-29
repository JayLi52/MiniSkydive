#!/usr/bin/env python3
"""A/B benchmark for the asynchronous trajectory recorder (monitoring overhead must be ~zero).

Three measurements:
  1. record() call latency (enabled vs disabled), p50/p95/p99 over N calls.
  2. asyncio event-loop tick lag while another thread records a burst (enabled vs disabled).
  3. End-to-end synthetic runtime turn A/B: `agent.trajectory_enabled=True` vs `False` with a
     zero-latency fake LLM, comparing mean turn duration and per-step record counts.

Writes reports/trajectory_ab_result.json.
"""
from __future__ import annotations

import asyncio
import json
import statistics
import sys
import tempfile
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402

from skydive_agent.actions.executor import DryRunExecutor  # noqa: E402
from skydive_agent.agent.runtime import SkyDiveRuntime  # noqa: E402
from skydive_agent.audio.asr import MockASR  # noqa: E402
from skydive_agent.config import AppConfig  # noqa: E402
from skydive_agent.llm.client import LLMCallResult  # noqa: E402
from skydive_agent.trajectory import TrajectoryRecorder  # noqa: E402
from skydive_agent.types import ScreenFrame  # noqa: E402


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(p * (len(s) - 1))))
    return round(s[idx], 3)


def bench_record_latency(tmp: Path, n: int = 5000) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, enabled in (("disabled", False), ("enabled", True)):
        rec = TrajectoryRecorder(tmp / f"lat_{label}.jsonl", enabled=enabled)
        payload = {"step": 1, "actions": [{"raw": "click 100 200", "verb": "click", "effect": "visible_change"}]}
        lat: list[float] = []
        t_all = time.perf_counter()
        for i in range(n):
            t0 = time.perf_counter_ns()
            rec.record("step.actions", **payload)
            lat.append((time.perf_counter_ns() - t0) / 1000.0)
        total_ms = (time.perf_counter() - t_all) * 1000.0
        rec.flush(timeout=5.0)
        rec.close(timeout=2.0)
        out[label] = {
            "n": n,
            "total_ms": round(total_ms, 2),
            "mean_us": round(sum(lat) / n, 3),
            "p50_us": _pct(lat, 0.50),
            "p95_us": _pct(lat, 0.95),
            "p99_us": _pct(lat, 0.99),
            "written": rec.written if enabled else 0,
        }
    out["enabled_overhead_us_per_call"] = round(
        out["enabled"]["mean_us"] - out["disabled"]["mean_us"], 3
    )
    return out


def bench_event_loop_lag(tmp: Path, n: int = 4000) -> dict[str, Any]:
    """Record a burst from a worker thread while an asyncio ticker measures scheduling lag."""
    out: dict[str, Any] = {}

    async def run_once(enabled: bool) -> tuple[float, float]:
        rec = TrajectoryRecorder(tmp / f"lag_{'on' if enabled else 'off'}.jsonl", enabled=enabled)
        lags: list[float] = []
        stop = threading.Event()

        def writer() -> None:
            for i in range(n):
                rec.record("step.actions", step=i, actions=[{"raw": f"click {i} 1", "effect": "visible_change"}])
            stop.set()

        th = threading.Thread(target=writer, daemon=True)
        tick = 0.002
        th.start()
        t_prev = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(tick)
            now = time.perf_counter()
            lags.append(max(0.0, (now - t_prev - tick) * 1000.0))
            t_prev = now
        th.join(timeout=5.0)
        rec.flush(timeout=5.0)
        rec.close(timeout=2.0)
        return (statistics.mean(lags) if lags else 0.0, max(lags) if lags else 0.0)

    for label, enabled in (("disabled", False), ("enabled", True)):
        mean_lag, max_lag = asyncio.run(run_once(enabled))
        out[label] = {"mean_lag_ms": round(mean_lag, 3), "max_lag_ms": round(max_lag, 3), "records": n}
    return out


def _jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 180), (30, 60, 90)).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


class _FakeLLM:
    """Fast no-op GUI steps so the runtime loop runs deterministically in milliseconds."""

    def __init__(self, steps: int):
        self.steps = steps
        self.last_usage = {"prompt_tokens": 20, "completion_tokens": 4}
        self.last_ttft_ms = 0.5

    async def stream_fast_action(self, messages):
        yield "".join(f'click {100 + 20 * i} {200 + 10 * i}\n' for i in range(self.steps))

    async def reflect_lightweight(self, messages):
        return LLMCallResult(
            content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
            elapsed_ms=0.5,
            usage={"prompt_tokens": 10, "completion_tokens": 2},
        )

    async def reflect_low_thinking(self, messages):
        return LLMCallResult(
            content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
            elapsed_ms=1.0,
            usage={"prompt_tokens": 10, "completion_tokens": 2},
        )

    async def aclose(self):
        return None


def bench_runtime_ab(tmp: Path, runs: int = 6, steps: int = 6) -> dict[str, Any]:
    from skydive_agent.actions import ax_probe

    # Make AX probe deterministic & fast (we measure recorder overhead, not AX latency).
    orig = ax_probe.focus_snapshot
    ax_probe.focus_snapshot = lambda: {"ok": False, "error": "ab_stub", "elapsed_ms": 0.0}
    out: dict[str, Any] = {}
    jpg = _jpeg()
    try:
        for label, enabled in (("disabled", False), ("enabled", True)):
            durs: list[float] = []
            for i in range(runs):
                cfg = AppConfig()
                cfg.context.runs_dir = str(tmp / f"rt_{label}_{i}")
                cfg.agent.dry_run = True
                cfg.agent.auto_capture_screen = False
                cfg.agent.early_action_on_partial = False
                cfg.agent.reflect_mode = "always"
                cfg.agent.reflect_fast_accept = False
                cfg.agent.fast_burst_max_steps = steps + 2
                cfg.agent.trajectory_enabled = enabled
                cfg.agent.effect_ax_probe = False

                def provider(seq: int) -> ScreenFrame:
                    return ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=time.time())

                async def run_turn() -> float:
                    rt = SkyDiveRuntime(cfg, llm=_FakeLLM(steps), asr=MockASR(),
                                        executor=DryRunExecutor(), frame_provider=provider)
                    rt.update_frame(jpg, 320, 180, label="screen")
                    t0 = time.perf_counter()
                    await rt.submit_text("ab test task", source="text", wait=True)
                    dur = (time.perf_counter() - t0) * 1000.0
                    await rt.aclose()
                    return dur

                durs.append(asyncio.run(run_turn()))
            out[label] = {
                "runs": runs,
                "steps_per_turn": steps,
                "mean_turn_ms": round(statistics.mean(durs), 2),
                "median_turn_ms": round(statistics.median(durs), 2),
                "min_turn_ms": round(min(durs), 2),
                "max_turn_ms": round(max(durs), 2),
                "samples_ms": [round(d, 2) for d in durs],
            }
        out["enabled_overhead_ms_per_turn"] = round(
            out["enabled"]["mean_turn_ms"] - out["disabled"]["mean_turn_ms"], 2
        )
    finally:
        ax_probe.focus_snapshot = orig
    return out


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="skydive_traj_ab_") as td:
        tmp = Path(td)
        result = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "record_latency": bench_record_latency(tmp),
            "event_loop_lag": bench_event_loop_lag(tmp),
            "runtime_ab": bench_runtime_ab(tmp),
        }
    out_path = ROOT / "reports" / "trajectory_ab_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[traj-ab] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
