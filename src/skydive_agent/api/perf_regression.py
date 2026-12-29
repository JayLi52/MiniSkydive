"""P2 automatic performance regression detection (goal.md P2 / 可观测).

Compares the recent performance window from the JSONL timeline against absolute goal-aligned
thresholds and (optionally) a saved baseline (`regression_baseline.json` next to timeline.jsonl).
Pure read-only aggregation, used by `GET /v1/perf/regressions` and
`scripts/perf_regression_check.py` (CLI, exit code 2 when regressions are found).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

from .. import telemetry as perf
from .perf_dashboard import _num, _percentile, load_events, timeline_path

DEFAULT_THRESHOLDS: dict[str, float] = {
    "fast_ttft_p50_ms": 800.0,       # goal §九: LLM TTFT <= 800ms
    "fast_ttft_p95_ms": 2500.0,
    "fast_total_p50_ms": 5000.0,
    "reflect_light_p50_ms": 1000.0,
    "reflect_light_p95_ms": 3500.0,
    "reflect_full_p50_ms": 5000.0,
    "kv_zero_reuse_rate": 0.10,      # goal §九: KV 零复用率 < 10%
    "cancel_ack_p50_ms": 250.0,      # goal §九: 开口→引擎停止 <= 250ms
    "cancel_done_p95_ms": 500.0,
    "error_rate": 0.05,
    "image_upload_ratio": 0.10,      # upload_bytes / data_url_bytes (first uploads included)
    "fallback_rate": 0.25,
}

MIN_SAMPLES: dict[str, int] = {
    "fast_ttft_p50_ms": 5,
    "fast_ttft_p95_ms": 5,
    "fast_total_p50_ms": 5,
    "reflect_light_p50_ms": 3,
    "reflect_light_p95_ms": 3,
    "reflect_full_p50_ms": 2,
    "kv_zero_reuse_rate": 5,
    "cancel_ack_p50_ms": 3,
    "cancel_done_p95_ms": 3,
    "error_rate": 5,
    "image_upload_ratio": 2,
    "fallback_rate": 5,
}


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den > 0 else None


def _window_events(events: list[dict[str, Any]], window: int) -> list[dict[str, Any]]:
    if not events:
        return []
    ends_idx = [i for i, e in enumerate(events) if e.get("kind") == "llm.request.end"]
    if not ends_idx:
        return events[-window:] if window and window > 0 else events
    start_idx = ends_idx[-window] if window and 0 < window < len(ends_idx) else ends_idx[0]
    cutoff = float(events[start_idx].get("mono") or 0.0)
    return [e for e in events if float(e.get("mono") or 0.0) >= cutoff]


def compute_metrics(events: list[dict[str, Any]], *, window: int = 200, runtime_only: bool = True) -> dict[str, Any]:
    """Aggregate regression-relevant metrics over the last `window` LLM requests.

    runtime_only=True ignores untraced events (benchmark/eval scripts without trace/session ctx)
    so out-of-band probes do not distort production regression detection.
    """
    if runtime_only:
        events = [e for e in events if e.get("trace_id") or e.get("session_id")]
    evs = _window_events(events, window)
    llm_ends = [e for e in evs if e.get("kind") == "llm.request.end"]
    fast = [e for e in llm_ends if e.get("call") == "fast"]
    fast_ok = [e for e in fast if e.get("status") == "ok"]
    fast_ttft = [v for e in fast_ok if (v := _num(e.get("ttft_ms"))) is not None]
    fast_total = [v for e in fast_ok if (v := _num(e.get("total_ms"))) is not None]
    fast_kv = [e for e in fast if e.get("status") != "error" and (_num(e.get("prompt_tokens")) or 0) > 0]
    # Cold session-start sync requests (new WS session/stateful sync) necessarily have zero cache reuse;
    # the goal metric tracks steady-state prefix reuse, so exclude `session_op == "sync"` when possible.
    fast_kv_warm = [e for e in fast_kv if e.get("session_op") != "sync"]
    if not fast_kv_warm:
        fast_kv_warm = fast_kv
    sync_kv = sum(1 for e in fast_kv if e.get("session_op") == "sync")

    reflect_ends = [e for e in evs if e.get("kind") == "reflect.end"]
    r_light = [v for e in reflect_ends if (e.get("reflect_mode") or "lightweight") == "lightweight"
               and (v := _num(e.get("elapsed_ms"))) is not None]
    r_full = [v for e in reflect_ends if e.get("reflect_mode") == "full"
              and (v := _num(e.get("elapsed_ms"))) is not None]

    cancel_acks = [v for e in evs if e.get("kind") == "llm.cancel.ack" and (v := _num(e.get("ack_ms"))) is not None]
    cancel_dones = [v for e in evs if e.get("kind") == "llm.cancel.done" and (v := _num(e.get("done_ms"))) is not None]
    cancel_done_events = [e for e in evs if e.get("kind") == "llm.cancel.done"]
    engine_stopped = sum(1 for e in cancel_done_events if e.get("engine_stopped") is True)

    img_events = [e for e in evs if e.get("kind") == "image.transfer"]
    upload_bytes = int(sum(_num(e.get("upload_bytes")) or 0 for e in img_events))
    data_url_bytes = int(sum(_num(e.get("data_url_bytes")) or 0 for e in img_events))
    image_ratio = round(upload_bytes / data_url_bytes, 4) if data_url_bytes > 0 else None

    errors = sum(1 for e in llm_ends if e.get("status") == "error")
    fallback_count = sum(1 for e in evs if e.get("kind") == "llm.fallback")
    start_count = sum(1 for e in evs if e.get("kind") == "llm.request.start")
    zero_reuse = sum(1 for e in fast_kv_warm if (_num(e.get("cached_tokens")) or 0) == 0)
    zero_reuse_all = sum(1 for e in fast_kv if (_num(e.get("cached_tokens")) or 0) == 0)

    metrics: dict[str, Any] = {
        "fast_ttft_p50_ms": _percentile(fast_ttft, 0.50) if fast_ttft else None,
        "fast_ttft_p95_ms": _percentile(fast_ttft, 0.95) if fast_ttft else None,
        "fast_total_p50_ms": _percentile(fast_total, 0.50) if fast_total else None,
        "fast_total_p95_ms": _percentile(fast_total, 0.95) if fast_total else None,
        "reflect_light_p50_ms": _percentile(r_light, 0.50) if r_light else None,
        "reflect_light_p95_ms": _percentile(r_light, 0.95) if r_light else None,
        "reflect_full_p50_ms": _percentile(r_full, 0.50) if r_full else None,
        "kv_zero_reuse_rate": _rate(zero_reuse, len(fast_kv_warm)),
        "kv_zero_reuse_rate_all": _rate(zero_reuse_all, len(fast_kv)),
        "kv_sync_requests": sync_kv,
        "cancel_ack_p50_ms": _percentile(cancel_acks, 0.50) if cancel_acks else None,
        "cancel_done_p95_ms": _percentile(cancel_dones, 0.95) if cancel_dones else None,
        "engine_stopped_rate": _rate(engine_stopped, len(cancel_done_events)),
        "error_rate": _rate(errors, len(llm_ends)),
        "image_upload_ratio": image_ratio,
        "fallback_rate": _rate(fallback_count, start_count) if start_count else _rate(fallback_count, max(1, len(llm_ends))),
    }
    samples = {
        "fast_ok": len(fast_ok),
        "fast_kv": len(fast_kv),
        "fast_kv_warm": len(fast_kv_warm),
        "reflect_light": len(r_light),
        "reflect_full": len(r_full),
        "cancel_ack": len(cancel_acks),
        "cancel_done": len(cancel_dones),
        "llm_end": len(llm_ends),
        "image_transfer": len(img_events),
        "request_start": start_count,
    }
    return {
        "metrics": metrics,
        "samples": samples,
        "events_considered": len(evs),
        "window": window,
        "runtime_only": runtime_only,
        "timeline_path": None,
    }


def _baseline_metrics(baseline: Any) -> dict[str, Any]:
    if not isinstance(baseline, dict):
        return {}
    m = baseline.get("metrics") if isinstance(baseline.get("metrics"), dict) else baseline
    return {k: _num(v) for k, v in m.items() if _num(v) is not None}


def evaluate_regressions(
    events: list[dict[str, Any]],
    *,
    window: int = 200,
    thresholds: dict[str, float] | None = None,
    baseline: dict[str, Any] | None = None,
    ratio: float = 1.30,
    runtime_only: bool = True,
) -> dict[str, Any]:
    agg = compute_metrics(events, window=window, runtime_only=runtime_only)
    m = agg["metrics"]
    samples = agg["samples"]
    thr = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        thr.update({k: float(v) for k, v in thresholds.items() if isinstance(v, (int, float))})
    base = _baseline_metrics(baseline) if baseline is not None else {}
    regressions: list[dict[str, Any]] = []
    for metric, limit in thr.items():
        val = _num(m.get(metric))
        if val is None:
            continue
        n = samples.get({
            "fast_ttft_p50_ms": "fast_ok", "fast_ttft_p95_ms": "fast_ok", "fast_total_p50_ms": "fast_ok",
            "reflect_light_p50_ms": "reflect_light", "reflect_light_p95_ms": "reflect_light",
            "reflect_full_p50_ms": "reflect_full", "kv_zero_reuse_rate": "fast_kv_warm",
            "cancel_ack_p50_ms": "cancel_ack", "cancel_done_p95_ms": "cancel_done",
            "error_rate": "llm_end", "image_upload_ratio": "image_transfer", "fallback_rate": "request_start",
        }.get(metric, "llm_end"), 0)
        if n < MIN_SAMPLES.get(metric, 1):
            continue
        base_val = _num(base.get(metric))
        delta_pct = round((val - base_val) / base_val * 100.0, 1) if base_val not in (None, 0) else None
        if val > limit:
            sev = "high" if val > limit * 1.25 else "medium"
            regressions.append({
                "metric": metric, "severity": sev, "actual": val, "threshold": limit,
                "baseline": base_val, "delta_pct": delta_pct, "n": n,
                "message": f"{metric}={val} exceeds threshold {limit}"
                           + (f" (baseline {base_val}, {delta_pct:+.1f}%)" if delta_pct is not None else ""),
            })
        elif base_val not in (None, 0) and val > base_val * ratio:
            regressions.append({
                "metric": metric, "severity": "medium", "actual": val, "threshold": None,
                "baseline": base_val, "delta_pct": delta_pct, "n": n,
                "message": f"{metric}={val} regressed {delta_pct:+.1f}% vs baseline {base_val} (ratio>{ratio})",
            })
    status = "no_data" if not agg["events_considered"] else ("regressions" if regressions else "ok")
    return {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ok": len(regressions) == 0,
        "status": status,
        "window": window,
        "ratio": ratio,
        "events_considered": agg["events_considered"],
        "samples": samples,
        "metrics": m,
        "thresholds": thr,
        "baseline_used": bool(base),
        "baseline_metrics": base if base else None,
        "regressions": regressions,
        "notes": [] if base or not events else ["no baseline file found; only absolute thresholds checked (run --write-baseline)"],
    }


def default_baseline_path(path: str | Path | None = None) -> Path:
    tp = timeline_path(path)
    return tp.parent / "regression_baseline.json"


def load_baseline(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def write_baseline(metrics_report: dict[str, Any], path: str | Path) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics_report.get("metrics", {}),
        "samples": metrics_report.get("samples", {}),
        "window": metrics_report.get("window"),
    }
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(p)


def run_regression_check(
    *,
    events: list[dict[str, Any]] | None = None,
    timeline_path_arg: str | Path | None = None,
    baseline_path: str | Path | None = None,
    use_baseline: bool = True,
    window: int = 200,
    thresholds: dict[str, float] | None = None,
    ratio: float = 1.30,
    write_baseline_path: str | Path | None = None,
    runtime_only: bool = True,
) -> dict[str, Any]:
    if events is None:
        events, tp = load_events(timeline_path_arg)
    else:
        tp = str(timeline_path_arg) if timeline_path_arg is not None else str(timeline_path())
    baseline = None
    bpath = None if not use_baseline else (
        Path(baseline_path) if baseline_path is not None else default_baseline_path(tp)
    )
    if bpath is not None:
        baseline = load_baseline(bpath)
    report = evaluate_regressions(events, window=window, thresholds=thresholds, baseline=baseline,
                                  ratio=ratio, runtime_only=runtime_only)
    report["timeline_path"] = tp
    report["baseline_path"] = str(bpath) if (bpath is not None and baseline is not None) else None
    if write_baseline_path is not None:
        report["baseline_written"] = write_baseline(report, write_baseline_path)
    return report


def format_regression_report(report: dict[str, Any]) -> str:
    lines = [f"[perf-regression] {report.get('status')} ok={report.get('ok')} "
             f"window={report.get('window')} events={report.get('events_considered')} "
             f"runtime_only={'yes' if report.get('runtime_only', True) else 'no'} "
             f"baseline={'yes' if report.get('baseline_used') else 'no'}"]
    m = report.get("metrics") or {}
    lines.append(
        "  metrics: "
        f"fast_ttft_p50={m.get('fast_ttft_p50_ms')}ms fast_ttft_p95={m.get('fast_ttft_p95_ms')}ms "
        f"reflect_light_p50={m.get('reflect_light_p50_ms')}ms "
        f"kv_zero_reuse={m.get('kv_zero_reuse_rate')} cancel_done_p95={m.get('cancel_done_p95_ms')}ms "
        f"error_rate={m.get('error_rate')} img_upload_ratio={m.get('image_upload_ratio')} "
        f"fallback_rate={m.get('fallback_rate')}"
    )
    for r in report.get("regressions") or []:
        lines.append(f"  [{r['severity']}] {r['message']} (n={r['n']})")
    for n in report.get("notes") or []:
        lines.append(f"  note: {n}")
    if report.get("baseline_written"):
        lines.append(f"  baseline written: {report['baseline_written']}")
    return "\n".join(lines)


def regression_interval_s() -> float:
    try:
        return float(os.environ.get("SKYDIVE_PERF_REGRESSION_INTERVAL_S", "300"))
    except ValueError:
        return 300.0


async def regression_monitor_loop(stop: asyncio.Event | None = None) -> None:
    """Periodic in-process regression scan (default 300s, env SKYDIVE_PERF_REGRESSION_INTERVAL_S, 0 disables).

    Emits `perf.regression` only when the regression signature changes (deduped), so repeated
    scans do not flood the timeline or logs.
    """
    interval = regression_interval_s()
    if interval <= 0:
        return
    last_sig: tuple[str, ...] | None = None
    while True:
        try:
            if stop is not None:
                await asyncio.wait_for(stop.wait(), timeout=interval)
                return
            await asyncio.sleep(interval)
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            raise
        try:
            report = await asyncio.to_thread(run_regression_check, window=200)
        except Exception:  # noqa: BLE001
            continue
        regs = report.get("regressions") or []
        if not regs:
            last_sig = None
            continue
        sig = tuple(sorted(f"{r.get('metric')}:{r.get('severity')}" for r in regs))
        if sig == last_sig:
            continue
        last_sig = sig
        perf.perf_event(
            "perf.regression", count=len(regs),
            high=sum(1 for r in regs if r.get("severity") == "high"),
            metrics=[r.get("metric") for r in regs],
        )
        print(format_regression_report(report).replace("[perf-regression]", "[PERF REGRESSION]"), flush=True)
