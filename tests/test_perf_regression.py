"""Tests for P2 automatic performance regression detection."""
from __future__ import annotations

import json

from starlette.testclient import TestClient

from skydive_agent import telemetry as perf
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.perf_regression import (
    compute_metrics,
    evaluate_regressions,
    format_regression_report,
    run_regression_check,
    write_baseline,
)
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig
from skydive_agent.context.history_store import HistoryStore


def _events(
    *,
    n_fast: int = 10,
    ttft: float = 300.0,
    total: float = 800.0,
    cached: int = 4500,
    prompt: int = 5000,
    reflect_light: float = 400.0,
    reflect_full: float | None = None,
    ack: float = 50.0,
    done: float = 100.0,
    errors: int = 0,
    upload_bytes: int = 5000,
    data_url_bytes: int = 250000,
    fallback: int = 0,
) -> list[dict]:
    evs: list[dict] = []
    t = 1000.0

    def add(kind: str, **kw):
        nonlocal t
        t += 0.1
        evs.append({"mono": t, "kind": kind, "trace_id": "tr_reg", "session_id": "s_reg", **kw})

    for i in range(n_fast):
        add("llm.request.start", request_id=f"f{i}", call="fast", transport="ws_session")
        add("llm.request.end", request_id=f"f{i}", call="fast", transport="ws_session",
            status="error" if i < errors else "ok", ttft_ms=ttft, total_ms=total,
            prompt_tokens=prompt, cached_tokens=cached, completion_tokens=10)
        add("reflect.end", step=i + 1, reflect_mode="lightweight", elapsed_ms=reflect_light)
        add("llm.cancel.ack", request_id=f"c{i}", ack_ms=ack, found=True)
        add("llm.cancel.done", request_id=f"c{i}", done_ms=done, cancelled=True, engine_stopped=True)
        add("image.transfer", transport="ws", upload_bytes=upload_bytes, data_url_bytes=data_url_bytes,
            images=1, images_sent=0, images_cached=1)
    if reflect_full is not None:
        for i in range(3):
            add("reflect.end", step=i + 1, reflect_mode="full", elapsed_ms=reflect_full)
    for i in range(fallback):
        add("llm.fallback", call="fast", from_transport="ws_session", reason="down")
    return evs


def test_good_window_has_no_regressions():
    evs = _events(cached=4500)
    rep = evaluate_regressions(evs, window=200)
    assert rep["ok"] is True and rep["status"] == "ok"
    m = rep["metrics"]
    assert m["fast_ttft_p50_ms"] == 300.0
    assert m["reflect_light_p50_ms"] == 400.0
    assert m["cancel_done_p95_ms"] == 100.0
    assert m["engine_stopped_rate"] == 1.0
    assert m["error_rate"] == 0.0
    assert m["kv_zero_reuse_rate"] is not None
    assert rep["regressions"] == []


def test_degraded_metrics_are_flagged():
    evs = _events(ttft=1200.0, total=6000.0, cached=0, reflect_light=2000.0,
                  ack=400.0, done=900.0, errors=3, upload_bytes=120000, fallback=4)
    rep = evaluate_regressions(evs, window=200)
    assert rep["ok"] is False and rep["status"] == "regressions"
    by_metric = {r["metric"]: r for r in rep["regressions"]}
    assert "fast_ttft_p50_ms" in by_metric and by_metric["fast_ttft_p50_ms"]["severity"] == "high"
    assert "kv_zero_reuse_rate" in by_metric and by_metric["kv_zero_reuse_rate"]["actual"] == 1.0
    assert "reflect_light_p50_ms" in by_metric
    assert "cancel_ack_p50_ms" in by_metric and "cancel_done_p95_ms" in by_metric
    assert "error_rate" in by_metric and by_metric["error_rate"]["actual"] == 0.3
    assert "image_upload_ratio" in by_metric
    assert "fallback_rate" in by_metric


def test_baseline_relative_regression_and_roundtrip(tmp_path):
    good = _events(ttft=300.0, cached=4500)
    bp = tmp_path / "regression_baseline.json"
    write_baseline(compute_metrics(good), bp)
    assert bp.is_file()
    # 500ms is below the 800ms absolute threshold but 66.7% above the 300ms baseline -> medium regression
    worse = _events(ttft=500.0, cached=4500)
    rep = run_regression_check(events=worse, baseline_path=bp, window=200)
    assert rep["baseline_used"] is True and rep["ok"] is False
    rel = [r for r in rep["regressions"] if r["metric"] == "fast_ttft_p50_ms"]
    assert rel and rel[0]["severity"] == "medium" and rel[0]["baseline"] == 300.0
    assert rel[0]["delta_pct"] == 66.7
    # same window vs its own baseline -> ok
    ok_rep = run_regression_check(events=good, baseline_path=bp, window=200)
    assert ok_rep["ok"] is True


def test_cli_check_timeline_file_and_write_baseline(tmp_path):
    timeline = tmp_path / "timeline.jsonl"
    baseline = tmp_path / "regression_baseline.json"
    timeline.write_text("\n".join(json.dumps(e) for e in _events()) + "\n", encoding="utf-8")
    rep1 = run_regression_check(timeline_path_arg=timeline, baseline_path=baseline,
                               window=200, write_baseline_path=baseline)
    assert rep1["ok"] is True and rep1["baseline_used"] is False and rep1["baseline_written"] == str(baseline)
    rep2 = run_regression_check(timeline_path_arg=timeline, baseline_path=baseline, window=200)
    assert rep2["ok"] is True and rep2["baseline_used"] is True
    timeline.write_text("\n".join(json.dumps(e) for e in _events(ttft=1500.0, cached=0, done=900.0)) + "\n",
                        encoding="utf-8")
    rep3 = run_regression_check(timeline_path_arg=timeline, baseline_path=baseline, window=200)
    assert rep3["ok"] is False and rep3["regressions"]
    text = format_regression_report(rep3)
    assert "fast_ttft_p50_ms" in text and "[high]" in text
    # absolute-only check when baseline disabled
    rep4 = run_regression_check(timeline_path_arg=timeline, baseline_path=baseline, window=200, use_baseline=False)
    assert rep4["baseline_used"] is False and rep4["ok"] is False


def test_regressions_endpoint(tmp_path):
    timeline = tmp_path / "timeline.jsonl"
    timeline.write_text("\n".join(json.dumps(e) for e in _events(ttft=1400.0, cached=0)) + "\n", encoding="utf-8")
    logger = perf.PerfLogger(path=timeline, enabled=False)
    prev = perf._logger
    perf.set_logger(logger)
    try:
        cfg = AppConfig()
        cfg.vad.backend = "energy"
        cfg.context.persistent_desktop_memory = False
        cfg.context.restore_recent_memory = False
        cfg.context.runs_dir = str(tmp_path / "runs")
        rt = SkyDiveRuntime(cfg, llm=object(), asr=MockASR(),
                            history=HistoryStore(tmp_path, session_id="reg-test"))
        app = create_app(runtime=rt)
        with TestClient(app) as client:
            resp = client.get("/v1/perf/regressions?window=200&baseline=0")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "regressions" and data["ok"] is False
            assert any(r["metric"] == "fast_ttft_p50_ms" for r in data["regressions"])
            assert data["samples"]["fast_ok"] == 10
    finally:
        perf.set_logger(prev)


def test_untraced_benchmark_events_are_ignored_by_default():
    evs = _events()
    evs.append({"mono": 9999.0, "kind": "llm.request.end", "call": "fast", "status": "ok",
                "ttft_ms": 9999.0, "total_ms": 9999.0, "prompt_tokens": 100, "cached_tokens": 0})
    rep = evaluate_regressions(evs, window=200)
    assert rep["samples"]["fast_ok"] == 10 and rep["metrics"]["fast_ttft_p50_ms"] == 300.0
    rep2 = evaluate_regressions(evs, window=200, runtime_only=False)
    assert rep2["samples"]["fast_ok"] == 11


def test_monitor_loop_logs_regression_event_dedup(tmp_path, monkeypatch):
    import asyncio

    from skydive_agent.api import perf_regression as mod

    timeline = tmp_path / "timeline.jsonl"
    timeline.write_text("\n".join(json.dumps(e) for e in _events(ttft=1400.0, cached=0)) + "\n", encoding="utf-8")
    logger = perf.PerfLogger(path=timeline, enabled=False)
    prev = perf._logger
    perf.set_logger(logger)
    monkeypatch.setenv("SKYDIVE_PERF_REGRESSION_INTERVAL_S", "0.02")
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(perf, "perf_event", lambda kind, **kw: events.append((kind, kw)))
    try:
        async def run():
            stop = asyncio.Event()
            task = asyncio.create_task(mod.regression_monitor_loop(stop))
            await asyncio.sleep(0.09)
            stop.set()
            await asyncio.wait_for(task, 1.0)

        asyncio.run(run())
    finally:
        perf.set_logger(prev)
    reg_events = [e for e in events if e[0] == "perf.regression"]
    assert len(reg_events) == 1 and reg_events[0][1]["count"] >= 1


def test_kv_zero_reuse_excludes_cold_session_sync_requests():
    evs = []
    t = 1000.0

    def add(**kw):
        nonlocal t
        t += 0.1
        evs.append({"mono": t, "kind": "llm.request.end", "trace_id": "tr", "session_id": "s",
                    "call": "fast", "status": "ok", "prompt_tokens": 1000,
                    "ttft_ms": 300.0, "total_ms": 500.0, **kw})

    for _ in range(8):
        add(cached_tokens=900, session_op="append")
    for _ in range(2):
        add(cached_tokens=0, session_op="sync")
    add(cached_tokens=0, session_op="append")
    rep = compute_metrics(evs, window=200)
    assert rep["metrics"]["kv_zero_reuse_rate"] == round(1 / 9, 4)
    assert rep["metrics"]["kv_zero_reuse_rate_all"] == round(3 / 11, 4)
    assert rep["metrics"]["kv_sync_requests"] == 2
    assert rep["samples"]["fast_kv"] == 11 and rep["samples"]["fast_kv_warm"] == 9
    # Events from older timelines without session_op behave exactly as before
    for e in evs:
        e.pop("session_op", None)
    rep2 = compute_metrics(evs, window=200)
    assert rep2["metrics"]["kv_zero_reuse_rate"] == round(3 / 11, 4)
    assert rep2["samples"]["fast_kv_warm"] == 11
