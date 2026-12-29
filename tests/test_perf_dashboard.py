"""Tests for P1-6 on-demand performance diagnostics (`/perf`, `/v1/perf/summary`)."""
from __future__ import annotations

import json

from starlette.testclient import TestClient

from skydive_agent import telemetry as perf
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.perf_dashboard import build_perf_summary
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig
from skydive_agent.context.history_store import HistoryStore


def _sample_events() -> list[dict]:
    t = 1000.0
    T = "tr_demo"
    return [
        {"mono": t + 0.00, "kind": "vad.speech_start", "trace_id": "tr_vad", "session_id": "s1"},
        {"mono": t + 0.30, "kind": "asr.final", "trace_id": "tr_vad", "elapsed_ms": 220.0, "stream": True},
        {"mono": t + 0.31, "kind": "vad.speech_end", "trace_id": "tr_vad", "duration_ms": 1500.0},
        {"mono": t + 0.50, "kind": "turn.start", "trace_id": T, "turn_id": "turn1", "source": "voice", "goal_chars": 15},
        {"mono": t + 0.51, "kind": "prompt.assembled", "trace_id": T, "assemble_ms": 1.5, "step_images": 1},
        {"mono": t + 0.52, "kind": "image.transfer", "trace_id": T, "transport": "ws", "images": 1, "images_sent": 1, "images_cached": 0, "upload_bytes": 190000, "data_url_bytes": 250000, "inline_bytes_saved": 60000, "encode_ms": 0.1},
        {"mono": t + 0.53, "kind": "llm.request.start", "trace_id": T, "request_id": "r1", "call": "fast", "transport": "ws", "payload_bytes": 16000, "images": 1, "images_sent": 1, "images_cached": 0, "upload_bytes": 190000},
        {"mono": t + 0.60, "kind": "llm.first_token", "trace_id": T, "request_id": "r1", "call": "fast", "ttft_ms": 90.0},
        {"mono": t + 0.75, "kind": "barge_in.pause", "trace_id": "tr_vad", "target_trace_id": T, "reason": "vad_speech_start", "cancelled_requests": 1, "cancel_send_ms": 1.2},
        {"mono": t + 0.76, "kind": "llm.cancel.sent", "trace_id": T, "request_id": "r1", "transport": "ws"},
        {"mono": t + 0.82, "kind": "llm.cancel.ack", "trace_id": T, "request_id": "r1", "transport": "ws", "ack_ms": 60.0, "found": True},
        {"mono": t + 0.86, "kind": "llm.cancel.done", "trace_id": T, "request_id": "r1", "transport": "ws", "done_ms": 100.0, "cancelled": True, "engine_stopped": True, "finish": "cancel"},
        {"mono": t + 0.87, "kind": "llm.request.end", "trace_id": T, "request_id": "r1", "call": "fast", "status": "cancelled", "total_ms": 340.0, "ttft_ms": 90.0, "prompt_tokens": 5000, "cached_tokens": 0, "completion_tokens": 0},
        {"mono": t + 2.50, "kind": "image.transfer", "trace_id": T, "transport": "ws", "images": 1, "images_sent": 0, "images_cached": 1, "upload_bytes": 0, "data_url_bytes": 250000, "inline_bytes_saved": 249000, "encode_ms": 0.05},
        {"mono": t + 2.51, "kind": "llm.request.start", "trace_id": T, "request_id": "r2", "call": "fast", "transport": "ws", "payload_bytes": 16000, "images": 1, "images_sent": 0, "images_cached": 1, "upload_bytes": 0},
        {"mono": t + 2.70, "kind": "llm.first_token", "trace_id": T, "request_id": "r2", "call": "fast", "ttft_ms": 190.0},
        {"mono": t + 7.00, "kind": "llm.request.end", "trace_id": T, "request_id": "r2", "call": "fast", "status": "ok", "total_ms": 4490.0, "ttft_ms": 190.0, "prompt_tokens": 5000, "cached_tokens": 4995, "completion_tokens": 400, "vision_cache_hits": 10, "vision_cache_misses": 1},
        {"mono": t + 7.01, "kind": "action.first", "trace_id": T, "step": 1, "verb": "say", "latency_ms": 5000.0},
        {"mono": t + 7.02, "kind": "action.result", "trace_id": T, "step": 1, "verb": "say", "ok": True, "elapsed_ms": 1.0},
        {"mono": t + 7.03, "kind": "reflect.start", "trace_id": T, "step": 1, "reflect_mode": "lightweight", "images": 1},
        {"mono": t + 7.80, "kind": "reflect.end", "trace_id": T, "step": 1, "reflect_mode": "lightweight", "elapsed_ms": 770.0, "model_elapsed_ms": 750.0, "prompt_tokens": 6800, "cached_tokens": 5600, "completion_tokens": 30, "task_completed": True, "should_continue": False},
        {"mono": t + 7.81, "kind": "turn.end", "trace_id": T, "elapsed_ms": 7310.0, "cancelled": False},
        # an older slow full reflect request for P99/slow-request classification
        {"mono": t - 10.0, "kind": "llm.request.end", "trace_id": "tr_old", "request_id": "r0", "call": "reflect", "reflect_mode": "full", "status": "ok", "total_ms": 2021.6, "prompt_tokens": 6472, "cached_tokens": 0, "completion_tokens": 71, "vision_cache_hits": 8, "vision_cache_misses": 1},
        {"mono": t - 9.9, "kind": "reflect.end", "trace_id": "tr_old", "step": 1, "reflect_mode": "full", "elapsed_ms": 2021.6, "model_elapsed_ms": 2000.0, "prompt_tokens": 6472, "cached_tokens": 0, "completion_tokens": 71, "task_completed": True, "should_continue": False},
    ]


def test_build_perf_summary_aggregates_all_views():
    events = _sample_events()
    summary = build_perf_summary(events, limit=100)
    assert summary["events_read"] == len(events)
    llm = summary["llm"]
    assert llm["n"] == 3
    assert llm["total_ms"]["p50"] is not None and llm["total_ms"]["p99"] is not None
    assert llm["status_counts"].get("ok") == 2 and llm["status_counts"].get("cancelled") == 1
    fast = llm["by_call"]["fast"]
    assert fast["n"] == 2 and fast["kv_hit_pct"] == 50.0 and fast["zero_reuse_pct"] == 50.0
    refl = llm["by_call"]["reflect"]
    assert refl["n"] == 1 and refl["zero_reuse_pct"] == 100.0

    task = summary["last_task"]
    assert task["trace_id"] == "tr_demo"
    assert task["source"] == "voice"
    assert task["vad_start_to_asr_final_ms"] == 300.0
    assert task["fast_ttft_ms"] == 190.0 and task["fast_total_ms"] == 4490.0
    assert task["fast_cached_tokens"] == 4995 and task["fast_kv_hit_pct"] == 99.9
    assert task["reflect_mode"] == "lightweight" and task["reflect_elapsed_ms"] == 770.0
    assert task["barge_pause_count"] == 1 and task["cancel_engine_stops"] == [True]
    assert task["image_upload_bytes"] == 190000 and task["image_cached_refs"] == 1
    assert task["turn_total_ms"] == 7310.0

    wf = summary["waterfall"]
    assert wf and wf[0]["kind"] == "vad.speech_start"  # barge utterance included, sorted by mono
    rels = [w["rel_ms"] for w in wf]
    assert rels == sorted(rels) and any(w["kind"] == "barge_in.pause" for w in wf)

    img = summary["image_cache"]
    assert img["images_total"] == 2 and img["images_sent"] == 1 and img["images_cached"] == 1
    assert img["upload_bytes"] == 190000 and img["transport_hit_pct"] == 50.0
    vs = summary["vision_cache"]
    assert vs["hits_last"] == 10 and vs["misses_last"] == 1 and vs["hit_rate_delta_pct"] == 100.0

    intr = summary["interrupt"]
    assert intr["n"] == 1 and intr["engine_stopped_count"] == 1
    assert intr["ack_ms"]["p50"] == 60.0 and intr["done_ms"]["p50"] == 100.0
    assert summary["reflect"]["by_mode"]["lightweight"]["n"] == 1
    assert summary["reflect"]["by_mode"]["full"]["elapsed_ms"]["p50"] == 2021.6

    slow = summary["slow_requests"]
    assert slow[0]["request_id"] == "r2"
    assert any("KV 零复用" in r for s in slow if s["request_id"] == "r0" for r in s["reasons"])
    assert summary["estimates"]["speech_seconds"] == 1.5
    assert 0 < summary["estimates"]["asr_cost_cny_est"] < 0.01
    assert summary["diagnosis"]
    assert any("lightweight" not in d and ("图片" in d or "打断" in d or "most" in d or "最慢" in d or "最近" in d) for d in summary["diagnosis"])


def test_perf_endpoints(tmp_path):
    timeline = tmp_path / "timeline.jsonl"
    timeline.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in _sample_events()) + "\n", encoding="utf-8")
    logger = perf.PerfLogger(path=timeline, enabled=False)
    prev = perf._logger
    perf.set_logger(logger)
    try:
        cfg = AppConfig()
        cfg.vad.backend = "energy"
        cfg.context.persistent_desktop_memory = False
        cfg.context.restore_recent_memory = False
        cfg.context.runs_dir = str(tmp_path / "runs")
        rt = SkyDiveRuntime(
            cfg,
            llm=object(),  # type: ignore[arg-type]
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="perf-test"),
        )
        app = create_app(runtime=rt)
        with TestClient(app) as client:
            page = client.get("/perf")
            assert page.status_code == 200
            assert "MiniSkydive 性能诊断" in page.text and "/v1/perf/summary" in page.text
            resp = client.get("/v1/perf/summary?limit=50")
            assert resp.status_code == 200
            data = resp.json()
            assert data["limit"] == 50 and data["llm"]["n"] == 3
            assert data["last_task"]["trace_id"] == "tr_demo"
            assert data["image_cache"]["transport_hit_pct"] == 50.0
    finally:
        perf.set_logger(prev)


def test_build_perf_summary_p2_experience_and_routing_counts():
    base = _sample_events()
    extra = [
        {"mono": 1100.0, "kind": "intent.predict", "intent": "open_app", "confidence": 0.95},
        {"mono": 1101.0, "kind": "intent.predict", "intent": "open_pending", "confidence": 0.72},
        {"mono": 1102.0, "kind": "intent.predict", "intent": "blocked_destructive", "confidence": 1.0},
        {"mono": 1103.0, "kind": "speculative.start", "intent": "open_pending"},
        {"mono": 1104.0, "kind": "speculative.skip", "reason": "destructive_partial"},
        {"mono": 1105.0, "kind": "speculative.skip", "reason": "duplicate_partial"},
        {"mono": 1106.0, "kind": "speculative.end", "status": "early_acted"},
        {"mono": 1107.0, "kind": "speculative.end", "status": "early_noop"},
        {"mono": 1108.0, "kind": "llm.route.load", "ttft_ms": 2600.0, "threshold_ms": 2500.0},
        {"mono": 1109.0, "kind": "llm.route.recover"},
        {"mono": 1110.0, "kind": "llm.fallback", "direct": True, "reason": "primary_overloaded"},
        {"mono": 1111.0, "kind": "llm.fallback", "reason": "ConnectionRefusedError"},
        {"mono": 1112.0, "kind": "reflect.image_skipped", "diff_ratio": 0.0},
    ]
    summary = build_perf_summary(base + extra, limit=100)
    p2 = summary["p2"]
    assert p2["speculative"] == {
        "started": 1, "queued": 0, "skipped_destructive": 1,
        "deduped": 1, "acted": 1, "noop": 1,
    }
    assert p2["intent_counts"]["open_app"] == 1 and p2["intent_counts"]["blocked_destructive"] == 1
    assert p2["routing"] == {"load_switches": 1, "recoveries": 1, "fallbacks_direct": 1, "fallbacks_error": 1}
    assert p2["reflect_image_skipped"] == 1
    # Existing sample without P2 events still has zeroed p2 block and renders HTML hook
    plain = build_perf_summary(base, limit=100)
    assert plain["p2"]["speculative"]["started"] == 0 and plain["p2"]["routing"]["load_switches"] == 0
    from skydive_agent.api.perf_dashboard import PERF_HTML
    assert "P2 体验优化与动态路由" in PERF_HTML and "p2cards" in PERF_HTML
