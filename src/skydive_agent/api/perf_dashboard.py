"""On-demand performance diagnostics for MiniSkydive (goal.md Phase 1 / P1-6).

Reads the async JSONL timeline (`runs/perf/timeline.jsonl`) only when the user opens the
diagnostic page or calls `/v1/perf/summary`, so the hot path stays untouched. Aggregates:
  - last task waterfall (stage timings), last N request P50/P95/P99, stage shares
  - KV cache hit trend + zero-reuse slow-request diagnosis
  - image transport cache + vision feature cache + KV cache (separately)
  - interrupt latency (cancel send/ACK/engine_stopped confirmations)
  - reflect latency by mode, model call success/errors, token usage and estimated ASR cost
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from .. import telemetry as perf

ASR_CNY_PER_SECOND = 0.00033  # fun-asr-realtime list price (approx.)
_WS_MAX_BYTES = 64 * 1024 * 1024


def _percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return round(float(s[idx]), 1)


def _stat(vals: list[float]) -> dict[str, Any]:
    v = [float(x) for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool)]
    if not v:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "max": None, "mean": None}
    return {
        "n": len(v),
        "p50": _percentile(v, 0.50),
        "p95": _percentile(v, 0.95),
        "p99": _percentile(v, 0.99),
        "max": round(max(v), 1),
        "mean": round(sum(v) / len(v), 1),
    }


def _int(v: Any) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _num(v: Any) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return None


def timeline_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    return perf._get_logger().path


def load_events(path: str | Path | None = None, *, max_lines: int = 50000) -> tuple[list[dict[str, Any]], str]:
    p = timeline_path(path)
    if not p.exists():
        return [], str(p)
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            start = max(0, size - _WS_MAX_BYTES)
            f.seek(start)
            data = f.read()
    except OSError:
        return [], str(p)
    lines = data.splitlines()
    if start > 0 and lines:
        lines = lines[1:]
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    events: list[dict[str, Any]] = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        if isinstance(rec, dict):
            events.append(rec)
    events.sort(key=lambda r: float(r.get("mono") or 0.0))
    return events, str(p)


def _classify_slow(r: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    call = str(r.get("call") or "")
    prompt = _int(r.get("prompt_tokens"))
    cached = _int(r.get("cached_tokens"))
    completion = _int(r.get("completion_tokens"))
    ttft = _num(r.get("ttft_ms"))
    status = str(r.get("status") or "")
    if status == "error":
        reasons.append("error")
    elif status == "cancelled":
        reasons.append("cancelled")
    elif status == "retry":
        reasons.append("image cache retry")
    if prompt > 2000 and cached == 0:
        reasons.append("KV 零复用/全量 prefill")
    if ttft is not None and ttft >= 800:
        reasons.append(f"高 TTFT {ttft:.0f}ms")
    if completion >= 200:
        reasons.append(f"长输出 {completion} tokens")
    if call == "reflect":
        mode = r.get("reflect_mode") or ("lightweight" if r.get("lightweight") else "")
        reasons.append(f"reflect({mode or 'full'})")
    if not reasons:
        reasons.append("正常")
    return reasons


def _waterfall_fields(r: dict[str, Any], base_mono: float) -> dict[str, Any]:
    mono = float(r.get("mono") or 0.0)
    out: dict[str, Any] = {
        "mono": round(mono, 3),
        "rel_ms": round(max(0.0, (mono - base_mono) * 1000.0), 1),
        "kind": r.get("kind"),
    }
    for k in (
        "call", "status", "reflect_mode", "context", "reason", "verb", "source",
        "ttft_ms", "total_ms", "elapsed_ms", "model_elapsed_ms", "assemble_ms",
        "prompt_tokens", "cached_tokens", "completion_tokens", "ttft_ms",
        "images", "images_sent", "images_cached", "upload_bytes", "payload_bytes",
        "cancelled", "engine_stopped", "ack_ms", "done_ms", "found",
        "request_id", "step", "ok", "cancelled_requests", "cancel_send_ms",
        "should_continue", "task_completed", "lightweight", "duration_ms", "since_start_ms",
    ):
        if k in r:
            out[k] = r[k]
    return out


def _last_task_waterfall(events: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    starts = [r for r in events if r.get("kind") == "turn.start" and r.get("trace_id")]
    if not starts:
        return None, []
    ts = starts[-1]
    trace = ts.get("trace_id")
    turn_id = ts.get("turn_id")
    related = [
        r for r in events
        if r.get("trace_id") == trace
        or r.get("target_trace_id") == trace
        or (turn_id and r.get("turn_id") == turn_id)
    ]
    related.sort(key=lambda r: float(r.get("mono") or 0.0))
    base = float(ts.get("mono") or 0.0)
    # include barge utterance events (vad/asr/barge_in) that target this turn
    extra_traces = {
        r.get("trace_id") for r in related
        if r.get("trace_id") and r.get("trace_id") != trace
        and r.get("kind") in ("barge_in.trigger", "barge_in.pause", "barge_in.resume")
    }
    if extra_traces:
        related = [
            r for r in events
            if r.get("trace_id") == trace or r.get("target_trace_id") == trace
            or r.get("trace_id") in extra_traces
            or (turn_id and r.get("turn_id") == turn_id)
        ]
        related.sort(key=lambda r: float(r.get("mono") or 0.0))
    wf = [_waterfall_fields(r, base) for r in related]

    def first(kind: str, pred=None):
        for r in related:
            if r.get("kind") == kind and (pred is None or pred(r)):
                return r
        return None

    vad = first("vad.speech_start")
    asr_final = first("asr.final")
    fast_starts = [r for r in related if r.get("kind") == "llm.request.start" and r.get("call") == "fast"]
    fast_ends = [r for r in related if r.get("kind") == "llm.request.end" and r.get("call") == "fast"]
    fast_ok = next((r for r in fast_ends if r.get("status") == "ok"), fast_ends[-1] if fast_ends else None)
    refl_end = next((r for r in reversed(related) if r.get("kind") == "reflect.end"), None)
    turn_end = next((r for r in reversed(related) if r.get("kind") == "turn.end"), None)
    action_first = first("action.first")
    pauses = [r for r in related if r.get("kind") == "barge_in.pause"]
    cancel_dones = [r for r in related if r.get("kind") == "llm.cancel.done"]
    img_transfers = [r for r in related if r.get("kind") == "image.transfer"]

    task = {
        "trace_id": trace,
        "turn_id": turn_id,
        "source": ts.get("source"),
        "goal_chars": ts.get("goal_chars"),
        "turn_total_ms": _num((turn_end or {}).get("elapsed_ms")),
        "cancelled": bool((turn_end or {}).get("cancelled")),
        "vad_start_to_asr_final_ms": (
            round((float(asr_final["mono"]) - float(vad["mono"])) * 1000.0, 1)
            if ts.get("source") == "voice" and vad and asr_final else None
        ),
        "fast_requests": len(fast_starts),
        "fast_ttft_ms": _num((fast_ok or {}).get("ttft_ms")),
        "fast_total_ms": _num((fast_ok or {}).get("total_ms")),
        "fast_prompt_tokens": _num((fast_ok or {}).get("prompt_tokens")),
        "fast_cached_tokens": _num((fast_ok or {}).get("cached_tokens")),
        "fast_kv_hit_pct": (
            round(_int((fast_ok or {}).get("cached_tokens")) / max(1, _int((fast_ok or {}).get("prompt_tokens"))) * 100.0, 1)
            if fast_ok and _int(fast_ok.get("prompt_tokens")) > 0 else None
        ),
        "action_first_latency_ms": _num((action_first or {}).get("latency_ms")),
        "reflect_mode": (refl_end or {}).get("reflect_mode"),
        "reflect_elapsed_ms": _num((refl_end or {}).get("elapsed_ms")),
        "reflect_prompt_tokens": _num((refl_end or {}).get("prompt_tokens")),
        "reflect_cached_tokens": _num((refl_end or {}).get("cached_tokens")),
        "barge_pause_count": len(pauses),
        "cancel_engine_stops": [bool(r.get("engine_stopped")) for r in cancel_dones],
        "image_upload_bytes": sum(_int(r.get("upload_bytes")) for r in img_transfers),
        "image_cached_refs": sum(_int(r.get("images_cached")) for r in img_transfers),
    }
    return task, wf


def build_perf_summary(
    events: list[dict[str, Any]] | None = None,
    *,
    path: str | Path | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    if events is None:
        events, tl_path = load_events(path)
    else:
        events = sorted(events, key=lambda r: float(r.get("mono") or 0.0))
        tl_path = str(timeline_path(path))
    limit = max(1, min(int(limit or 100), 500))

    llm_ends_all = [r for r in events if r.get("kind") == "llm.request.end"]
    llm_ends = llm_ends_all[-limit:]

    by_call: dict[str, dict[str, Any]] = {}
    for call in ("fast", "reflect"):
        rows = [r for r in llm_ends if (r.get("call") or "fast") == call]
        rows_with_prompt = [r for r in rows if _int(r.get("prompt_tokens")) > 0]
        prompts = [_int(r.get("prompt_tokens")) for r in rows_with_prompt]
        cached = [_int(r.get("cached_tokens")) for r in rows_with_prompt]
        by_call[call] = {
            "n": len(rows),
            "total_ms": _stat([_num(r.get("total_ms")) for r in rows if _num(r.get("total_ms")) is not None]),
            "ttft_ms": _stat([_num(r.get("ttft_ms")) for r in rows if _num(r.get("ttft_ms")) is not None]),
            "prompt_tokens_sum": sum(prompts),
            "cached_tokens_sum": sum(cached),
            "kv_hit_pct": round(sum(cached) / max(1, sum(prompts)) * 100.0, 1) if prompts else None,
            "zero_reuse_pct": round(sum(1 for p, c in zip(prompts, cached) if c == 0) / len(prompts) * 100.0, 1) if prompts else None,
            "completion_tokens_sum": sum(_int(r.get("completion_tokens")) for r in rows),
        }

    status_counts: dict[str, int] = {}
    for r in llm_ends:
        st = str(r.get("status") or "unknown")
        status_counts[st] = status_counts.get(st, 0) + 1

    kv_trend = []
    for r in llm_ends:
        prompt = _int(r.get("prompt_tokens"))
        cached = _int(r.get("cached_tokens"))
        kv_trend.append({
            "mono": r.get("mono"),
            "call": r.get("call"),
            "reflect_mode": r.get("reflect_mode"),
            "status": r.get("status"),
            "prompt_tokens": prompt or None,
            "cached_tokens": cached if prompt else None,
            "kv_hit_pct": round(cached / prompt * 100.0, 1) if prompt else None,
            "ttft_ms": r.get("ttft_ms"),
            "total_ms": r.get("total_ms"),
            "completion_tokens": r.get("completion_tokens"),
            "vision_cache_hits": r.get("vision_cache_hits"),
            "vision_cache_misses": r.get("vision_cache_misses"),
            "request_id": r.get("request_id"),
        })

    # Image transport cache
    img_all = [r for r in events if r.get("kind") == "image.transfer"][-limit:]
    img_summary = {
        "n": len(img_all),
        "images_total": sum(_int(r.get("images")) for r in img_all),
        "images_sent": sum(_int(r.get("images_sent")) for r in img_all),
        "images_cached": sum(_int(r.get("images_cached")) for r in img_all),
        "upload_bytes": sum(_int(r.get("upload_bytes")) for r in img_all),
        "data_url_bytes": sum(_int(r.get("data_url_bytes")) for r in img_all),
        "inline_bytes_saved": sum(_int(r.get("inline_bytes_saved")) for r in img_all),
        "transport_hit_pct": None,
        "recent": [],
    }
    if img_summary["images_total"]:
        img_summary["transport_hit_pct"] = round(
            img_summary["images_cached"] / max(1, img_summary["images_total"]) * 100.0, 1
        )
    for r in img_all[-30:]:
        img_summary["recent"].append({
            "mono": r.get("mono"),
            "transport": r.get("transport"),
            "images": _int(r.get("images")),
            "sent": _int(r.get("images_sent")),
            "cached": _int(r.get("images_cached")),
            "upload_bytes": _int(r.get("upload_bytes")),
            "saved_bytes": _int(r.get("inline_bytes_saved")),
            "encode_ms": r.get("encode_ms"),
        })

    # Vision feature cache telemetry (from llm.request.end done payload counters)
    vision_ends = [r for r in llm_ends if _num(r.get("vision_cache_hits")) is not None]
    vision_summary = {"n": len(vision_ends), "hits_last": None, "misses_last": None, "hit_rate_delta_pct": None}
    if vision_ends:
        h0, m0 = _int(vision_ends[0].get("vision_cache_hits")), _int(vision_ends[0].get("vision_cache_misses"))
        h1, m1 = _int(vision_ends[-1].get("vision_cache_hits")), _int(vision_ends[-1].get("vision_cache_misses"))
        vision_summary.update({
            "hits_last": h1,
            "misses_last": m1,
            "hit_rate_delta_pct": round((h1 - h0) / max(1, (h1 - h0) + (m1 - m0)) * 100.0, 1) if (h1 - h0) + (m1 - m0) > 0 else None,
        })

    # Interrupt latency
    cancel_ack = {r.get("request_id"): r for r in events if r.get("kind") == "llm.cancel.ack" and r.get("request_id")}
    cancel_done = {r.get("request_id"): r for r in events if r.get("kind") == "llm.cancel.done" and r.get("request_id")}
    rids = list(cancel_done.keys())[-limit:]
    interrupts = []
    for rid in rids:
        d = cancel_done[rid]
        a = cancel_ack.get(rid) or {}
        interrupts.append({
            "request_id": rid,
            "ack_ms": _num(a.get("ack_ms")),
            "done_ms": _num(d.get("done_ms")),
            "engine_stopped": bool(d.get("engine_stopped")),
            "cancelled": bool(d.get("cancelled")),
            "finish": d.get("finish"),
            "mono": d.get("mono"),
        })
    barge_pauses = [r for r in events if r.get("kind") == "barge_in.pause"]
    interrupt_summary = {
        "n": len(interrupts),
        "ack_ms": _stat([x["ack_ms"] for x in interrupts if x["ack_ms"] is not None]),
        "done_ms": _stat([x["done_ms"] for x in interrupts if x["done_ms"] is not None]),
        "engine_stopped_count": sum(1 for x in interrupts if x["engine_stopped"]),
        "barge_pause_count": len(barge_pauses),
        "cancel_send_ms": _stat([_num(r.get("cancel_send_ms")) for r in barge_pauses if _num(r.get("cancel_send_ms")) is not None]),
        "recent": interrupts[-20:],
    }

    # Reflect latency by mode
    refl_all = [r for r in events if r.get("kind") == "reflect.end"][-limit:]
    refl_by_mode: dict[str, Any] = {}
    for mode in ("lightweight", "full"):
        rows = [r for r in refl_all if (r.get("reflect_mode") or "full") == mode]
        refl_by_mode[mode] = {
            "n": len(rows),
            "elapsed_ms": _stat([_num(r.get("elapsed_ms")) for r in rows if _num(r.get("elapsed_ms")) is not None]),
            "kv_hit_pct": (
                round(sum(_int(r.get("cached_tokens")) for r in rows) / max(1, sum(_int(r.get("prompt_tokens")) for r in rows)) * 100.0, 1)
                if sum(_int(r.get("prompt_tokens")) for r in rows) > 0 else None
            ),
            "completion_tokens_mean": round(sum(_int(r.get("completion_tokens")) for r in rows) / len(rows), 1) if rows else None,
        }

    # P2 experience optimizations & dynamic routing observability
    def _count_kind(kind: str, pred=None) -> int:
        return sum(1 for r in events if r.get("kind") == kind and (pred is None or pred(r)))

    intent_counts: dict[str, int] = {}
    for r in events:
        if r.get("kind") == "intent.predict":
            key = str(r.get("intent") or "unknown")
            intent_counts[key] = intent_counts.get(key, 0) + 1
    p2_summary = {
        "speculative": {
            "started": _count_kind("speculative.start"),
            "queued": _count_kind("speculative.queued"),
            "skipped_destructive": _count_kind("speculative.skip", lambda r: r.get("reason") == "destructive_partial"),
            "deduped": _count_kind("speculative.skip", lambda r: r.get("reason") == "duplicate_partial"),
            "acted": _count_kind("speculative.end", lambda r: r.get("status") == "early_acted"),
            "noop": _count_kind("speculative.end", lambda r: r.get("status") == "early_noop"),
        },
        "intent_counts": intent_counts,
        "routing": {
            "load_switches": _count_kind("llm.route.load"),
            "recoveries": _count_kind("llm.route.recover"),
            "fallbacks_direct": _count_kind("llm.fallback", lambda r: bool(r.get("direct"))),
            "fallbacks_error": _count_kind("llm.fallback", lambda r: not r.get("direct")),
        },
        "reflect_image_skipped": _count_kind("reflect.image_skipped"),
    }

    # Slowest requests + diagnosis
    slow_rows = sorted(llm_ends, key=lambda r: _num(r.get("total_ms")) or 0.0, reverse=True)[:10]
    slow_requests = [{
        "mono": r.get("mono"),
        "call": r.get("call"),
        "reflect_mode": r.get("reflect_mode"),
        "status": r.get("status"),
        "total_ms": r.get("total_ms"),
        "ttft_ms": r.get("ttft_ms"),
        "prompt_tokens": r.get("prompt_tokens"),
        "cached_tokens": r.get("cached_tokens"),
        "completion_tokens": r.get("completion_tokens"),
        "request_id": r.get("request_id"),
        "reasons": _classify_slow(r),
    } for r in slow_rows]

    # Cost / resource estimates (LLM runs on self-hosted ECS: 0; Bailian ASR billed per audio second)
    speech_ms = sum(
        _num(r.get("duration_ms")) or 0.0
        for r in events
        if r.get("kind") == "vad.speech_end"
    )
    est = {
        "speech_seconds": round(speech_ms / 1000.0, 2),
        "asr_cost_cny_est": round(speech_ms / 1000.0 * ASR_CNY_PER_SECOND, 5),
        "llm_cost_cny_est": 0.0,
        "llm_prompt_tokens": sum(_int(r.get("prompt_tokens")) for r in llm_ends),
        "llm_cached_tokens": sum(_int(r.get("cached_tokens")) for r in llm_ends),
        "llm_completion_tokens": sum(_int(r.get("completion_tokens")) for r in llm_ends),
        "image_upload_bytes": img_summary["upload_bytes"],
        "note": "LLM 为自建 ECS 成本按 0 计；ASR 费用按 fun-asr-realtime 0.00033 元/秒估算。",
    }

    task, waterfall = _last_task_waterfall(events)
    diagnosis: list[str] = []
    if task:
        if task.get("fast_kv_hit_pct") is not None and task["fast_kv_hit_pct"] < 50 and (task.get("fast_prompt_tokens") or 0) > 2000:
            diagnosis.append(f"最近任务 Fast KV 命中仅 {task['fast_kv_hit_pct']}%，可能存在前缀变化/缓存淘汰。")
        if task.get("reflect_mode") == "full" and (task.get("reflect_elapsed_ms") or 0) > 1000:
            diagnosis.append(f"最近任务使用 full reflect 耗时 {task['reflect_elapsed_ms']:.0f}ms（异常/兜底路径）。")
        if task.get("image_cached_refs") and task.get("image_upload_bytes") == 0:
            diagnosis.append(f"最近任务图片全部复用缓存（{task['image_cached_refs']} 次引用，0 上传）。")
        if task.get("barge_pause_count"):
            diagnosis.append(f"最近任务发生 {task['barge_pause_count']} 次语音打断，引擎确认停止：{task.get('cancel_engine_stops')}。")
    if slow_requests and (_num(slow_requests[0].get("total_ms")) or 0) >= 3000:
        diagnosis.append(f"最慢最近请求 {slow_requests[0].get('call')} {slow_requests[0].get('total_ms')}ms：{', '.join(slow_requests[0].get('reasons') or [])}。")
    if not diagnosis:
        diagnosis.append("最近请求未见明显异常；可继续观察 P95/P99 与 KV 命中趋势。")

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "timeline_path": tl_path,
        "events_read": len(events),
        "limit": limit,
        "llm": {
            "n": len(llm_ends),
            "status_counts": status_counts,
            "total_ms": _stat([_num(r.get("total_ms")) for r in llm_ends if _num(r.get("total_ms")) is not None]),
            "ttft_ms": _stat([_num(r.get("ttft_ms")) for r in llm_ends if _num(r.get("ttft_ms")) is not None]),
            "by_call": by_call,
        },
        "kv_trend": kv_trend[-limit:],
        "image_cache": img_summary,
        "vision_cache": vision_summary,
        "interrupt": interrupt_summary,
        "reflect": {"n": len(refl_all), "by_mode": refl_by_mode},
        "p2": p2_summary,
        "last_task": task,
        "waterfall": waterfall,
        "slow_requests": slow_requests,
        "estimates": est,
        "diagnosis": diagnosis,
    }


PERF_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>MiniSkydive 性能诊断</title>
<style>
  :root{color-scheme:dark} body{margin:0;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;background:#0f141b;color:#dbe4f0}
  header{display:flex;align-items:center;gap:12px;padding:12px 18px;background:#161d27;border-bottom:1px solid #263142;position:sticky;top:0}
  header h1{font-size:15px;margin:0;font-weight:600;color:#9fd0ff}
  button{background:#25415f;color:#dbe4f0;border:1px solid #3b5f88;border-radius:6px;padding:5px 12px;cursor:pointer}
  button:hover{background:#31547a}
  main{padding:14px 18px;max-width:1500px;margin:0 auto}
  section{margin-bottom:18px}
  h2{font-size:13px;color:#8fb7df;margin:0 0 8px;text-transform:uppercase;letter-spacing:.04em}
  .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
  .card{background:#161d27;border:1px solid #263142;border-radius:8px;padding:10px 12px}
  .card .label{color:#7f93ab;font-size:11px}.card .val{font-size:18px;color:#e8f1ff;margin-top:2px}
  table{border-collapse:collapse;width:100%;background:#141a23;border:1px solid #263142}
  th,td{padding:5px 8px;border-bottom:1px solid #202a38;text-align:left;white-space:nowrap}
  th{color:#8fb7df;font-weight:600;background:#18202b;position:sticky;top:0}
  tr:hover td{background:#18212d}
  .bar{height:9px;border-radius:3px;background:linear-gradient(90deg,#3b82f6,#22d3ee);min-width:2px}
  .bar.reflect{background:linear-gradient(90deg,#f59e0b,#f97316)}
  .bar.llm{background:linear-gradient(90deg,#8b5cf6,#3b82f6)}
  .bar.action{background:linear-gradient(90deg,#10b981,#22d3ee)}
  .ok{color:#4ade80}.warn{color:#fbbf24}.bad{color:#f87171}.muted{color:#8a9bb0}
  .scroll{max-height:430px;overflow:auto;border:1px solid #263142;border-radius:8px}
  #diag li{margin:3px 0;color:#fbbf24}
</style>
</head>
<body>
<header>
  <h1>MiniSkydive 性能诊断（按需读取 timeline.jsonl）</h1>
  <button id="refresh">刷新</button>
  <span id="meta" class="muted"></span>
</header>
<main>
  <section><h2>总览（最近请求）</h2><div class="cards" id="cards"></div></section>
  <section><h2>诊断结论</h2><ul id="diag"></ul></section>
  <section><h2>最近任务时间瀑布图</h2><div id="task"></div><div class="scroll"><table id="waterfall"></table></div></section>
  <section><h2>KV Cache 命中趋势（最近请求）</h2><div class="scroll"><table id="kv"></table></div></section>
  <section><h2>图片传输 / 视觉特征 / KV Cache（分开统计）</h2><div class="cards" id="imgcards"></div><div class="scroll"><table id="imgt"></table></div></section>
  <section><h2>最近慢请求及原因</h2><div class="scroll"><table id="slow"></table></div></section>
  <section><h2>打断与 Reflect</h2><div class="cards" id="mixcards"></div><div class="scroll"><table id="refl"></table></div></section>
  <section><h2>P2 体验优化与动态路由</h2><div class="cards" id="p2cards"></div><div class="scroll"><table id="p2intent"></table></div></section>
</main>
<script>
const $=id=>document.getElementById(id);
const fmt=(v,d=1)=>v===null||v===undefined?'-':(typeof v==='number'?v.toFixed(d):v);
function table(id, cols, rows){
  const t=$(id); t.innerHTML='';
  const tr=document.createElement('tr');
  for(const c of cols){const th=document.createElement('th');th.textContent=c;tr.appendChild(th);}
  t.appendChild(tr);
  for(const r of rows){
    const row=document.createElement('tr');
    for(const c of cols){
      const td=document.createElement('td');
      const val=typeof c==='function'?c(r):(typeof c==='string'&&r[c]!==undefined?r[c]:'');
      if(val instanceof Node) td.appendChild(val); else td.textContent=val;
      row.appendChild(td);
    }
    t.appendChild(row);
  }
}
function card(label,val,cls=''){return `<div class="card"><div class="label">${label}</div><div class="val ${cls}">${val}</div></div>`}
async function load(){
  const r=await fetch('/v1/perf/summary?limit=100',{cache:'no-store'});
  const d=await r.json();
  $('meta').textContent=`${d.generated_at} · events=${d.events_read} · ${d.timeline_path}`;
  const L=d.llm, by=L.by_call||{};
  const fast=by.fast||{}, refl=by.reflect||{};
  const img=d.image_cache||{}, intr=d.interrupt||{}, reflm=(d.reflect||{}).by_mode||{};
  $('cards').innerHTML=[
    card('LLM 请求数',L.n),
    card('Total P50 / P95 / P99 ms',`${fmt(L.total_ms.p50)} / ${fmt(L.total_ms.p95)} / ${fmt(L.total_ms.p99)}`),
    card('TTFT P50 / P95 / P99 ms',`${fmt(L.ttft_ms.p50)} / ${fmt(L.ttft_ms.p95)} / ${fmt(L.ttft_ms.p99)}`),
    card('Fast KV 命中率',fmt(fast.kv_hit_pct)+'%',fast.kv_hit_pct>=80?'ok':(fast.kv_hit_pct>=40?'warn':'bad')),
    card('Fast 零复用率',fmt(fast.zero_reuse_pct)+'%',fast.zero_reuse_pct<=10?'ok':'warn'),
    card('Reflect 耗时 P50 ms',fmt(refl.total_ms&&refl.total_ms.p50)),
    card('打断引擎确认 P50 / P95 ms',`${fmt(intr.done_ms.p50)} / ${fmt(intr.done_ms.p95)}`),
    card('图片传输命中率',fmt(img.transport_hit_pct)+'%',img.transport_hit_pct>=80?'ok':'warn'),
  ].join('');
  $('diag').innerHTML=(d.diagnosis||[]).map(x=>`<li>${x}</li>`).join('');
  const t=d.last_task;
  $('task').innerHTML=t?`<div class="cards">${[
    card('Trace',t.trace_id),card('来源',t.source),card('总耗时 ms',fmt(t.turn_total_ms)),
    card('VAD→ASR Final ms',fmt(t.vad_start_to_asr_final_ms)),
    card('Fast TTFT / Total ms',`${fmt(t.fast_ttft_ms)} / ${fmt(t.fast_total_ms)}`),
    card('Fast Prompt / Cached',`${fmt(t.fast_prompt_tokens,0)} / ${fmt(t.fast_cached_tokens,0)}`),
    card('首动作延迟 ms',fmt(t.action_first_latency_ms)),
    card('Reflect',`${t.reflect_mode||'-'} ${fmt(t.reflect_elapsed_ms)}ms`),
    card('图片上传字节',fmt(t.image_upload_bytes,0)),
  ].join('')}</div>`:'<span class="muted">暂无 turn 记录</span>';
  const maxRel=Math.max(1,...(d.waterfall||[]).map(x=>x.rel_ms||0));
  table('waterfall',['rel ms','kind','call/verb','status','耗时 ms','prompt/cached','图片','详情'],(d.waterfall||[]).map(w=>{
    const bar=document.createElement('div'); bar.className='bar'+(w.kind.includes('reflect')?' reflect':(w.kind.includes('llm')?' llm':(w.kind.includes('action')?' action':'')));
    bar.style.width=Math.max(2,Math.round((w.rel_ms/maxRel)*120))+'px';
    const detail=Object.entries(w).filter(([k])=>!['mono','rel_ms','kind','call','status','reflect_mode','verb','ttft_ms','total_ms','elapsed_ms','prompt_tokens','cached_tokens','images','upload_bytes','payload_bytes'].includes(k)).map(([k,v])=>`${k}=${v}`).join(' ');
    return {'rel ms':bar,'kind':w.kind,'call/verb':[w.call,w.verb].filter(Boolean).join('/'),'status':w.status||w.context||'','耗时 ms':fmt(w.total_ms||w.elapsed_ms),'prompt/cached':w.prompt_tokens?`${w.prompt_tokens}/${w.cached_tokens??0}`:'','图片':w.images?`${w.images} (sent ${w.images_sent??0}, cached ${w.images_cached??0})`:'','详情':detail.slice(0,160)};
  }));
  table('kv',['mono','call','mode/status','prompt','cached','hit %','ttft ms','total ms','comp','vision hits/misses'],(d.kv_trend||[]).slice().reverse().map(r=>({
    mono:fmt(r.mono,3),call:r.call,'mode/status':[r.reflect_mode,r.status].filter(Boolean).join('/'),
    prompt:r.prompt_tokens??'-',cached:r.cached_tokens??'-', 'hit %':fmt(r.kv_hit_pct), 'ttft ms':fmt(r.ttft_ms),'total ms':fmt(r.total_ms),comp:r.completion_tokens??'-',
    'vision hits/misses':r.vision_cache_hits===null&&r.vision_cache_misses===null?'-':`${r.vision_cache_hits??0}/${r.vision_cache_misses??0}`
  })));
  const vs=d.vision_cache||{};
  $('imgcards').innerHTML=[
    card('传输: 图片总数 / 发送 / 复用',`${img.images_total} / ${img.images_sent} / ${img.images_cached}`),
    card('传输: 上传字节',fmt(img.upload_bytes,0)),
    card('传输: 节省内联字节',fmt(img.inline_bytes_saved,0)),
    card('视觉缓存: 最近累计 hits / misses',`${vs.hits_last??'-'} / ${vs.misses_last??'-'}`),
    card('视觉缓存: 近期命中率',fmt(vs.hit_rate_delta_pct)+'%'),
    card('KV: 最近请求 cached/prompt 合计',`${fast.cached_tokens_sum??0} / ${fast.prompt_tokens_sum??0}`),
  ].join('');
  table('imgt',['mono','transport','images','sent','cached','upload bytes','saved bytes','encode ms'],(img.recent||[]).slice().reverse().map(r=>({
    mono:fmt(r.mono,3),transport:r.transport,images:r.images,sent:r.sent,cached:r.cached,'upload bytes':r.upload_bytes,'saved bytes':r.saved_bytes,'encode ms':fmt(r.encode_ms,2)
  })));
  table('slow',['call','mode','status','total ms','ttft ms','prompt/cached','comp','原因'],(d.slow_requests||[]).map(r=>({
    call:r.call,mode:r.reflect_mode||'',status:r.status,'total ms':fmt(r.total_ms),'ttft ms':fmt(r.ttft_ms),'prompt/cached':`${r.prompt_tokens??'-'}/${r.cached_tokens??'-'}`,comp:r.completion_tokens??'-', '原因':(r.reasons||[]).join(', ')
  })));
  const lm=reflm.lightweight||{}, fm=reflm.full||{};
  $('mixcards').innerHTML=[
    card('打断次数 / 引擎确认',`${intr.n} / ${intr.engine_stopped_count}`),
    card('cancel ACK P50/P95 ms',`${fmt(intr.ack_ms.p50)} / ${fmt(intr.ack_ms.p95)}`),
    card('cancel done P50/P95 ms',`${fmt(intr.done_ms.p50)} / ${fmt(intr.done_ms.p95)}`),
    card('轻量 Reflect P50 / n',`${fmt(lm.elapsed_ms&&lm.elapsed_ms.p50)} / ${lm.n||0}`),
    card('完整 Reflect P50 / n',`${fmt(fm.elapsed_ms&&fm.elapsed_ms.p50)} / ${fm.n||0}`),
    card('ASR 估算费用 元',fmt((d.estimates||{}).asr_cost_cny_est,5)),
  ].join('');
  table('refl',['mode','n','elapsed P50/P95','KV hit %','completion mean'],['lightweight','full'].map(k=>{const m=reflm[k]||{}; return {mode:k,n:m.n||0,'elapsed P50/P95':`${fmt(m.elapsed_ms&&m.elapsed_ms.p50)} / ${fmt(m.elapsed_ms&&m.elapsed_ms.p95)}`,'KV hit %':fmt(m.kv_hit_pct),'completion mean':fmt(m.completion_tokens_mean)};}));
  const p2=d.p2||{}, sp=p2.speculative||{}, rt=p2.routing||{};
  $('p2cards').innerHTML=[
    card('推测执行 start / acted / noop',`${sp.started||0} / ${sp.acted||0} / ${sp.noop||0}`),
    card('推测跳过 destructive / 去重',`${sp.skipped_destructive||0} / ${sp.deduped||0}`),
    card('动态选模 load / recover',`${rt.load_switches||0} / ${rt.recoveries||0}`),
    card('Fallback direct / error',`${rt.fallbacks_direct||0} / ${rt.fallbacks_error||0}`),
    card('Reflect 跳过未变化图',p2.reflect_image_skipped||0),
  ].join('');
  table('p2intent',['intent','count'],Object.entries(p2.intent_counts||{}).sort((a,b)=>b[1]-a[1]).map(([k,v])=>({intent:k,count:v})));
}
$('refresh').onclick=load; load().catch(e=>{$('meta').textContent='加载失败: '+e;});
</script>
</body>
</html>
"""
