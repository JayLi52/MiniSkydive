#!/usr/bin/env python3
"""P0-5 benchmark: 8-step growing desktop loop with incremental binary screenshot upload.

Replicates the S3 desktop loop from perf_baseline.py (3 real screenshots cycled across 8 steps,
one new message + screenshot per step) over the WS 8004 transport, but now:
  - screenshots are uploaded once as raw JPEG binary frames (no base64 inflation),
  - history screenshots are referenced as `sdimg://<sha256>` instead of re-uploaded,
  - per-step wire bytes are compared against the inline-base64 equivalent of the same messages,
  - KV reuse (cached_tokens), TTFT and image cache stats are recorded.

Writes reports/image_cache_bench_result.json.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import statistics
import sys
import time
import uuid
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SKYDIVE_PERF_DISABLED", "1")  # keep benchmark traffic out of the production regression timeline

from skydive_agent.config import load_config  # noqa: E402
from skydive_agent.llm.ws_client import WsDualModeLLM  # noqa: E402


def nonce() -> str:
    return uuid.uuid4().hex[:10]


def pick_frames(n: int = 3) -> list[tuple[str, bytes]]:
    frames_dir = ROOT / "runs" / "desktop" / "frames"
    picked: list[tuple[str, bytes]] = []
    if frames_dir.is_dir():
        cands = sorted(frames_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in cands:
            try:
                b = p.read_bytes()
            except OSError:
                continue
            if len(b) < 60_000 and len(picked) < 2:
                continue
            if any(b == pb for _, pb in picked):
                continue
            picked.append((p.name, b))
            if len(picked) == n:
                break
    if not picked:
        # deterministic fallback: noisy gradients ~ realistic screenshot JPEG size
        for i in range(n):
            img = Image.new("RGB", (1280, 800), (20 + i * 30, 40, 90))
            d = ImageDraw.Draw(img)
            for k in range(400):
                x = (k * 97 + i * 53) % 1200
                y = (k * 61 + i * 37) % 730
                d.rectangle([x, y, x + 24, y + 16], fill=((k * 37) % 255, (k * 91) % 255, (k * 17) % 255))
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=60)
            picked.append((f"synthetic_{i}.jpg", buf.getvalue()))
    return picked


def image_part(jpeg: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}}


def stat(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "p50": round(statistics.median(vals), 1),
        "p95": round(sorted(vals)[min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))], 1),
        "max": round(max(vals), 1),
        "mean": round(statistics.fmean(vals), 1),
    }


async def main() -> int:
    cfg = load_config(str(ROOT / "config.toml"))
    if cfg.llm.transport != "ws":
        print(f"[warn] config transport={cfg.llm.transport!r}; benchmark requires transport=ws (.env.local)")
    frames = pick_frames(3)
    print(f"[p05] frames: {[(n, len(b)) for n, b in frames]}", flush=True)
    llm = WsDualModeLLM(cfg.llm, session_id=f"p05_bench_{nonce()}")
    conv: list[dict] = [{"role": "system", "content": "You are a desktop GUI agent. Reply with short action lines only."}]
    steps: list[dict] = []
    for step in range(8):
        fname, jb = frames[step % len(frames)]
        content = [
            {"type": "text", "text": f"[nonce {nonce() if step == 0 else ''}] Step {step + 1}: inspect the screenshot and reply with one short action line."},
            image_part(jb),
        ]
        msgs = conv + [{"role": "user", "content": content}]
        inline_frame_bytes = len(json.dumps({
            "type": "gen", "rid": "x", "messages": msgs, "max_tokens": 24,
            "reasoning_effort": "off", "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }, ensure_ascii=False).encode("utf-8"))
        t0 = time.perf_counter()
        err = None
        try:
            chunks = [c async for c in llm.stream_fast_action(msgs)]
            reply = "".join(chunks).strip()
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {str(exc)[:120]}"
            reply = "noop"
        total_ms = (time.perf_counter() - t0) * 1000.0
        stats = dict(llm.last_image_stats or {})
        gen_bytes = int(llm.last_gen_bytes or 0)
        upload_bytes = int(stats.get("upload_bytes") or 0)
        actual_bytes = gen_bytes + upload_bytes
        usage = llm.last_usage if isinstance(llm.last_usage, dict) else {}
        details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
        vstats = llm.last_vision_stats if isinstance(getattr(llm, "last_vision_stats", None), dict) else {}
        row = {
            "step": step + 1,
            "frame": fname,
            "frame_bytes": len(jb),
            "images": stats.get("images"),
            "images_sent": stats.get("images_sent"),
            "images_cached": stats.get("images_cached"),
            "upload_bytes": upload_bytes,
            "gen_bytes": gen_bytes,
            "actual_bytes": actual_bytes,
            "inline_bytes": inline_frame_bytes,
            "saved_pct": round((1.0 - actual_bytes / max(1, inline_frame_bytes)) * 100.0, 1),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": details.get("cached_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "vision_cache_hits_cum": vstats.get("cache_hits"),
            "vision_cache_misses_cum": vstats.get("cache_misses"),
            "ttft_ms": round(llm.last_ttft_ms, 1) if llm.last_ttft_ms is not None else None,
            "total_ms": round(total_ms, 1),
            "error": err,
        }
        steps.append(row)
        print(
            f"  step {row['step']}: actual={actual_bytes/1024:.1f}KB vs inline={inline_frame_bytes/1024:.1f}KB "
            f"(-{row['saved_pct']}%) imgs={row['images']} sent={row['images_sent']} cached={row['images_cached']} "
            f"prompt={row['prompt_tokens']} kv_cached={row['cached_tokens']} ttft={row['ttft_ms']}ms err={err}",
            flush=True,
        )
        reply_short = (reply or "noop").strip()[:64] or "noop"
        conv = msgs + [{"role": "assistant", "content": reply_short}]
    await llm.aclose()

    actual_total = sum(r["actual_bytes"] for r in steps)
    inline_total = sum(r["inline_bytes"] for r in steps)
    v_first = next((r for r in steps if r.get("vision_cache_hits_cum") is not None), None)
    v_last = next((r for r in reversed(steps) if r.get("vision_cache_hits_cum") is not None), None)
    vision_delta_hits = (
        int(v_last["vision_cache_hits_cum"]) - int(v_first["vision_cache_hits_cum"])
        if v_first and v_last else None
    )
    vision_delta_misses = (
        int(v_last["vision_cache_misses_cum"]) - int(v_first["vision_cache_misses_cum"])
        if v_first and v_last else None
    )
    summary = {
        "steps": len(steps),
        "actual_bytes_total": actual_total,
        "inline_bytes_total": inline_total,
        "bytes_reduction_x": round(inline_total / max(1, actual_total), 2),
        "bytes_saved_pct": round((1.0 - actual_total / max(1, inline_total)) * 100.0, 1),
        "first_step_actual_bytes": steps[0]["actual_bytes"] if steps else None,
        "last_step_actual_bytes": steps[-1]["actual_bytes"] if steps else None,
        "first_step_inline_bytes": steps[0]["inline_bytes"] if steps else None,
        "last_step_inline_bytes": steps[-1]["inline_bytes"] if steps else None,
        "unique_images_uploaded": sum(int(r["images_sent"] or 0) for r in steps),
        "image_refs_reused": sum(int(r["images_cached"] or 0) for r in steps),
        "binary_upload_bytes_total": sum(int(r["upload_bytes"] or 0) for r in steps),
        "vision_cache_hits_delta": vision_delta_hits,
        "vision_cache_misses_delta": vision_delta_misses,
        "ttft_ms": stat([r["ttft_ms"] for r in steps if r["ttft_ms"] is not None]),
        "total_ms": stat([r["total_ms"] for r in steps]),
        "errors": [r["error"] for r in steps if r["error"]],
    }
    out = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ws_url": cfg.llm.ws_url,
        "model": cfg.llm.model,
        "deployment": cfg.llm.deployment,
        "summary": summary,
        "steps": steps,
    }
    out_path = WORKSPACE / "reports" / "image_cache_bench_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[p05] wrote {out_path}")
    return 0 if not summary["errors"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
