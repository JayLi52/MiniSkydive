#!/usr/bin/env python3
"""P0-5/P0-6 visual budget evaluation: screenshot resolution vs OCR/legibility accuracy and cost.

Renders a synthetic desktop UI with readable text (button + order id + status), downscales it to
several max-edge sizes, sends each as a JPEG screenshot over WS 8004 (real ECS model), and records:
  - JPEG bytes, prompt/image tokens, TTFT, total latency, completion tokens, answer correctness
  - warm repeat (same image -> vision cache + KV prefix reuse) latency
Writes reports/visual_budget_eval_result.json.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SKYDIVE_PERF_DISABLED", "1")  # keep benchmark traffic out of the production regression timeline

from skydive_agent.config import load_config  # noqa: E402
from skydive_agent.llm.ws_client import WsDualModeLLM  # noqa: E402

BUTTON_LABEL = "Apply Changes"
ORDER_ID = "847291"


def _font(size: int):
    for p in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_screen(w: int = 1280, h: int = 800) -> Image.Image:
    img = Image.new("RGB", (w, h), (238, 241, 245))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 56], fill=(32, 44, 62))
    d.text((24, 16), "System Settings — Orders", fill=(240, 245, 250), font=_font(22))
    # sidebar
    d.rectangle([0, 56, 220, h], fill=(224, 229, 236))
    for i, item in enumerate(("General", "Orders", "Billing", "Security")):
        d.text((24, 86 + i * 46), item, fill=(45, 55, 70), font=_font(20))
    # card
    d.rounded_rectangle([280, 120, w - 100, 520], radius=16, fill=(255, 255, 255), outline=(190, 198, 210), width=2)
    d.text((316, 152), "Order details", fill=(30, 40, 55), font=_font(28))
    d.text((316, 214), f"Order ID: {ORDER_ID}", fill=(30, 40, 55), font=_font(24))
    d.text((316, 266), "Status: Ready for shipment", fill=(40, 120, 70), font=_font(20))
    d.text((316, 310), "Items: 3  ·  Total: $128.40", fill=(55, 65, 80), font=_font(20))
    # button + small footnote
    d.rounded_rectangle([316, 400, 316 + 260, 460], radius=10, fill=(36, 110, 220))
    d.text((348, 416), BUTTON_LABEL, fill=(255, 255, 255), font=_font(23))
    d.text((316, 486), "Changes take effect immediately.", fill=(110, 120, 135), font=_font(17))
    # busy background pattern to keep JPEG realistic
    for k in range(120):
        x = 250 + (k * 97) % (w - 320)
        y = 560 + (k * 53) % 200
        d.rectangle([x, y, x + 28, y + 10], fill=((k * 37) % 180 + 50, (k * 71) % 180 + 50, (k * 29) % 180 + 50))
    return img


def data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


async def main() -> int:
    cfg = load_config(str(ROOT / "config.toml"))
    cfg.llm.action_max_tokens = 64
    base_img = render_screen()
    system = {"role": "system", "content": "You read desktop screenshots accurately and answer briefly."}
    question = (
        "Look at the screenshot. Reply exactly in the format: <button label> | <order id>. "
        "Do not include any other text."
    )
    llm = WsDualModeLLM(cfg.llm, session_id=f"vb_{int(time.time())}")
    rows = []
    for max_edge in (1280, 1024, 896, 768, 640, 512):
        im = base_img.copy()
        im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=65)
        jpeg = buf.getvalue()
        msgs = [system, {"role": "user", "content": [{"type": "text", "text": question}, {"type": "image_url", "image_url": {"url": data_url(jpeg)}}]}]
        t0 = time.perf_counter()
        err = None
        try:
            chunks = [c async for c in llm.stream_fast_action(msgs)]
            reply = "".join(chunks).strip()
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {str(exc)[:100]}"
            reply = ""
        total_ms = (time.perf_counter() - t0) * 1000.0
        u = llm.last_usage if isinstance(llm.last_usage, dict) else {}
        det = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
        ok = BUTTON_LABEL.lower() in reply.lower() and ORDER_ID in reply
        cold = {
            "max_edge": max_edge,
            "width": im.width,
            "height": im.height,
            "jpeg_bytes": len(jpeg),
            "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": det.get("cached_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "ttft_ms": round(llm.last_ttft_ms, 1) if llm.last_ttft_ms is not None else None,
            "total_ms": round(total_ms, 1),
            "correct": ok,
            "reply": reply[:100],
            "error": err,
            "stats": llm.last_image_stats,
        }
        # warm repeat: same image -> vision + KV cache hit
        t1 = time.perf_counter()
        try:
            chunks2 = [c async for c in llm.stream_fast_action(msgs)]
            reply2 = "".join(chunks2).strip()
            err2 = None
        except Exception as exc:  # noqa: BLE001
            reply2, err2 = "", f"{type(exc).__name__}: {str(exc)[:80]}"
        warm_ms = (time.perf_counter() - t1) * 1000.0
        u2 = llm.last_usage if isinstance(llm.last_usage, dict) else {}
        det2 = u2.get("prompt_tokens_details") if isinstance(u2.get("prompt_tokens_details"), dict) else {}
        row = {
            **cold,
            "warm": {
                "ttft_ms": round(llm.last_ttft_ms, 1) if llm.last_ttft_ms is not None else None,
                "total_ms": round(warm_ms, 1),
                "cached_tokens": det2.get("cached_tokens"),
                "prompt_tokens": u2.get("prompt_tokens"),
                "correct": BUTTON_LABEL.lower() in reply2.lower() and ORDER_ID in reply2,
                "error": err2,
            },
        }
        rows.append(row)
        print(
            f"edge={max_edge:4d} {im.width}x{im.height} jpeg={len(jpeg)/1024:5.1f}KB prompt={row['prompt_tokens']} "
            f"cold_ttft={row['ttft_ms']}ms total={row['total_ms']}ms correct={ok} reply={reply[:50]!r} "
            f"warm_ttft={row['warm']['ttft_ms']}ms correct={row['warm']['correct']}",
            flush=True,
        )
    await llm.aclose()
    # derive image tokens relative to smallest resolution's prompt baseline
    out = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ws_url": cfg.llm.ws_url,
        "model": cfg.llm.model,
        "target": {"button": BUTTON_LABEL, "order_id": ORDER_ID},
        "rows": rows,
    }
    p = WORKSPACE / "reports" / "visual_budget_eval_result.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[visual-budget] wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
