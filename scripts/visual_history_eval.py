#!/usr/bin/env python3
"""Visual history policy A/B (goal §7.10-11): recent1 / recent3 / recent5 / dynamic keyframes / stage compression.

Builds a deterministic 5-step synthetic checkout task (order form -> payment -> duplicate wait frame ->
confirmation -> receipt) and asks a vision model three questions that require facts from different
screens:
  (a) customer name on the original order form (only step 1)
  (b) card last-4 on the payment page (only step 2/3)
  (c) confirmation code on the final receipt (step 5/latest)

Each policy builds the conversation history differently, then measures per-fact accuracy (success rate),
prompt tokens (prefill), TTFT and total latency, image count, and estimated cost.
Writes reports/visual_history_eval_result.json.

Usage:
  .venv/bin/python scripts/visual_history_eval.py --model qwen4-max --reps 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_cloud_models import (  # noqa: E402
    _cost_cny,
    _data_url,
    _font,
    _load_key,
    _usage_metrics,
    cloud_chat,
)

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent


def _screen(kind: str, w: int = 1024, h: int = 640) -> Image.Image:
    img = Image.new("RGB", (w, h), (238, 242, 247))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 54], fill=(28, 42, 62))
    title = {
        "order": "Checkout — Step 1 of 4",
        "payment": "Checkout — Step 2 of 4",
        "confirm": "Checkout — Step 3 of 4",
        "receipt": "Checkout — Step 4 of 4",
    }[kind]
    d.text((24, 15), title, fill=(240, 245, 250), font=_font(22))
    d.rounded_rectangle([180, 96, w - 120, 540], radius=14, fill=(255, 255, 255), outline=(188, 196, 208), width=2)
    if kind == "order":
        d.text((220, 128), "Order form", fill=(28, 38, 52), font=_font(26))
        d.text((220, 186), "Customer: Alice Zhang", fill=(28, 38, 52), font=_font(23))
        d.text((220, 230), "Order ID: 847291", fill=(28, 38, 52), font=_font(22))
        d.rounded_rectangle([220, 286, 700, 334], radius=8, fill=(250, 251, 253), outline=(150, 162, 178), width=2)
        d.text((236, 298), "Shipping address: 12 Harbor Road", fill=(50, 60, 75), font=_font(18))
        d.rounded_rectangle([220, 450, 470, 504], radius=10, fill=(36, 110, 220))
        d.text((300, 466), "Next", fill=(255, 255, 255), font=_font(22))
    elif kind == "payment":
        d.text((220, 128), "Payment", fill=(28, 38, 52), font=_font(26))
        d.text((220, 186), "Amount: $128.40", fill=(28, 38, 52), font=_font(23))
        d.text((220, 230), "Card: Visa •••• 7319", fill=(28, 38, 52), font=_font(23))
        d.text((220, 274), "Card holder: Alice Zhang", fill=(60, 70, 85), font=_font(19))
        d.rounded_rectangle([220, 340, 700, 388], radius=8, fill=(250, 251, 253), outline=(150, 162, 178), width=2)
        d.text((236, 352), "CVV: ***", fill=(50, 60, 75), font=_font(18))
        d.rounded_rectangle([220, 450, 470, 504], radius=10, fill=(36, 110, 220))
        d.text((304, 466), "Pay", fill=(255, 255, 255), font=_font(22))
    elif kind == "confirm":
        d.text((220, 128), "Payment successful", fill=(28, 118, 54), font=_font(26))
        d.text((220, 190), "Confirmation code: CNF-5827", fill=(28, 38, 52), font=_font(24))
        d.text((220, 236), "Order 847291 has been paid.", fill=(45, 55, 70), font=_font(21))
        d.rounded_rectangle([220, 300, 760, 356], radius=8, fill=(230, 246, 234), outline=(70, 160, 90), width=2)
        d.text((236, 316), "Receipt is ready to view.", fill=(28, 118, 54), font=_font(19))
    else:
        d.text((220, 128), "Receipt", fill=(28, 38, 52), font=_font(26))
        d.text((220, 186), "Order ID: 847291", fill=(28, 38, 52), font=_font(23))
        d.text((220, 230), "Total paid: $128.40", fill=(28, 38, 52), font=_font(23))
        d.text((220, 274), "Confirmation: CNF-5827", fill=(28, 38, 52), font=_font(23))
        d.text((220, 318), "Thank you for your purchase.", fill=(70, 80, 95), font=_font(18))
    for k in range(80):
        x = 200 + (k * 97) % (w - 280)
        y = 556 + (k * 53) % 56
        d.rectangle([x, y, x + 28, y + 9], fill=((k * 37) % 150 + 60, (k * 71) % 150 + 60, (k * 29) % 150 + 60))
    return img


def _diff_ratio(a: Image.Image, b: Image.Image) -> float:
    ga = a.convert("L").resize((64, 40))
    gb = b.convert("L").resize((64, 40))
    pa, pb = ga.tobytes(), gb.tobytes()
    return sum(1 for x, y in zip(pa, pb) if abs(x - y) > 8) / max(1, len(pa))


def _build_steps() -> list[dict[str, Any]]:
    imgs = {
        "order": _screen("order"),
        "payment": _screen("payment"),
        "confirm": _screen("confirm"),
        "receipt": _screen("receipt"),
    }
    return [
        {"i": 1, "screen": "order", "img": imgs["order"],
         "user": "[step 1] Goal: open the checkout order form.", "assistant": "Observed order form; clicked Next."},
        {"i": 2, "screen": "payment", "img": imgs["payment"],
         "user": "[step 2] Goal: open the payment page.", "assistant": "Payment page opened; prepared to pay."},
        {"i": 3, "screen": "payment", "img": imgs["payment"],
         "user": "[step 3] Goal: wait for the payment page to finish loading.", "assistant": "wait 400"},
        {"i": 4, "screen": "confirm", "img": imgs["confirm"],
         "user": "[step 4] Goal: submit the payment.", "assistant": "Clicked Pay; payment succeeded."},
        {"i": 5, "screen": "receipt", "img": imgs["receipt"],
         "user": "[step 5] Goal: open the receipt.", "assistant": "Receipt opened."},
    ]


def _policy_keep(policy: str, steps: list[dict[str, Any]]) -> list[bool]:
    n = len(steps)
    if policy == "recent1":
        return [i == n - 1 for i in range(n)]
    if policy == "recent3":
        return [i >= n - 3 for i in range(n)]
    if policy == "recent5":
        return [True] * n
    if policy == "dynamic_keyframes":
        keep: list[bool] = []
        prev: Image.Image | None = None
        for idx, st in enumerate(steps):
            changed = prev is None or _diff_ratio(prev, st["img"]) >= 0.01
            keep.append(changed or idx == n - 1)
            prev = st["img"]
        return keep
    if policy == "stage_compression":
        # pin initial frame + latest frame; archive middle steps as text summary (no visual facts)
        return [i == 0 or i == n - 1 for i in range(n)]
    raise ValueError(policy)


_QUESTION = (
    "Based on the screenshots in this conversation, answer these three facts in one short line or JSON:\n"
    "(a) What shipping address was shown on the original order form?\n"
    "(b) What card's last four digits were shown on the payment page?\n"
    "(c) What confirmation code is shown on the receipt?"
)


def _build_history(policy: str, steps: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    keep = _policy_keep(policy, steps)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a precise desktop agent assistant. Answer only from the conversation."}
    ]
    for idx, st in enumerate(steps):
        text = st["user"]
        if not keep[idx]:
            text += f"\n[archived img seq={st['i']} in history.txt]"
        content: list[dict[str, Any]] | str = text
        if keep[idx]:
            content = [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": _data_url(st["img"])}}]
        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant", "content": st["assistant"]})
    if policy == "stage_compression":
        messages.append({
            "role": "user",
            "content": "[ARCHIVED MEMORY SUMMARY] Steps 2-3: payment page opened and waited for loading. "
                       "Step 4: payment submitted successfully. Step 5: receipt opened. Full logs in history.txt.",
        })
        messages.append({"role": "assistant", "content": "Acknowledged archived summary."})
    messages.append({"role": "user", "content": _QUESTION})
    return messages, sum(1 for k in keep if k)


def _grade_answer(text: str) -> dict[str, bool]:
    low = (text or "").lower()
    return {
        "shipping_address": ("12 harbor" in low or "harbor road" in low),
        "card_last4": "7319" in low,
        "confirmation_code": "cnf-5827" in low or "cnf 5827" in low or "cnf5827" in low,
    }


POLICIES = ["recent1", "recent3", "recent5", "dynamic_keyframes", "stage_compression"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen4-max")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default=str(WORKSPACE / "reports" / "visual_history_eval_result.json"))
    ap.add_argument("--timeout", type=float, default=90.0)
    args = ap.parse_args()
    key = _load_key()
    steps = _build_steps()
    session = requests.Session()
    rows: list[dict[str, Any]] = []
    # warm-up
    try:
        cloud_chat(session, key, args.model, [{"role": "user", "content": "Reply ok"}], max_tokens=4, temperature=0.0, timeout=30)
    except Exception:
        pass
    for policy in POLICIES:
        messages, n_images = _build_history(policy, steps)
        for rep in range(args.reps):
            res = cloud_chat(session, key, args.model, messages, max_tokens=96, temperature=0.0,
                             enable_thinking=False, timeout=args.timeout)
            metrics = _usage_metrics(res.get("usage"))
            facts = _grade_answer(res.get("text", ""))
            row: dict[str, Any] = {
                "policy": policy, "rep": rep, "images": n_images,
                "error": res.get("error"), "text": (res.get("text") or "")[:240],
                "facts": facts, "all_correct": all(facts.values()),
                "ttft_ms": res.get("ttft_ms"), "total_ms": res.get("total_ms"),
                **metrics,
                "cost_cny": _cost_cny(args.model, {**metrics}),
            }
            rows.append(row)
            print(f"[{policy:17s}] rep={rep} imgs={n_images} ok={row['all_correct']} facts={facts} "
                  f"ttft={row['ttft_ms']}ms total={row['total_ms']}ms pt={row['prompt_tokens']} "
                  f"cached={row['cached_tokens']} text={row['text'][:90]!r}")

    summary: dict[str, Any] = {}
    for policy in POLICIES:
        pr = [r for r in rows if r["policy"] == policy and not r.get("error")]
        if not pr:
            summary[policy] = {"n": 0, "errors": len([r for r in rows if r["policy"] == policy])}
            continue
        n = len(pr)
        summary[policy] = {
            "n": n,
            "images": pr[0]["images"],
            "success_rate": round(sum(1 for r in pr if r["all_correct"]) / n, 3),
            "fact_accuracy": {
                k: round(sum(1 for r in pr if r["facts"][k]) / n, 3)
                for k in ("shipping_address", "card_last4", "confirmation_code")
            },
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in pr) / n, 1),
            "avg_image_tokens": round(sum(r["image_tokens"] for r in pr) / n, 1),
            "avg_cached_tokens": round(sum(r["cached_tokens"] for r in pr) / n, 1),
            "ttft_p50_ms": round(sorted(r["ttft_ms"] for r in pr if r["ttft_ms"] is not None)[n // 2], 1)
            if any(r["ttft_ms"] is not None for r in pr) else None,
            "total_p50_ms": round(sorted(r["total_ms"] for r in pr)[n // 2], 1),
            "cost_cny_per_call": round(sum(r["cost_cny"] or 0 for r in pr) / n, 6),
        }
    report = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": args.model,
        "steps": [
            {"step": s["i"], "screen": s["screen"], "user": s["user"]} for s in steps
        ],
        "question": _QUESTION,
        "summary": summary,
        "rows": rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("\n=== Visual history policy summary ===")
    for policy, it in summary.items():
        print(f"{policy:18s} {it}")
    print(f"\nreport -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
