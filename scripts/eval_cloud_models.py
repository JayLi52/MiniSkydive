#!/usr/bin/env python3
"""P1-5 cloud model comparison vs ECS Strata Qwen4-35B.

Evaluates candidate Bailian/DashScope OpenAI-compatible multimodal models on the real MiniSkydive
task shapes with fixed test cases and deterministic grading:
  - fast_action : real system prompt + GUI screenshot -> one action (`click x y` / `say "..."` + done)
  - reflect     : lightweight post-action reflection -> strict JSON (task_completed/should_continue/next_action_plan)
  - vision_qa   : direct screenshot reading (order id / date / math expression / status banner)

Metrics per model/group: accuracy, JSON/format validity, TTFT P50, total P50/P95, prompt/cached/completion
tokens, estimated cost (CNY, published per-million-token prices; ECS self-hosted = 0).
The DashScope key is read from env/.env.local and never written to reports or logs.

Usage:
  .venv/bin/python scripts/eval_cloud_models.py \
      --models qwen4-max,qwen3.8-max,qwen3.8-flash,qwen3.7-flash,qwen3-vl-plus \
      --out ../reports/cloud_model_eval_result.json
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SKYDIVE_PERF_DISABLED", "1")  # keep benchmark traffic out of the production regression timeline

from skydive_agent.agent.prompts import build_system_prompt  # noqa: E402
from skydive_agent.config import load_config  # noqa: E402
from skydive_agent.llm.ws_client import WsDualModeLLM  # noqa: E402

DASHSCOPE_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
_FAST_OUTPUT = (
    "Emit exactly one GUI command, or stream the full sequence of screen overlay lines followed by done, "
    'or reply with `say "..."` + `done` (never output `noop` to a direct user request). No thinking or prose.'
)

# published list prices (CNY per 1M tokens): (input, output, cached_input)
PRICES: dict[str, tuple[float, float, float] | None] = {
    "qwen4-max": (10.0, 30.0, 0.5),
    "qwen3.8-max": (12.0, 36.0, 1.5),
    "qwen3.8-flash": (0.8, 2.7, 0.1),
    "qwen3.7-flash": None,
    "qwen3-vl-plus": None,
    "qwen3.5-flash": None,
    "glm-5.4": (8.0, 28.0, 2.0),
    "ecs-qwen4-35b": (0.0, 0.0, 0.0),
}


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


def _data_url(img: Image.Image, quality: int = 78) -> str:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_order_screen(state: str = "normal", w: int = 1024, h: int = 640) -> tuple[Image.Image, dict[str, tuple[int, int, int, int]]]:
    """Synthetic admin screen; returns image + named rects (x0,y0,x1,y1) for grading."""
    img = Image.new("RGB", (w, h), (237, 241, 246))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 54], fill=(30, 44, 64))
    d.text((24, 15), "Orders — Admin Console", fill=(240, 245, 250), font=_font(22))
    d.rectangle([0, 54, 200, h], fill=(222, 228, 236))
    for i, item in enumerate(("Dashboard", "Orders", "Customers", "Settings")):
        d.text((22, 86 + i * 44), item, fill=(45, 55, 70), font=_font(19))
    d.rounded_rectangle([250, 96, w - 70, 548], radius=14, fill=(255, 255, 255), outline=(188, 196, 208), width=2)
    d.text((280, 122), "Order details", fill=(28, 38, 52), font=_font(26))
    d.text((280, 172), "Order ID: 847291", fill=(28, 38, 52), font=_font(23))
    d.text((280, 210), "Status: Ready for shipment", fill=(36, 116, 68), font=_font(19))
    d.text((280, 242), "Items: 3   ·   Total: $128.40", fill=(55, 65, 80), font=_font(19))
    # customer name input field
    field = (280, 286, 620, 332)
    d.text((280, 266), "Customer Name", fill=(70, 80, 95), font=_font(16))
    d.rounded_rectangle(field, radius=8, fill=(250, 251, 253), outline=(150, 162, 178), width=2)
    d.text((296, 298), "Alice Zhang", fill=(40, 48, 60), font=_font(19))
    # error/saved banner
    if state == "error":
        d.rounded_rectangle([280, 356, 760, 404], radius=8, fill=(253, 232, 232), outline=(220, 90, 90), width=2)
        d.text((296, 368), "Payment failed. Please retry.", fill=(178, 34, 34), font=_font(19))
    elif state == "saved":
        d.rounded_rectangle([280, 356, 760, 404], radius=8, fill=(230, 246, 234), outline=(70, 160, 90), width=2)
        d.text((296, 368), "Changes saved successfully", fill=(28, 118, 54), font=_font(19))
    else:
        d.text((280, 368), "Changes take effect immediately.", fill=(110, 120, 135), font=_font(16))
    # apply button
    button = (280, 430, 560, 486)
    d.rounded_rectangle(button, radius=10, fill=(36, 110, 220))
    d.text((322, 447), "Apply Changes", fill=(255, 255, 255), font=_font(22))
    for k in range(80):
        x = 240 + (k * 97) % (w - 300)
        y = 560 + (k * 53) % 60
        d.rectangle([x, y, x + 30, y + 9], fill=((k * 37) % 160 + 60, (k * 71) % 160 + 60, (k * 29) % 160 + 60))
    return img, {"field": field, "button": button}


def _load_cases() -> dict[str, list[dict[str, Any]]]:
    real_path = WORKSPACE / "assets" / "desktop_initial.jpg"
    real_img = Image.open(real_path).convert("RGB") if real_path.exists() else None
    if real_img is not None:
        real_url = "data:image/jpeg;base64," + base64.b64encode(real_path.read_bytes()).decode("ascii")
        real_dims = (real_img.width, real_img.height)
    else:
        real_url, real_dims = "", (0, 0)
    normal_img, rects = render_order_screen("normal")
    saved_img, _ = render_order_screen("saved")
    error_img, _ = render_order_screen("error")
    normal_url = _data_url(normal_img)
    saved_url = _data_url(saved_img)
    error_url = _data_url(error_img)

    fast = [
        {
            "id": "click_answer_box", "goal": "点击第 1 题（24 x 17）的答案输入框，让它获得焦点。",
            "image": real_url, "w": real_dims[0], "h": real_dims[1],
            "expect": {"type": "click", "rect": (265, 245, 505, 297)},
        },
        {
            "id": "click_calc_8", "goal": "在计算器上点击数字 8 按钮。",
            "image": real_url, "w": real_dims[0], "h": real_dims[1],
            "expect": {"type": "click", "rect": (615, 272, 700, 355)},
        },
        {
            "id": "say_math_expr", "goal": "第 1 题的算式是什么？请直接用 say \"...\" 回答。",
            "image": real_url, "w": real_dims[0], "h": real_dims[1],
            "expect": {"type": "say", "contains": ["24", "17"]},
        },
        {
            "id": "synth_click_apply", "goal": "点击页面上的 Apply Changes 按钮。",
            "image": normal_url, "w": 1024, "h": 640,
            "expect": {"type": "click", "rect": rects["button"]},
        },
        {
            "id": "synth_click_field", "goal": "点击 Customer Name 输入框，让它获得焦点。",
            "image": normal_url, "w": 1024, "h": 640,
            "expect": {"type": "click", "rect": rects["field"]},
        },
        {
            "id": "synth_say_order", "goal": "页面上的订单号是多少？请直接用 say \"...\" 回答。",
            "image": normal_url, "w": 1024, "h": 640,
            "expect": {"type": "say", "contains": ["847291"]},
        },
    ]
    reflect = [
        {
            "id": "reflect_done", "goal": "点击 Apply Changes 按钮以保存修改。", "step": 1,
            "actions": '- click 420 458  (ok, 35ms)',
            "image": saved_url, "w": 1024, "h": 640,
            "expect": {"task_completed": True, "should_continue": False},
        },
        {
            "id": "reflect_failed_action", "goal": "点击 Apply Changes 按钮以保存修改。", "step": 1,
            "actions": '- click 420 458  (FAILED: element not found)',
            "image": normal_url, "w": 1024, "h": 640,
            "expect": {"task_completed": False, "should_continue": True},
        },
        {
            "id": "reflect_visual_error", "goal": "点击 Apply Changes 按钮以保存修改。", "step": 1,
            "actions": '- click 420 458  (ok, 38ms)',
            "image": error_url, "w": 1024, "h": 640,
            "expect": {"task_completed": False, "should_continue": True},
        },
        {
            "id": "reflect_unchanged_screen", "goal": "在 Customer Name 输入框输入 Bob。", "step": 1,
            "actions": '- click 450 309  (ok, 30ms)\n- type "Bob"  (ok, 12ms)',
            "image": normal_url, "w": 1024, "h": 640,
            "expect": {"task_completed": False, "should_continue": True},
        },
    ]
    vision = [
        {
            "id": "vision_order_id", "question": "What is the Order ID shown on the screen? Reply with the digits only.",
            "image": normal_url, "expect_contains": ["847291"],
        },
        {
            "id": "vision_worksheet_date", "question": "What date is written on the worksheet? Reply with the date.",
            "image": real_url, "expect_contains": ["2026-12-24", "2026/12/24", "12-24", "12/24"],
        },
        {
            "id": "vision_math_problem", "question": "What is the first math problem on the worksheet? Reply with the expression.",
            "image": real_url, "expect_contains": ["24"],
        },
        {
            "id": "vision_banner_status", "question": "What red error banner is shown? Reply with the exact message.",
            "image": error_url, "expect_contains": ["payment failed"],
        },
    ]
    return {"fast_action": fast, "reflect": reflect, "vision_qa": vision}


def _extract_say(line: str) -> str:
    m = re.search(r'say\s*["“”\']([^"“”\']+)["“”\']', line, re.I)
    if m:
        return m.group(1)
    return line


def _grade_fast(text: str, expect: dict[str, Any]) -> tuple[bool, bool]:
    """Return (task_ok, format_ok) for one fast-action response."""
    lines = [ln.strip(" `>*-\t") for ln in (text or "").splitlines() if ln.strip(" `>*-\t")]
    verbs = {"click", "double_click", "right_click", "move", "scroll", "type", "press", "hotkey", "wait",
             "open_app", "open_url", "say", "done", "noop", "escalate", "run_bash", "recall_history",
             "pen", "marker", "label", "caption", "clear"}
    format_ok = bool(lines) and all(re.match(r"^[a-z_]+(?:\s|\(|$)", ln.lower()) for ln in lines[:3])
    etype = expect.get("type")
    ok = False
    if etype == "click":
        x0, y0, x1, y1 = expect["rect"]
        for ln in lines:
            m = re.search(r"\b(?:click|double_click|right_click)\D+(\d+)[,\s]+(\d+)", ln, re.I)
            if m:
                x, y = int(m.group(1)), int(m.group(2))
                if x0 <= x <= x1 and y0 <= y <= y1:
                    ok = True
                    break
    elif etype == "say":
        for ln in lines:
            if re.match(r"^say\b", ln, re.I):
                said = _extract_say(ln).lower()
                if all(c.lower() in said for c in expect.get("contains", [])):
                    ok = True
                    break
    return ok, format_ok


def _parse_json_obj(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
    try:
        obj = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return None
    return obj if isinstance(obj, dict) else None


def _grade_reflect(text: str, expect: dict[str, Any]) -> tuple[bool, bool, str]:
    obj = _parse_json_obj(text)
    if obj is None:
        return False, False, "invalid_json"
    tc = obj.get("task_completed")
    sc = obj.get("should_continue")
    plan = obj.get("next_action_plan")
    json_ok = isinstance(tc, bool) and isinstance(sc, bool) and isinstance(plan, str)
    ok = json_ok and tc == expect["task_completed"] and sc == expect["should_continue"]
    if ok and sc:
        ok = bool(plan.strip())
    return ok, json_ok, ("" if ok else f"got tc={tc} sc={sc} plan={str(plan)[:80]!r}")


def _load_key() -> str:
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        envp = ROOT / ".env.local"
        if envp.exists():
            for line in envp.read_text().splitlines():
                if line.startswith("DASHSCOPE_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not key:
        raise SystemExit("DASHSCOPE_API_KEY not set (env or .env.local)")
    return key


def _usage_metrics(usage: dict[str, Any] | None) -> dict[str, Any]:
    u = usage if isinstance(usage, dict) else {}
    pt = int(u.get("prompt_tokens") or 0)
    ct = int(u.get("completion_tokens") or 0)
    pd = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    cd = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
    return {
        "prompt_tokens": pt,
        "cached_tokens": int(pd.get("cached_tokens") or 0),
        "image_tokens": int(pd.get("image_tokens") or 0),
        "completion_tokens": ct,
        "reasoning_tokens": int(cd.get("reasoning_tokens") or 0),
    }


def _cost_cny(model: str, m: dict[str, Any]) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    pin, pout, pcache = price
    cached = min(m.get("cached_tokens") or 0, m.get("prompt_tokens") or 0)
    uncached = max(0, (m.get("prompt_tokens") or 0) - cached)
    return round(uncached / 1e6 * pin + cached / 1e6 * pcache + (m.get("completion_tokens") or 0) / 1e6 * pout, 6)


def cloud_chat(
    session: requests.Session,
    key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    enable_thinking: bool = False,
    timeout: float = 60.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "enable_thinking": enable_thinking,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first_at: float | None = None
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] | None = None
    try:
        with session.post(
            DASHSCOPE_BASE,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
            timeout=timeout,
            stream=True,
        ) as r:
            if r.status_code != 200:
                body = r.text[:240].replace(key, "<key>")
                return {"error": f"HTTP {r.status_code}: {body}", "ttft_ms": None, "total_ms": round((time.perf_counter() - t0) * 1000, 1)}
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except Exception:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    if first_at is None:
                        first_at = time.perf_counter()
                    text_parts.append(content)
                rc = delta.get("reasoning_content")
                if rc:
                    reasoning_parts.append(rc)
        total_ms = (time.perf_counter() - t0) * 1000.0
        ttft_ms = ((first_at - t0) * 1000.0) if first_at is not None else None
        return {
            "error": None,
            "text": "".join(text_parts).strip(),
            "reasoning": "".join(reasoning_parts).strip(),
            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
            "total_ms": round(total_ms, 1),
            "usage": usage,
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}", "ttft_ms": None, "total_ms": round((time.perf_counter() - t0) * 1000, 1)}


def _build_messages(group: str, case: dict[str, Any], sys_prompt: str) -> tuple[list[dict[str, Any]], int, float]:
    if group == "fast_action":
        user_text = (
            f"[MODE: FAST_ACTION]\nGoal: {case['goal']}\n"
            f"Screenshot: {case['w']}x{case['h']} (pixel coordinates X in 0..{case['w']}, Y in 0..{case['h']}).\n"
            f"Step: 1/{36}\nExecute the next action.\n{_FAST_OUTPUT}"
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": case["image"]}},
            ]},
        ]
        return messages, 64, 0.0
    if group == "reflect":
        user_text = (
            "[MODE: LOW_THINK_REFLECT]\n"
            f"Timestamp: 2026-12-29 12:00:00\nGoal: {case['goal']}\nCompleted step: {case['step']}\n"
            f"Actions executed:\n{case['actions']}\n"
            f"Post-action screenshot seq=1 ({case['w']}x{case['h']} px; pixel coordinates X in 0..{case['w']}, Y in 0..{case['h']}) "
            "captured now.\n\n"
            "Critically verify from the screenshot whether the ENTIRE goal (including visual quality and completeness) is truly achieved. "
            "Otherwise write a clear ordered milestone plan in next_action_plan (with exact pixel coordinates for the immediate next step). "
            "Return strict JSON with exact keys: task_completed, should_continue, next_action_plan."
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": case["image"]}},
            ]},
        ]
        return messages, 384, 0.1
    # vision_qa
    messages = [
        {"role": "system", "content": "You are a precise vision assistant. Answer concisely."},
        {"role": "user", "content": [
            {"type": "text", "text": case["question"]},
            {"type": "image_url", "image_url": {"url": case["image"]}},
        ]},
    ]
    return messages, 32, 0.0


def _grade_vision(text: str, case: dict[str, Any]) -> bool:
    low = (text or "").lower()
    return any(needle.lower() in low for needle in case["expect_contains"])


async def _run_ecs_cases(cases: dict[str, list[dict[str, Any]]], sys_prompt: str) -> list[dict[str, Any]]:
    """Evaluate ECS Qwen4-35B over WS chat (stateless, one persistent connection)."""
    rows: list[dict[str, Any]] = []
    model = "ecs-qwen4-35b"
    cfg = load_config(str(ROOT / "config.toml"))
    cfg.llm.transport = "ws"
    cfg.llm.ws_url = os.environ.get("SKYDIVE_ECS_WS_URL", "ws://8.160.124.134:8004")
    llm = WsDualModeLLM(cfg.llm, session_id="eval_warmup")
    try:
        # connectivity + warm-up check; raises -> caller records ECS unavailable
        async for _c in llm.stream_fast_action([{"role": "user", "content": "Reply ok"}]):
            pass
        for group, group_cases in cases.items():
            for case in group_cases:
                messages, max_tokens, temp = _build_messages(group, case, sys_prompt)
                cfg.llm.action_max_tokens = max_tokens
                cfg.llm.action_temperature = temp
                llm.for_session(f"eval_{case['id']}")
                t0 = time.perf_counter()
                parts: list[str] = []
                err: str | None = None
                try:
                    async for chunk in llm.stream_fast_action(messages):
                        parts.append(chunk)
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {str(exc)[:160]}"
                text = "".join(parts).strip()
                usage = llm.last_usage if isinstance(llm.last_usage, dict) else {}
                metrics = _usage_metrics(usage)
                row: dict[str, Any] = {
                    "model": model, "group": group, "case": case["id"], "error": err,
                    "text": text[:240],
                    "ttft_ms": round(llm.last_ttft_ms, 1) if llm.last_ttft_ms is not None else None,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    **metrics,
                }
                if err:
                    row["ok"] = False
                elif group == "fast_action":
                    ok, fmt = _grade_fast(text, case["expect"])
                    row.update(ok=ok, format_ok=fmt)
                elif group == "reflect":
                    ok, json_ok, why = _grade_reflect(text, case["expect"])
                    row.update(ok=ok, json_ok=json_ok, note=why)
                else:
                    row["ok"] = _grade_vision(text, case)
                row["cost_cny"] = _cost_cny(model, row)
                rows.append(row)
    finally:
        try:
            await llm.aclose()
        except Exception:
            pass
    return rows


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(s[idx], 1)


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    groups = ["fast_action", "reflect", "vision_qa"]
    for model in sorted({r["model"] for r in rows}):
        mrows = [r for r in rows if r["model"] == model]
        out[model] = {}
        for g in groups:
            gr = [r for r in mrows if r["group"] == g and not r.get("error")]
            all_g = [r for r in mrows if r["group"] == g]
            n = len(all_g)
            if n == 0:
                continue
            ttfts = [r["ttft_ms"] for r in gr if r.get("ttft_ms") is not None]
            totals = [r["total_ms"] for r in gr if r.get("total_ms") is not None]
            costs = [r["cost_cny"] for r in gr if r.get("cost_cny") is not None]
            item = {
                "n": n,
                "errors": sum(1 for r in all_g if r.get("error")),
                "accuracy": round(sum(1 for r in gr if r.get("ok")) / max(1, len(gr)), 3) if gr else 0.0,
                "ttft_p50_ms": _pct(ttfts, 0.5),
                "total_p50_ms": _pct(totals, 0.5),
                "total_p95_ms": _pct(totals, 0.95),
                "avg_prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in gr) / max(1, len(gr)), 1) if gr else None,
                "avg_cached_tokens": round(sum(r.get("cached_tokens") or 0 for r in gr) / max(1, len(gr)), 1) if gr else None,
                "avg_completion_tokens": round(sum(r.get("completion_tokens") or 0 for r in gr) / max(1, len(gr)), 1) if gr else None,
                "cost_cny_total": round(sum(costs), 6) if costs else None,
            }
            if g == "reflect":
                item["json_valid_rate"] = round(sum(1 for r in gr if r.get("json_ok")) / max(1, len(gr)), 3) if gr else 0.0
            if g == "fast_action":
                item["format_rate"] = round(sum(1 for r in gr if r.get("format_ok")) / max(1, len(gr)), 3) if gr else 0.0
            out[model][g] = item
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen4-max,qwen3.8-max,qwen3.8-flash,qwen3.7-flash,qwen3-vl-plus")
    ap.add_argument("--no-ecs", action="store_true")
    ap.add_argument("--out", default=str(WORKSPACE / "reports" / "cloud_model_eval_result.json"))
    ap.add_argument("--timeout", type=float, default=90.0)
    args = ap.parse_args()

    key = _load_key()
    sys_prompt = build_system_prompt("macos")
    cases = _load_cases()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    print(f"models={models} cases={{{', '.join(f'{k}: {len(v)}' for k, v in cases.items())}}} sys_prompt_chars={len(sys_prompt)}")
    rows: list[dict[str, Any]] = []
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)

    for model in models:
        # warm-up (connection + DNS + model load side channel); not recorded
        try:
            cloud_chat(session, key, model, [{"role": "user", "content": "Reply ok"}], max_tokens=4, temperature=0.0, timeout=30)
        except Exception:
            pass
        for group, group_cases in cases.items():
            for case in group_cases:
                messages, max_tokens, temp = _build_messages(group, case, sys_prompt)
                res = cloud_chat(session, key, model, messages, max_tokens=max_tokens, temperature=temp,
                                 enable_thinking=False, timeout=args.timeout)
                row: dict[str, Any] = {
                    "model": model, "group": group, "case": case["id"],
                    "error": res.get("error"),
                    "text": (res.get("text") or "")[:240],
                    "ttft_ms": res.get("ttft_ms"),
                    "total_ms": res.get("total_ms"),
                    **_usage_metrics(res.get("usage")),
                }
                if row["error"]:
                    row.update(ok=False)
                elif group == "fast_action":
                    ok, fmt = _grade_fast(res.get("text", ""), case["expect"])
                    row.update(ok=ok, format_ok=fmt)
                elif group == "reflect":
                    ok, json_ok, why = _grade_reflect(res.get("text", ""), case["expect"])
                    row.update(ok=ok, json_ok=json_ok, note=why)
                else:
                    row["ok"] = _grade_vision(res.get("text", ""), case)
                row["cost_cny"] = _cost_cny(model, row)
                rows.append(row)
                flag = "OK " if row.get("ok") else "FAIL"
                print(f"[{flag}] {model:16s} {group:11s} {case['id']:24s} ttft={str(row['ttft_ms']):>7s}ms "
                      f"total={str(row['total_ms']):>7s}ms pt={row['prompt_tokens']} ct={row['completion_tokens']} "
                      f"text={row['text'][:50]!r}")

    ecs_error = None
    if not args.no_ecs:
        try:
            ecs_rows = asyncio_run(_run_ecs_cases(cases, sys_prompt))
            rows.extend(ecs_rows)
            for r in ecs_rows:
                flag = "OK " if r.get("ok") else "FAIL"
                print(f"[{flag}] {r['model']:16s} {r['group']:11s} {r['case']:24s} ttft={str(r['ttft_ms']):>7s}ms "
                      f"total={str(r['total_ms']):>7s}ms pt={r['prompt_tokens']} ct={r['completion_tokens']} "
                      f"text={r['text'][:50]!r}")
        except Exception as exc:  # noqa: BLE001
            ecs_error = f"{type(exc).__name__}: {exc}"
            print(f"ECS evaluation skipped/failed: {ecs_error}")

    summary = _summarize(rows)
    report = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dashscope_endpoint": "compatible-mode/v1/chat/completions",
        "price_table_cny_per_million": {k: v for k, v in PRICES.items() if v is not None},
        "ecs_error": ecs_error,
        "ecs_ws_url": os.environ.get("SKYDIVE_ECS_WS_URL", "ws://8.160.124.134:8004"),
        "cases": {g: [c["id"] for c in cs] for g, cs in cases.items()},
        "summary": summary,
        "rows": rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("\n=== Summary ===")
    for model, groups in summary.items():
        print(f"\n{model}")
        for g, it in groups.items():
            print(f"  {g:11s} n={it['n']} acc={it['accuracy']:.2f} ttft_p50={it['ttft_p50_ms']}ms "
                  f"total_p50={it['total_p50_ms']}ms total_p95={it['total_p95_ms']}ms "
                  f"prompt={it['avg_prompt_tokens']} cached={it['avg_cached_tokens']} comp={it['avg_completion_tokens']} "
                  f"cost={it['cost_cny_total']} "
                  + (f"json_ok={it.get('json_valid_rate')} " if 'json_valid_rate' in it else "")
                  + (f"format={it.get('format_rate')}" if 'format_rate' in it else ""))
    print(f"\nreport -> {out_path}")
    return 0


def asyncio_run(coro):
    import asyncio
    return asyncio.run(coro)


if __name__ == "__main__":
    raise SystemExit(main())
