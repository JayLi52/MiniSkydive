#!/usr/bin/env python3
"""P0-1 end-to-end client baseline: Mac -> ECS public 8001 (HTTP) / 8004 (ws_chat).

Measures real client-visible latency (includes WAN RTT ~50-70 ms) for:
  S1 short context cold / warm
  S2 ~42K long context: cold / warm / append-new-turn (+ variant with 3 real screenshots)
  S3 consecutive desktop-operation loop (8 steps, growing history + screenshot each step)
  S4 HTTP mid-decode interrupt (close stream) + follow-up TTFT
  S5 ws_chat 8004 short request + in-band cancel (CANCEL_ACK / done timing)
  S6 screenshot archive cadence/size stats (local runs/desktop/frames)

Writes JSON + Markdown summary to <repo>/reports/perf_baseline_*.
Never records API keys or prompt content beyond sizes/counts.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import statistics
import sys
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent  # MiniSkydive/
WORKSPACE = ROOT.parent


def load_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[idx]


def stat_block(vals: list[float]) -> dict:
    v = [x for x in vals if isinstance(x, (int, float))]
    if not v:
        return {"n": 0}
    return {
        "n": len(v),
        "p50": round(statistics.median(v), 1),
        "p95": round(pct(v, 0.95), 1),
        "max": round(max(v), 1),
        "mean": round(statistics.fmean(v), 1),
    }


class Bench:
    def __init__(self, env: dict[str, str], ws_url: str):
        self.base = env["SKYDIVE_API_BASE_URL"].rstrip("/")
        self.model = env["SKYDIVE_MODEL"]
        self.token = env["SKYDIVE_API_TOKEN"]
        self.ws_url = ws_url
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(180.0, connect=10.0),
            trust_env=False,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )

    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "X-SkyDive-Session-Id": "perf_baseline",
        }

    async def aclose(self) -> None:
        await self.client.aclose()

    async def count_tokens(self, messages: list[dict]) -> int:
        body = json.dumps({"model": self.model, "messages": messages}, ensure_ascii=False).encode("utf-8")
        r = await self.client.post(f"{self.base}/messages/count_tokens", headers=self.headers(), content=body, timeout=60.0)
        r.raise_for_status()
        return int(r.json().get("input_tokens") or 0)

    async def stream_chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 24,
        effort: str = "off",
        temperature: float = 0.1,
        stop_after_tokens: int | None = None,
    ) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": effort,
        }
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        res: dict = {
            "bytes": len(body),
            "ttft_ms": None,
            "headers_ms": None,
            "total_ms": None,
            "tokens_seen": 0,
            "content": "",
            "usage": None,
            "cancelled": False,
            "status": None,
            "error": None,
        }
        t0 = time.perf_counter()
        try:
            async with self.client.stream(
                "POST", f"{self.base}/chat/completions", headers=self.headers(), content=body
            ) as r:
                res["status"] = r.status_code
                res["headers_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                if r.status_code >= 400:
                    res["error"] = (await r.aread()).decode("utf-8", "replace")[:200]
                    return res
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        ev = json.loads(data)
                    except Exception:
                        continue
                    if isinstance(ev.get("usage"), dict):
                        res["usage"] = ev["usage"]
                    ch = ev.get("choices") or []
                    if ch:
                        delta = ch[0].get("delta") or {}
                        txt = delta.get("content")
                        if txt:
                            if res["ttft_ms"] is None:
                                res["ttft_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                            res["content"] += txt
                            res["tokens_seen"] += 1
                            if stop_after_tokens is not None and res["tokens_seen"] >= stop_after_tokens:
                                res["cancelled"] = True
                                break
        except Exception as exc:  # noqa: BLE001
            res["error"] = f"{type(exc).__name__}: {exc}"
        res["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return res

    async def ws_chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 24,
        cancel_after_tokens: int | None = None,
    ) -> dict:
        import websockets

        res: dict = {
            "ttft_ms": None,
            "total_ms": None,
            "tokens_seen": 0,
            "ack_ms": None,
            "done_after_cancel_ms": None,
            "cancelled": False,
            "error": None,
            "usage": None,
        }
        t0 = time.perf_counter()
        try:
            async with websockets.connect(self.ws_url, max_size=64 * 1024 * 1024, open_timeout=15) as ws:
                rid = uuid.uuid4().hex
                await ws.send(json.dumps({
                    "type": "gen", "rid": rid, "messages": messages,
                    "max_tokens": max_tokens, "reasoning_effort": "off", "stream": True, "temperature": 0.1,
                }, ensure_ascii=False))
                t_cancel = None
                while True:
                    m = json.loads(await asyncio.wait_for(ws.recv(), timeout=180))
                    t = m.get("type")
                    if t == "token" and m.get("kind") == "content":
                        if res["ttft_ms"] is None:
                            res["ttft_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                        res["tokens_seen"] += 1
                        if cancel_after_tokens and res["tokens_seen"] >= cancel_after_tokens and t_cancel is None:
                            t_cancel = time.perf_counter()
                            await ws.send(json.dumps({"type": "cancel", "rid": rid}))
                    elif t == "state" and m.get("state") == "CANCEL_ACK":
                        if t_cancel is not None and res["ack_ms"] is None:
                            res["ack_ms"] = round((time.perf_counter() - t_cancel) * 1000.0, 1)
                    elif t == "done":
                        if t_cancel is not None:
                            res["done_after_cancel_ms"] = round((time.perf_counter() - t_cancel) * 1000.0, 1)
                        res["cancelled"] = bool(m.get("cancelled"))
                        res["usage"] = m.get("usage")
                        break
                    elif t == "error":
                        res["error"] = str(m.get("text"))[:200]
                        break
        except Exception as exc:  # noqa: BLE001
            res["error"] = f"{type(exc).__name__}: {exc}"
        res["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return res


def nonce() -> str:
    return uuid.uuid4().hex[:10]


async def calibrate_long_text(bench: Bench, target: int) -> tuple[str, int]:
    line = "请检查当前屏幕上可见窗口的标题以及状态栏中的时间显示，然后确认输入框是否处于聚焦状态。"
    unit = line + "\n"
    probe = await bench.count_tokens([{"role": "user", "content": unit * 5}])
    per = max(1.0, probe / 5.0)
    n = max(1, int(target / per))
    text = unit * n
    actual = await bench.count_tokens([{"role": "user", "content": text}])
    for _ in range(3):
        if abs(actual - target) <= target * 0.015:
            break
        n = max(1, int(n * target / max(1, actual)))
        text = unit * n
        actual = await bench.count_tokens([{"role": "user", "content": text}])
    return text, actual


def pick_images() -> list[tuple[str, bytes]]:
    frames_dir = ROOT / "runs" / "desktop" / "frames"
    cands = sorted(frames_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    picked: list[tuple[str, bytes]] = []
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
        if len(picked) == 3:
            break
    return picked


def image_part(jpeg: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}}


def usage_fields(res: dict) -> dict:
    u = res.get("usage") if isinstance(res.get("usage"), dict) else {}
    d = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    return {
        "prompt_tokens": u.get("prompt_tokens"),
        "cached_tokens": d.get("cached_tokens"),
        "completion_tokens": u.get("completion_tokens"),
    }


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-tokens", type=int, default=41000)
    args = ap.parse_args()

    env = load_env_file(ROOT / ".env.local")
    ws_url = os.environ.get("SKYDIVE_WS_URL_OVERRIDE", "ws://8.160.124.134:8004")
    bench = Bench(env, ws_url)
    out: dict = {
        "meta": {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "base_url": bench.base,
            "ws_url": ws_url,
            "model": bench.model,
            "note": "client=Mac, includes WAN RTT; engine-side metrics see strata_probe_result.json",
        }
    }
    raw: dict = {}

    # ---- S1 short cold/warm ----
    print("[baseline] S1 short cold/warm", flush=True)
    s1 = {"cold": [], "warm": []}
    for i in range(5):
        msgs = [{"role": "user", "content": f"[nonce {nonce()}] Reply with the single word: pong"}]
        s1["cold"].append({**usage_fields(r := await bench.stream_chat(msgs, max_tokens=8)),
                           "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"], "headers_ms": r["headers_ms"],
                           "bytes": r["bytes"], "error": r["error"]})
        for _ in range(0):
            pass
    warm_msgs = [{"role": "user", "content": f"[nonce {nonce()}] Reply with the single word: pong"}]
    for i in range(5):
        r = await bench.stream_chat(warm_msgs, max_tokens=8)
        s1["warm"].append({**usage_fields(r), "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"],
                           "headers_ms": r["headers_ms"], "bytes": r["bytes"], "error": r["error"]})
    raw["S1_short"] = s1

    # ---- S2 long ~42K ----
    print("[baseline] S2 long ~42K (text)", flush=True)
    long_text, est_toks = await calibrate_long_text(bench, args.long_tokens)
    s2 = {"cold": [], "warm": [], "append": []}
    for i in range(3):
        n = nonce()
        u1 = {"role": "user", "content": f"[nonce {n}]\n{long_text}\n请只回复一个汉字：好"}
        r = await bench.stream_chat([{"role": "system", "content": "You are a concise assistant."}, u1], max_tokens=4)
        s2["cold"].append({**usage_fields(r), "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"],
                           "headers_ms": r["headers_ms"], "bytes": r["bytes"], "error": r["error"]})
    n_w = nonce()
    sys_msg = {"role": "system", "content": "You are a concise assistant."}
    u1w = {"role": "user", "content": f"[nonce {n_w}]\n{long_text}\n请只回复一个汉字：好"}
    r0 = await bench.stream_chat([sys_msg, u1w], max_tokens=4)
    a1 = (r0.get("content") or "好").strip()[:8] or "好"
    conv = [sys_msg, u1w, {"role": "assistant", "content": a1}]
    for i in range(3):
        r = await bench.stream_chat(conv + [{"role": "user", "content": "继续：请只回复一个汉字：行"}], max_tokens=4)
        s2["warm"].append({**usage_fields(r), "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"],
                           "headers_ms": r["headers_ms"], "bytes": r["bytes"], "error": r["error"]})
    for i in range(3):
        r = await bench.stream_chat(conv + [{"role": "user", "content": f"第{i+2}轮：请只回复一个汉字：行"}], max_tokens=4)
        s2["append"].append({**usage_fields(r), "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"],
                             "headers_ms": r["headers_ms"], "bytes": r["bytes"], "error": r["error"]})
    raw["S2_long42k"] = {"est_tokens": est_toks, **s2}

    # ---- S2b long ~42K with 3 real screenshots ----
    print("[baseline] S2b long ~42K + 3 screenshots", flush=True)
    imgs = pick_images()
    raw["S2b_images_info"] = [{"name": n, "bytes": len(b)} for n, b in imgs]
    s2b = {"cold": [], "warm": []}
    if len(imgs) >= 3:
        user_content = [
            {"type": "text", "text": f"[nonce {nonce()}]\n{long_text}\n请只描述三张截图中最明显的界面元素并只回复一个汉字：好"},
            *[image_part(b) for _, b in imgs],
        ]
        imgs_msgs = [sys_msg, {"role": "user", "content": user_content}]
        for i in range(2):
            r = await bench.stream_chat(imgs_msgs, max_tokens=4)
            s2b["cold"].append({**usage_fields(r), "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"],
                                "headers_ms": r["headers_ms"], "bytes": r["bytes"], "error": r["error"]})
        for i in range(3):
            r = await bench.stream_chat(imgs_msgs, max_tokens=4)
            s2b["warm"].append({**usage_fields(r), "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"],
                                "headers_ms": r["headers_ms"], "bytes": r["bytes"], "error": r["error"]})
    raw["S2b_long42k_images"] = s2b

    # ---- S3 consecutive desktop-op loop ----
    print("[baseline] S3 desktop-op loop (8 steps)", flush=True)
    s3_steps = []
    if imgs:
        conv3: list[dict] = [{"role": "system", "content": "You are a desktop GUI agent. Reply with short action lines only."}]
        for step in range(8):
            _, jb = imgs[step % len(imgs)]
            content = [
                {"type": "text", "text": f"[nonce {nonce() if step == 0 else ''}] Step {step+1}: inspect the screenshot and reply with one short action line."},
                image_part(jb),
            ]
            msgs = conv3 + [{"role": "user", "content": content}]
            r = await bench.stream_chat(msgs, max_tokens=24)
            reply = (r.get("content") or "noop").strip()[:64] or "noop"
            s3_steps.append({
                "step": step + 1, **usage_fields(r),
                "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"], "bytes": r["bytes"],
                "images": (step + 1) + sum(1 for m in conv3 if isinstance(m.get("content"), list)),
                "error": r["error"],
            })
            conv3 = msgs + [{"role": "assistant", "content": reply}]
    raw["S3_desktop_loop"] = s3_steps

    # ---- S4 HTTP mid-decode interrupt + follow-up ----
    print("[baseline] S4 HTTP interrupt + follow-up", flush=True)
    s4 = []
    enum_prompt = "请从 1 开始，用空格分隔连续输出数字 1 到 300，不要输出任何其他文字。"
    for i in range(4):
        r = await bench.stream_chat([{"role": "user", "content": enum_prompt}], max_tokens=200,
                                    stop_after_tokens=6)
        partial = (r.get("content") or "1 2 3").strip()[:80]
        t_follow0 = time.perf_counter()
        rf = await bench.stream_chat([
            {"role": "user", "content": enum_prompt},
            {"role": "assistant", "content": partial},
            {"role": "user", "content": "请继续输出后续数字。"},
        ], max_tokens=16)
        s4.append({
            "interrupt_ttft_ms": r["ttft_ms"],
            "interrupt_close_total_ms": r["total_ms"],
            "tokens_before_cancel": r["tokens_seen"],
            **{("follow_" + k): v for k, v in usage_fields(rf).items()},
            "follow_ttft_ms": rf["ttft_ms"],
            "follow_total_ms": rf["total_ms"],
            "error": r["error"] or rf["error"],
        })
    raw["S4_http_interrupt"] = s4

    # ---- S5 ws_chat 8004 ----
    print("[baseline] S5 ws_chat 8004", flush=True)
    s5 = {"short": [], "cancel": []}
    for i in range(3):
        r = await bench.ws_chat([{"role": "user", "content": f"[nonce {nonce()}] Reply with the single word: pong"}], max_tokens=8)
        s5["short"].append({"ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"], "error": r["error"]})
    for i in range(4):
        r = await bench.ws_chat([{"role": "user", "content": enum_prompt}], max_tokens=200, cancel_after_tokens=6)
        s5["cancel"].append({
            "ttft_ms": r["ttft_ms"], "tokens_before_cancel": r["tokens_seen"],
            "ack_ms": r["ack_ms"], "done_after_cancel_ms": r["done_after_cancel_ms"],
            "cancelled": r["cancelled"], "error": r["error"],
        })
    raw["S5_ws_8004"] = s5

    # ---- S6 screenshot archive cadence ----
    frames = sorted((ROOT / "runs" / "desktop" / "frames").glob("*.jpg"), key=lambda p: p.stat().st_mtime)
    gaps = []
    sizes = []
    for a, b in zip(frames, frames[1:]):
        gaps.append((b.stat().st_mtime - a.stat().st_mtime) * 1000.0)
        sizes.append(b.stat().st_size)
    raw["S6_screenshot_archive"] = {
        "frames": len(frames),
        "interval_ms": stat_block([g for g in gaps if 0 < g < 600000]),
        "jpeg_bytes": stat_block([float(s) for s in sizes]),
    }

    # ---- summary stats ----
    def col(rows: list[dict], key: str) -> list[float]:
        return [r[key] for r in rows if isinstance(r.get(key), (int, float))]

    summary = {
        "S1_short_cold_ttft_ms": stat_block(col(s1["cold"], "ttft_ms")),
        "S1_short_warm_ttft_ms": stat_block(col(s1["warm"], "ttft_ms")),
        "S2_long_cold_ttft_ms": stat_block(col(s2["cold"], "ttft_ms")),
        "S2_long_cold_prompt_tokens": stat_block(col(s2["cold"], "prompt_tokens")),
        "S2_long_warm_ttft_ms": stat_block(col(s2["warm"], "ttft_ms")),
        "S2_long_append_ttft_ms": stat_block(col(s2["append"], "ttft_ms")),
        "S2_long_append_cached_tokens": stat_block(col(s2["append"], "cached_tokens")),
        "S2b_images_cold_ttft_ms": stat_block(col(s2b["cold"], "ttft_ms")),
        "S2b_images_warm_ttft_ms": stat_block(col(s2b["warm"], "ttft_ms")),
        "S2b_images_prompt_tokens": stat_block(col(s2b["cold"], "prompt_tokens")),
        "S2b_images_upload_bytes": stat_block(col(s2b["cold"], "bytes")),
        "S3_desktop_step_ttft_ms": stat_block(col(s3_steps, "ttft_ms")),
        "S3_desktop_step_cached_tokens": stat_block(col(s3_steps, "cached_tokens")),
        "S3_desktop_step_prompt_tokens": stat_block(col(s3_steps, "prompt_tokens")),
        "S3_desktop_step_upload_bytes": stat_block(col(s3_steps, "bytes")),
        "S4_http_interrupt_ttft_ms": stat_block(col(s4, "interrupt_ttft_ms")),
        "S4_http_followup_ttft_ms": stat_block(col(s4, "follow_ttft_ms")),
        "S5_ws_short_ttft_ms": stat_block(col(s5["short"], "ttft_ms")),
        "S5_ws_cancel_ack_ms": stat_block(col(s5["cancel"], "ack_ms")),
        "S5_ws_cancel_done_ms": stat_block(col(s5["cancel"], "done_after_cancel_ms")),
        "S6_frame_interval_ms": raw["S6_screenshot_archive"]["interval_ms"],
        "S6_frame_jpeg_bytes": raw["S6_screenshot_archive"]["jpeg_bytes"],
    }
    out["summary"] = summary
    out["raw"] = raw

    reports = WORKSPACE / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%d_%H%M")
    jf = reports / f"perf_baseline_{ts_tag}.json"
    jf.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (reports / "perf_baseline_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# P0-1 Client Baseline (Mac -> ECS public 8001/8004)", ""]
    lines.append(f"- time: {out['meta']['ts']} | base: {bench.base} | ws: {ws_url} | model: {bench.model}")
    lines.append(f"- long text est tokens: {raw['S2_long42k']['est_tokens']}")
    lines.append("")
    lines.append("| metric | n | p50 | p95 | max | mean |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for k, v in summary.items():
        if not isinstance(v, dict) or not v:
            continue
        lines.append(f"| {k} | {v.get('n', 0)} | {v.get('p50', '')} | {v.get('p95', '')} | {v.get('max', '')} | {v.get('mean', '')} |")
    (reports / f"perf_baseline_{ts_tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    await bench.aclose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
