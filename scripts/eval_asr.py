#!/usr/bin/env python3
"""P0-2 ASR evaluation: real speech test set across bridge endpoints.

Generates a TTS speech set covering goal.md categories (中文日常/中英混合/软件名/文件名/
数字计算/技术术语/自我纠正/句中停顿/背景噪声/语音打断), streams each utterance at
real-time pace (40 ms chunks) through one or more ASR bridge endpoints, and reports
first-partial latency, final latency after speech-end, CER and key-entity accuracy.

Usage:
  .venv/bin/python scripts/eval_asr.py \
      --endpoints fun=ws://127.0.0.1:8091/,qwen3=ws://127.0.0.1:8090/ \
      --out ../reports/asr_eval_result.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets

ROOT = Path(__file__).resolve().parent.parent
WAV_DIR = ROOT.parent / "reports" / "asr_eval_wavs"

# id, text, category, keyword groups (each group: acceptable alternatives), extra options
CASES: list[dict] = [
    {"id": "zh_daily_1", "text": "打开计算器", "cat": "中文日常", "groups": [["计算器"]]},
    {"id": "zh_daily_2", "text": "帮我打开文档，然后把窗口拖到屏幕右边", "cat": "中文日常",
     "groups": [["文档"], ["窗口"], ["右边", "右侧"]]},
    {"id": "mixed_en", "text": "帮我在浏览器里搜索 MiniSkydive 的 GitHub 仓库", "cat": "中英混合",
     "groups": [["MiniSkydive", "Mini Skydive", "迷你"], ["GitHub", "github"]]},
    {"id": "app_name", "text": "打开 Visual Studio Code", "cat": "软件名称",
     "groups": [["Visual", "visual"], ["Studio", "studio"], ["Code", "code"]]},
    {"id": "file_name", "text": "把 report 2026 final 点 pdf 移动到文档文件夹", "cat": "文件名称",
     "groups": [["report"], ["pdf"], ["文档"]]},
    {"id": "calc", "text": "帮我算一下二十七乘以十三等于多少", "cat": "数字与计算",
     "groups": [["二十七", "27", "27.0"], ["十三", "13"]]},
    {"id": "tech_terms", "text": "检查一下 KV Cache 的命中率和 prefill 延迟", "cat": "专业技术术语",
     "groups": [["KV", "kv", "Cache", "cache"], ["prefill", "Pre-Fill", "预填", "Prefill"]]},
    {"id": "self_correct", "text": "打开日历，不对，打开计算器", "cat": "自我纠正",
     "groups": [["计算器"], ["不对", "不是"]]},
    {"id": "pause_mid", "text": "帮我打开设置，然后找到蓝牙", "cat": "句中停顿",
     "groups": [["设置"], ["蓝牙"]], "segments": ["帮我打开设置", "然后找到蓝牙"], "gap_ms": 450},
    {"id": "noise_zh", "text": "打开计算器", "cat": "背景噪声", "groups": [["计算器"]], "snr_db": 10.0},
    {"id": "noise_tech", "text": "检查一下 KV Cache 的命中率和 prefill 延迟", "cat": "背景噪声",
     "groups": [["KV", "kv", "Cache", "cache"], ["prefill", "Prefill", "预填"]], "snr_db": 8.0},
    {"id": "interrupt_short", "text": "停一下，取消", "cat": "语音打断", "groups": [["停", "取消"]]},
]


def _say_wav(text: str, path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["say", "-v", "Tingting", "-o", str(path), "--data-format=LEI16@16000", text], check=True)
    with wave.open(str(path)) as w:
        return w.readframes(w.getnframes())


def _synth_case(case: dict) -> bytes:
    if "segments" in case:
        parts = []
        for i, seg in enumerate(case["segments"]):
            parts.append(_say_wav(seg, WAV_DIR / f"{case['id']}_seg{i}.wav"))
            if i + 1 < len(case["segments"]):
                parts.append(b"\x00\x00" * int(16000 * case.get("gap_ms", 400) / 1000))
        pcm = b"".join(parts)
    else:
        pcm = _say_wav(case["text"], WAV_DIR / f"{case['id']}.wav")
    if case.get("snr_db") is not None:
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(arr**2))) or 1e-3
        noise = np.random.default_rng(7).normal(0.0, rms / (10 ** (case["snr_db"] / 20.0)), len(arr))
        mixed = np.clip(arr + noise, -1.0, 1.0)
        pcm = (mixed * 32767.0).astype(np.int16).tobytes()
    return pcm


async def _run_one(ws_url: str, pcm: bytes, *, rate: int = 16000, realtime: bool = True,
                   timeout: float = 25.0) -> dict:
    res = {
        "ttft_partial_ms": None, "final_after_eof_ms": None, "total_ms": None,
        "partials": 0, "final": "", "error": None, "first_text": "", "sent_eof": False,
    }
    t0 = time.perf_counter()
    step = int(rate * 0.04) * 2  # 40 ms chunks
    try:
        async with websockets.connect(ws_url, max_size=16 * 1024 * 1024, open_timeout=10) as ws:
            t_conn = time.perf_counter()
            res["connect_ms"] = round((t_conn - t0) * 1000.0, 1)
            t_eof: list[float] = []

            async def sender():
                for i in range(0, len(pcm), step):
                    await ws.send(pcm[i : i + step])
                    if realtime:
                        await asyncio.sleep(0.04)
                t_eof.append(time.perf_counter())
                res["sent_eof"] = True
                await ws.send(json.dumps({"type": "eof"}))

            async def recv():
                try:
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                        if not isinstance(raw, str):
                            continue
                        m = json.loads(raw)
                        now = time.perf_counter()
                        if m.get("error"):
                            res["error"] = str(m.get("error"))[:200]
                            return
                        text = str(m.get("text") or "").strip()
                        if not text:
                            continue
                        if m.get("is_final"):
                            res["final"] = text
                            res["final_after_eof_ms"] = round((now - (t_eof[0] if t_eof else t_conn)) * 1000.0, 1)
                            return
                        res["partials"] += 1
                        if res["ttft_partial_ms"] is None:
                            res["ttft_partial_ms"] = round((now - t_conn) * 1000.0, 1)
                            res["first_text"] = text
                except asyncio.TimeoutError:
                    res["error"] = res["error"] or "timeout waiting for final"

            s_task = asyncio.create_task(sender())
            try:
                await asyncio.wait_for(recv(), timeout=timeout + len(pcm) / 2 / rate)
            finally:
                if not s_task.done():
                    s_task.cancel()
                await asyncio.gather(s_task, return_exceptions=True)
        res["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    except Exception as exc:  # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return res


def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[\s，。！？、,.!?;:：；\"'“”‘’（）()\[\]\-—_]", "", s)
    return s


def _cer(ref: str, hyp: str) -> float:
    r, h = _norm(ref), _norm(hyp)
    if not r:
        return 0.0 if not h else 1.0
    # char-level Levenshtein
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(r)


def _entity_ok(case: dict, hyp: str) -> bool:
    n = _norm(hyp)
    return all(any(_norm(alt) in n for alt in group) for group in case.get("groups", []))


def _p(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))], 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", required=True,
                    help="comma-separated name=ws://host:port/ list, e.g. fun=ws://127.0.0.1:8091/,qwen3=ws://127.0.0.1:8090/")
    ap.add_argument("--out", default=str(ROOT.parent / "reports" / "asr_eval_result.json"))
    ap.add_argument("--fast", action="store_true", help="send audio without real-time pacing (accuracy only)")
    args = ap.parse_args()
    endpoints: list[tuple[str, str]] = []
    for item in args.endpoints.split(","):
        item = item.strip()
        if not item:
            continue
        name, url = item.split("=", 1)
        endpoints.append((name.strip(), url.strip()))

    wav_pcms = {c["id"]: _synth_case(c) for c in CASES}
    result: dict = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "fast" if args.fast else "realtime(40ms chunk pacing)",
        "cases": [{k: c[k] for k in ("id", "text", "cat", "groups")} for c in CASES],
        "endpoints": {},
    }

    async def run_all():
        for name, url in endpoints:
            rows = []
            for c in CASES:
                pcm = wav_pcms[c["id"]]
                r = await _run_one(url, pcm, realtime=not args.fast)
                hyp = r.get("final") or ""
                r.update({
                    "id": c["id"], "cat": c["cat"], "ref": c["text"],
                    "audio_ms": round(len(pcm) / 2 / 16000 * 1000.0, 1),
                    "cer": round(_cer(c["text"], hyp), 4) if hyp else None,
                    "entity_ok": _entity_ok(c, hyp) if hyp else False,
                })
                rows.append(r)
                print(f"[{name}] {c['id']:<15} partial_ms={r['ttft_partial_ms']} "
                      f"final_ms={r['final_after_eof_ms']} cer={r['cer']} entity={r['entity_ok']} "
                      f"err={r['error']} hyp={hyp!r}", flush=True)
                await asyncio.sleep(0.2)
            cers = [x["cer"] for x in rows if isinstance(x.get("cer"), (int, float))]
            firsts = [x["ttft_partial_ms"] for x in rows if isinstance(x.get("ttft_partial_ms"), (int, float))]
            finals = [x["final_after_eof_ms"] for x in rows if isinstance(x.get("final_after_eof_ms"), (int, float))]
            result["endpoints"][name] = {
                "url": url,
                "rows": rows,
                "summary": {
                    "n": len(rows),
                    "errors": sum(1 for x in rows if x.get("error")),
                    "final_empty": sum(1 for x in rows if not x.get("final")),
                    "cer_mean": round(statistics.fmean(cers), 4) if cers else None,
                    "cer_median": round(statistics.median(cers), 4) if cers else None,
                    "entity_acc": round(sum(1 for x in rows if x.get("entity_ok")) / max(1, len(rows)), 3),
                    "first_partial_ms_p50": _p(firsts, 0.5),
                    "first_partial_ms_p95": _p(firsts, 0.95),
                    "final_after_eof_ms_p50": _p(finals, 0.5),
                    "final_after_eof_ms_p95": _p(finals, 0.95),
                    "final_after_eof_ms_max": round(max(finals), 1) if finals else None,
                },
            }

    asyncio.run(run_all())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n=== summary ===")
    for name, ep in result["endpoints"].items():
        print(name, json.dumps(ep["summary"], ensure_ascii=False))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
