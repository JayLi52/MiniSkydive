"""asr_bridge.py — MiniSkydive 流式 ASR ↔ 百炼 Qwen-Audio-3.1 实时识别 + 动态热词积累。

MiniSkydive 的 WebSocketStreamingASR 协议：连 ws://host:port?model=&sample_rate=&language=，
发 PCM16 二进制块 + {"type":"eof"}，收 {"text":..., "is_final":...}。

本桥接层：
  · 把 MiniSkydive 的 PCM 流转发给百炼 client.audio.realtime（append_audio）；
  · 把百炼 audio_transcription 增量/完成事件翻成 {text,is_final} 实时回传；
  · 不强制语种（中英混说自动），热词从动态积累库注入 transcription_params；
  · 每次最终转写后启发式抽词入库（英文/中英混合/专名），越用越准。

运行: DASHSCOPE_API_KEY=... .venv/bin/python scripts/asr_bridge.py [port]
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import sqlite3
import sys
import threading
import time

import websockets
import dashscope

MODEL = os.environ.get("SKYDIVE_ASR_MODEL", "qwen3-asr-flash-realtime")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SKYDIVE_ASR_BRIDGE_PORT", "8090"))
API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
REGION = os.environ.get("SKYDIVE_ASR_REGION", "cn-beijing")
WORKSPACE = os.environ.get("SKYDIVE_ASR_WORKSPACE", "")
SILENCE_MS = int(os.environ.get("SKYDIVE_ASR_SILENCE_MS", "500"))
HOTWORDS_ON = os.environ.get("SKYDIVE_ASR_HOTWORDS", "0") == "1"
DB_PATH = os.path.expanduser("~/Library/Application Support/Skydive-Agent/hotwords.db")

_STOP = set("的 是 我 你 他 她 然后 这个 那个 就是 可以 一个 我们 你们 什么 怎么 因为 所以 但是 而且 如果 现在 今天 明天 昨天 一下 一些 这样 那样 知道 觉得 应该 需要".split())


def extract_terms(text: str) -> list[str]:
    """启发式抽值得记的词：英文/术语、中英混合串。过滤停用词。"""
    terms: set[str] = set()
    for m in re.findall(r"[A-Za-z][A-Za-z0-9_\-\.]{2,}", text):
        terms.add(m)
    for m in re.findall(r"[A-Za-z]+[\u4e00-\u9fff]+|[\u4e00-\u9fff]+[A-Za-z]+", text):
        terms.add(m)
    return [t for t in terms if t.lower() not in _STOP and len(t) >= 2]


class HotwordStore:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS hw(term TEXT PRIMARY KEY, freq INTEGER, last REAL, weight REAL)")
        self.conn.commit()

    def add_terms(self, terms: list[str]):
        now = time.time()
        with self.lock:
            for t in terms:
                t = t.strip()
                if not t:
                    continue
                self.conn.execute(
                    "INSERT INTO hw(term,freq,last,weight) VALUES(?,?,?,?) "
                    "ON CONFLICT(term) DO UPDATE SET freq=freq+1, last=?, weight=weight+1",
                    (t, 1, now, 1.0, now))
            self.conn.commit()

    def top(self, n: int = 120) -> list[str]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT term FROM hw ORDER BY weight DESC, last DESC LIMIT ?", (n,)).fetchall()
        return [r[0] for r in rows]


STORE = HotwordStore(DB_PATH)


def _run_recognition(pcm_q: queue.Queue, out: asyncio.Queue, loop, hotwords: list[str]):
    """工作线程：百炼实时识别（同步 SDK），事件线程安全回填 asyncio 队列。"""
    def emit(frame):
        loop.call_soon_threadsafe(out.put_nowait, frame)
    try:
        kw = {"api_key": API_KEY, "region": REGION}
        if WORKSPACE:
            kw["workspace"] = WORKSPACE
        client = dashscope.Client(**kw)
        with client.audio.realtime.connect(model=MODEL) as session:
            tp = {"sample_rate": 16000, "input_audio_format": "pcm"}
            if hotwords and HOTWORDS_ON:
                tp["hotwords"] = hotwords
            session.update_session(
                output_modalities=["text"],
                enable_turn_detection=False,          # MiniSkydive 已 VAD 切段，手动提交
                enable_input_audio_transcription=True,
                transcription_params=tp,
            )

            def sender():
                while True:
                    chunk = pcm_q.get()
                    if chunk is None:
                        try:
                            session.commit()          # Qwen-Audio 无 end_session，commit 后读至 final 再 close
                        except Exception:  # noqa: BLE001
                            pass
                        break
                    try:
                        session.append_audio(chunk)
                    except Exception:  # noqa: BLE001
                        break
            st = threading.Thread(target=sender, daemon=True)
            st.start()
            for ev in session.events():
                t = ev.get("type", "")
                if t.endswith("transcription.completed"):
                    text = ev.get("transcript", "") or ""
                    if text:
                        emit({"text": text, "is_final": True})
                        STORE.add_terms(extract_terms(text))
                    break                              # 拿到最终转写即结束，with 退出自动 close
                elif t.endswith("transcription.text"):
                    text = (ev.get("text", "") or "") + (ev.get("stash", "") or "")
                    if text:
                        emit({"text": text, "is_final": False})
                elif t == "error":
                    emit({"error": str(ev.get("error", ev))[:200]})
                    break
            st.join(timeout=5)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc()
        emit({"error": str(e)[:200]})
    finally:
        emit({"type": "_done"})


async def _handle(ws):
    loop = asyncio.get_running_loop()
    out: asyncio.Queue = asyncio.Queue()
    pcm_q: queue.Queue = queue.Queue()
    hotwords = STORE.top()
    threading.Thread(target=_run_recognition, args=(pcm_q, out, loop, hotwords), daemon=True).start()

    async def pump():
        while True:
            m = await out.get()
            if m.get("type") == "_done":
                await ws.close()
                return
            await ws.send(json.dumps(m, ensure_ascii=False))

    pumper = asyncio.create_task(pump())
    try:
        async for raw in ws:
            if isinstance(raw, (bytes, bytearray)):
                pcm_q.put(bytes(raw))
            else:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == "eof":
                    pcm_q.put(None)
    except websockets.ConnectionClosed:
        pass
    finally:
        pcm_q.put(None)
        pumper.cancel()


async def main():
    async with websockets.serve(_handle, "127.0.0.1", PORT, max_size=32 * 1024 * 1024):
        print(f"[asr-bridge] {MODEL} on ws://127.0.0.1:{PORT} (silence={SILENCE_MS}ms, hotwords={len(STORE.top())})", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())