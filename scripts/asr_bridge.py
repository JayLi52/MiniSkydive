"""asr_bridge.py — MiniSkydive 流式 ASR ↔ 百炼实时识别桥接（Fun-ASR / Qwen3-ASR）+ 热词/上下文。

协议（与 MiniSkydive WebSocketStreamingASR / WebSocketLiveASRStream 兼容）：
  连接：ws://127.0.0.1:8090/?model=...&sample_rate=16000（一条连接 = 一段语音 = 一个云端会话）
  上行：PCM16 二进制帧… + {"type":"eof"}
  下行：{"text": "...", "is_final": false/true} / {"error": "..."}

模型路由（SKYDIVE_ASR_MODEL，默认 fun-asr-realtime）：
  · fun-asr-* / paraformer-* / qwen-audio-*：client.audio.asr.recognize（run-task 双工流式），
    支持 context 上下文增强（动态热词库注入，≤400 字，≤5 条）、language_hints、ITN/标点、强抗噪。
  · 其他（qwen3-asr-flash-realtime 等）：client.audio.realtime（realtime 会话，兼容旧行为）。

环境：DASHSCOPE_API_KEY（必选）、SKYDIVE_ASR_MODEL、SKYDIVE_ASR_REGION（默认 cn-beijing）、
      SKYDIVE_ASR_WORKSPACE（可选）、SKYDIVE_ASR_LANGUAGE（可选 language_hints）、
      SKYDIVE_ASR_HOTWORDS（默认 1：Fun-ASR context 注入）、
      SKYDIVE_ASR_MAX_SENTENCE_SILENCE（默认 5000ms，避免在 MiniSkydive 自己 VAD 切段前被云端断句）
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

import dashscope
import websockets

def _port_from_argv() -> int:
    for a in sys.argv[1:]:
        if a.isdigit():
            return int(a)
    return int(os.environ.get("SKYDIVE_ASR_BRIDGE_PORT", "8090"))


MODEL = os.environ.get("SKYDIVE_ASR_MODEL", "fun-asr-realtime")
PORT = _port_from_argv()
API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
REGION = os.environ.get("SKYDIVE_ASR_REGION", "cn-beijing")
WORKSPACE = os.environ.get("SKYDIVE_ASR_WORKSPACE", "")
LANGUAGE = os.environ.get("SKYDIVE_ASR_LANGUAGE", "").strip()
MAX_SENTENCE_SILENCE = int(os.environ.get("SKYDIVE_ASR_MAX_SENTENCE_SILENCE", "5000") or 5000)
HOTWORDS_ON = os.environ.get("SKYDIVE_ASR_HOTWORDS", "1") == "1"
DB_PATH = os.environ.get("SKYDIVE_ASR_HOTWORDS_DB") or os.path.expanduser(
    "~/Library/Application Support/Skydive-Agent/hotwords.db"
)
HOTWORD_FILE = os.environ.get("SKYDIVE_ASR_HOTWORD_FILE") or os.path.expanduser(
    "~/Library/Application Support/Skydive-Agent/asr_hotwords.txt"
)

_STOP = set(
    "的 是 我 你 他 她 然后 这个 那个 就是 可以 一个 我们 你们 什么 怎么 因为 所以 但是 而且 如果 "
    "现在 今天 明天 昨天 一下 一些 这样 那样 知道 觉得 应该 需要 "
    "okay ok yeah yep yes no uh um hm hmm ah oh hello world the and for with you this that are was but not can too"
    .split()
)
_CJK_FRAGMENTS = (
    "打开", "我说", "那个", "这个", "然后", "帮我", "点击", "输入", "不是", "就是", "现在", "可以",
    "请把", "以及", "还是", "一下", "一个", "我们", "你们", "什么", "怎么", "因为", "所以", "但是",
    "而且", "如果", "今天", "明天", "昨天", "取消", "停止", "检查", "查看", "搜索", "发送", "移动",
    "拖到", "找到", "等于", "的", "和", "是", "了", "吗", "呢", "吧", "把", "请", "我", "你", "他",
)
# Built-in domain vocabulary (platform apps + recurring technical terms); user custom terms and learned
# terms are merged with higher/lower priority in build_hotwords().
DOMAIN_HOTWORDS = [
    "Skydive", "MiniSkydive", "Claude Code", "Visual Studio Code", "PyCharm", "Xcode",
    "Chrome", "Safari", "GitHub", "Docker", "Kubernetes", "PostgreSQL", "Redis",
    "Qwen", "DeepSeek", "KV Cache", "prefill", "微信", "钉钉", "飞书", "企业微信",
    "计算器", "终端", "访达", "系统设置", "活动监视器", "截图", "剪贴板",
]


def _clean_term(t: str) -> str:
    t = (t or "").strip().strip("。，,.!?！？;；:：、~～\"'`()（）[]【】")
    return re.sub(r"\s+", " ", t)


def _valid_learned_term(t: str) -> bool:
    t = _clean_term(t)
    if len(t) < 2 or len(t) > 24:
        return False
    if t.lower() in _STOP:
        return False
    if not re.search(r"[A-Za-z]", t):
        return False  # learned terms must carry a Latin/tech token (pure CJK noise is rejected)
    if re.fullmatch(r"[0-9_.\-]+", t):
        return False
    if any(frag in t for frag in _CJK_FRAGMENTS):
        return False
    return True


def extract_terms(text: str) -> list[str]:
    """启发式抽值得记的词：英文/术语、中英混合串；过滤停用词与句子碎片。"""
    out: list[str] = []
    seen: set[str] = set()
    src = text or ""
    for m in re.findall(r"[A-Za-z][A-Za-z0-9_\-\.]{1,}", src):
        t = _clean_term(m)
        if _valid_learned_term(t) and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    for m in re.findall(r"[A-Za-z]+[\u4e00-\u9fff]+|[\u4e00-\u9fff]+[A-Za-z]+", src):
        t = _clean_term(m)
        if _valid_learned_term(t) and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def _hotword_file() -> str:
    """Resolve the personalized hotword file at call time so /v1/asr/hotwords edits apply live."""
    try:
        from skydive_agent.audio.asr_hotwords import hotword_file_path
        return str(hotword_file_path())
    except Exception:
        return os.environ.get("SKYDIVE_ASR_HOTWORD_FILE") or HOTWORD_FILE


def load_custom_hotwords() -> list[str]:
    """User hotwords from SKYDIVE_ASR_HOTWORDS_EXTRA and the optional hotword file (one/comma per line)."""
    raw: list[str] = []
    extra = os.environ.get("SKYDIVE_ASR_HOTWORDS_EXTRA", "")
    if extra:
        raw.extend(re.split(r"[,，;；\n]+", extra))
    hotword_file = _hotword_file()
    try:
        if os.path.isfile(hotword_file):
            with open(hotword_file, encoding="utf-8") as f:
                for line in f:
                    line = line.split("#", 1)[0]
                    raw.extend(re.split(r"[,，;；]+", line))
    except OSError:
        pass
    out: list[str] = []
    seen: set[str] = set()
    for x in raw:
        t = _clean_term(x)
        if not t or len(t) > 40 or t.lower() in seen:
            continue
        seen.add(t.lower())
        out.append(t)
    return out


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
                "SELECT term FROM hw ORDER BY weight DESC, last DESC LIMIT ?", (max(n * 5, 200),)).fetchall()
        out: list[str] = []
        seen: set[str] = set()
        for (raw,) in rows:
            t = _clean_term(raw)
            if not _valid_learned_term(t) or t.lower() in seen:
                continue
            seen.add(t.lower())
            out.append(t)
            if len(out) >= n:
                break
        return out


STORE = HotwordStore(DB_PATH)


def build_hotwords() -> list[str]:
    """Priority: user custom terms -> built-in domain vocabulary -> learned valid terms (deduped)."""
    if not HOTWORDS_ON:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for source in (load_custom_hotwords(), DOMAIN_HOTWORDS, STORE.top(120)):
        for x in source:
            t = _clean_term(x)
            if not t or t.lower() in seen:
                continue
            seen.add(t.lower())
            out.append(t)
    return out


def _make_client() -> dashscope.Client:
    kw = {"api_key": API_KEY, "region": REGION}
    if WORKSPACE:
        kw["workspace"] = WORKSPACE
    return dashscope.Client(**kw)


def _fun_asr_family() -> bool:
    m = MODEL.lower()
    return m.startswith(("fun-asr", "paraformer", "qwen-audio"))


def _context_messages(hotwords: list[str]) -> list[dict] | None:
    """Fun-ASR context（RAG 热词/上下文）：user input_text 消息总长 ≤400 字，最多 5 条。"""
    if not HOTWORDS_ON or not hotwords:
        return None
    parts: list[str] = []
    used = 0
    for term in hotwords:
        t = term.strip()
        if not t:
            continue
        if used + len(t) + 1 > 380:
            break
        parts.append(t)
        used += len(t) + 1
    if not parts:
        return None
    return [{"role": "user", "content": [{"type": "input_text", "text": " ".join(parts)}]}]


def _run_fun_asr(pcm_q: "queue.Queue[bytes | None]", emit, hotwords: list[str]) -> None:
    """Fun-ASR / Qwen-Audio-Streaming duplex session（一个桥接连接 = 一个云端会话）。

    内置一次透明重试：若云端连接在 final 前异常断开（偶发 APIConnectionError），
    用已缓冲的同一段音频在新会话里重放（不丢失任何已发音频）。
    """
    low = MODEL.lower()
    params: dict = {}
    if low.startswith(("fun-asr", "paraformer")):
        params["max_sentence_silence"] = MAX_SENTENCE_SILENCE
        if LANGUAGE:
            params["language_hints"] = [LANGUAGE]
    # 上下文（RAG 热词）仅 fun-asr-realtime 支持（input.context）
    ctx = _context_messages(hotwords) if low.startswith("fun-asr") else None
    inp = {"context": ctx} if ctx else None

    audio_buf = bytearray()
    buf_lock = threading.Lock()
    stop_flag = threading.Event()

    def reader():
        while True:
            item = pcm_q.get()
            if item is None:
                stop_flag.set()
                return
            with buf_lock:
                audio_buf.extend(item)

    threading.Thread(target=reader, daemon=True).start()
    client = _make_client()
    for attempt in range(2):
        st = {"t_stop": None, "partials": 0, "first_ms": None, "final": False}
        err: Exception | None = None
        t_conn = time.monotonic()
        rec = client.audio.asr.recognize(
            model=MODEL, format="pcm", sample_rate=16000, parameters=params, input=inp,
        )
        try:
            with rec:
                def sender():
                    sent = 0
                    while True:
                        with buf_lock:
                            avail = len(audio_buf) - sent
                            chunk = bytes(audio_buf[sent : sent + min(6400, avail)]) if avail > 0 else None
                        if chunk:
                            try:
                                rec.send_audio_frame(chunk)
                            except Exception:  # noqa: BLE001
                                return
                            sent += len(chunk)
                            continue
                        if stop_flag.is_set():
                            st["t_stop"] = time.monotonic()
                            try:
                                rec.stop()  # finish-task：结束输入，继续读事件到 task-finished
                            except Exception:  # noqa: BLE001
                                pass
                            return
                        time.sleep(0.01)

                th = threading.Thread(target=sender, daemon=True)
                th.start()
                for ev in rec.events():
                    header = ev.get("header") or {}
                    payload = ev.get("payload") or {}
                    if header.get("event") == "task-failed" or payload.get("status") == "FAILED" or ev.get("error"):
                        emit({"error": str(ev)[:200]})
                        break
                    out = payload.get("output") if isinstance(payload.get("output"), dict) else {}
                    sent_obj = out.get("sentence") if isinstance(out.get("sentence"), dict) else {}
                    text = (sent_obj.get("text") or "").strip()
                    if text and not sent_obj.get("heartbeat"):
                        now = time.monotonic()
                        if st["first_ms"] is None:
                            st["first_ms"] = round((now - t_conn) * 1000.0, 1)
                        is_end = bool(sent_obj.get("sentence_end") or sent_obj.get("end_time") is not None)
                        if is_end:
                            st["final"] = True
                            emit({"text": text, "is_final": True})
                            STORE.add_terms(extract_terms(text))
                            break
                        st["partials"] += 1
                        emit({"text": text, "is_final": False})
                    if header.get("event") == "task-finished":
                        break
                try:
                    if st["t_stop"] is None:
                        st["t_stop"] = time.monotonic()
                        rec.stop()
                except Exception:  # noqa: BLE001
                    pass
                th.join(timeout=3)
        except Exception as exc:  # noqa: BLE001
            err = exc
        if st["final"]:
            return
        if attempt == 0 and err is not None:
            print(f"[asr-bridge] {MODEL} retry after early close: {type(err).__name__}: {str(err)[:120]}", flush=True)
            continue
        if err is not None:
            raise err
        break
    print(f"[asr-bridge] {MODEL} session ended without final", flush=True)


def _run_qwen_realtime(pcm_q: "queue.Queue[bytes | None]", emit, hotwords: list[str]) -> None:
    """qwen3-asr-flash-realtime（realtime 协议）兼容分支。"""
    client = _make_client()
    with client.audio.realtime.connect(model=MODEL) as session:
        tp: dict = {"sample_rate": 16000, "input_audio_format": "pcm"}
        if hotwords and HOTWORDS_ON and MODEL.lower().startswith("qwen-audio"):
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


def _run_recognition(pcm_q: "queue.Queue[bytes | None]", out: asyncio.Queue, loop, hotwords: list[str]):
    """工作线程：百炼实时识别（同步 SDK），事件线程安全回填 asyncio 队列。"""
    def emit(frame):
        loop.call_soon_threadsafe(out.put_nowait, frame)

    t0 = time.monotonic()
    try:
        if _fun_asr_family():
            _run_fun_asr(pcm_q, emit, hotwords)
        else:
            _run_qwen_realtime(pcm_q, emit, hotwords)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        emit({"error": str(e)[:200]})
    finally:
        print(f"[asr-bridge] {MODEL} session closed ({(time.monotonic() - t0) * 1000:.0f}ms, hotwords={len(hotwords)})", flush=True)
        emit({"type": "_done"})


async def _handle(ws):
    loop = asyncio.get_running_loop()
    out: asyncio.Queue = asyncio.Queue()
    pcm_q: "queue.Queue[bytes | None]" = queue.Queue()
    hotwords = build_hotwords()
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
        print(f"[asr-bridge] {MODEL} on ws://127.0.0.1:{PORT} "
              f"(family={'asr' if _fun_asr_family() else 'realtime'}, hotwords={len(STORE.top())}, "
              f"max_silence={MAX_SENTENCE_SILENCE}ms, lang={LANGUAGE or 'auto'})", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
