"""Tests for P2 voice intent prediction + speculative execution optimizations."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from skydive_agent.actions.intent import normalize_partial_key, predict_intent
from skydive_agent.actions.parser import match_instant_partial_prep
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


def test_predict_intent_kinds_and_extended_instant_targets():
    p = predict_intent("清空画笔")
    assert p.kind == "clear_overlay" and p.command is not None and p.command.verb == "clear"

    p = predict_intent("打开知乎")
    assert p.kind == "open_url" and p.command is not None
    assert p.command.args["text"] == "https://www.zhihu.com"

    # Extended safe sites and apps
    assert match_instant_partial_prep("打开微博").args["text"] == "https://weibo.com"
    assert match_instant_partial_prep("打开小红书").args["text"] == "https://www.xiaohongshu.com"
    assert match_instant_partial_prep("打开豆瓣").args["text"] == "https://www.douban.com"
    assert match_instant_partial_prep("打开腾讯视频").args["text"] == "https://v.qq.com"
    assert match_instant_partial_prep("打开爱奇艺").args["text"] == "https://www.iqiyi.com"
    assert match_instant_partial_prep("打开必应").args["text"] == "https://www.bing.com"
    assert match_instant_partial_prep("open stack overflow").args["text"] == "https://stackoverflow.com"
    for utterance, app in (
        ("打开网易云音乐", "NeteaseMusic"),
        ("打开音乐", "Music"),
        ("打开预览", "Preview"),
        ("打开活动监视器", "Activity Monitor"),
        ("打开照片", "Photos"),
        ("打开 App Store", "App Store"),
        ("打开地图", "Maps"),
        ("打开提醒事项", "Reminders"),
        ("打开钉钉", "DingTalk"),
        ("点开计算器", "Calculator"),
        ("bring up Notes", "Notes"),
    ):
        cmd = match_instant_partial_prep(utterance)
        assert cmd is not None and cmd.verb == "open_app" and cmd.args["text"] == app, utterance

    # Existing target rules & guardrails remain intact
    assert match_instant_partial_prep("打开画图") is None
    assert match_instant_partial_prep("打开高德地图导航回家", target="android").args["text"] == "Amap"
    assert match_instant_partial_prep("打开淘宝", target="windows") is None
    assert match_instant_partial_prep("打开支付宝", target="android") is None

    p = predict_intent("帮我关闭浏览器并删除邮件")
    assert p.kind == "blocked_destructive" and p.command is None and p.safe_to_speculate is False
    p = predict_intent("Send a message saying")
    assert p.kind == "blocked_destructive" and p.safe_to_speculate is False

    assert predict_intent("打开那个").kind == "open_pending"
    assert predict_intent("输入 hello world").kind == "type"
    assert predict_intent("点击右上角按钮").kind == "click"
    assert predict_intent("往下滚动").kind == "scroll"
    assert predict_intent("等一下").kind == "wait"
    assert predict_intent("告诉我今天天气").kind == "chat"
    assert predict_intent("好了").kind == "done"
    assert predict_intent("嗯嗯嗯").kind == "unknown"
    assert predict_intent("").kind == "unknown"

    assert normalize_partial_key("帮我打开浏览器，") == normalize_partial_key("帮我 打开浏览器")
    p2 = predict_intent("给我打开预览")
    assert p2.kind == "open_app" and p2.actionable and p2.command is not None
    assert p2.to_dict()["verb"] == "open_app"


class _SpecLLM:
    def __init__(self) -> None:
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms = 1.0
        self.calls = 0

    async def stream_fast_action(self, messages):
        self.calls += 1
        last = str(messages[-1].get("content", ""))
        if "partial_speech" in last:
            yield "noop\n"
        else:
            yield 'done "ok"\n'

    async def reflect_low_thinking(self, messages) -> LLMCallResult:
        return LLMCallResult(
            content=json.dumps({
                "task_completed": True,
                "should_continue": False,
                "next_action_plan": "",
                "reason": "ok",
                "confidence": 0.99,
            }),
            elapsed_ms=1.0,
        )

    async def aclose(self) -> None:
        return None


def test_speculative_optimization_skips_destructive_and_dedupes(tmp_path, monkeypatch):
    from skydive_agent.agent import runtime as runtime_mod

    perf_events: list[tuple[str, dict]] = []
    monkeypatch.setattr(runtime_mod.perf, "perf_event", lambda kind, **kw: perf_events.append((kind, kw)))

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.early_action_on_partial = True
    llm = _SpecLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), history=HistoryStore(tmp_path, session_id="spec-opt"))
    rt.update_frame(b"fakejpeg", 320, 180, label="screen")

    # 1. Destructive partial waits for final ASR with ZERO wasted fast-LLM roundtrip
    r = asyncio.run(rt.submit_partial_speech("Send a message saying", wait=True))
    assert r["status"] == "early_noop" and r["reason"] == "destructive_partial"
    assert llm.calls == 0

    # 2. Normal speculative partial runs LLM once, returns early_noop (noop -> zero memory pollution)
    r = asyncio.run(rt.submit_partial_speech("look at the", wait=True))
    assert r["status"] == "early_noop" and llm.calls == 1
    kept_before = rt.memory.stats()["kept_turns"]

    # 3. Repeated ASR revision differing only in punctuation is deduped (no extra LLM call)
    r = asyncio.run(rt.submit_partial_speech("look at the。", wait=True))
    assert r["status"] == "early_noop" and r["reason"] == "duplicate_partial"
    assert llm.calls == 1
    assert rt.memory.stats()["kept_turns"] == kept_before

    # 4. Final input resets the dedupe window; a new utterance with the same words runs again
    asyncio.run(rt.submit_text("look at the chart", source="voice", wait=True))
    calls_after_final = llm.calls
    r = asyncio.run(rt.submit_partial_speech("look at the", wait=True))
    assert r["status"] == "early_noop" and llm.calls == calls_after_final + 1

    st = rt.status()["speculative"]
    assert st["skipped"] == 1 and st["deduped"] == 1 and st["started"] >= 2 and st["noop"] >= 2
    kinds = [k for k, _ in perf_events]
    assert kinds.count("speculative.skip") == 2
    assert "speculative.start" in kinds and "speculative.end" in kinds
    asyncio.run(rt.aclose())


def test_instant_partial_records_intent_stats_and_still_zero_llm(tmp_path, monkeypatch):
    class NoLLM:
        last_usage: dict[str, Any] = {}
        last_ttft_ms = 0.0

        async def stream_fast_action(self, messages):
            raise AssertionError("instant action must not call LLM")
            yield ""

        async def reflect_low_thinking(self, messages):
            raise AssertionError("instant action must not reflect")

        async def aclose(self):
            return None

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.early_action_on_partial = True
    rt = SkyDiveRuntime(cfg, llm=NoLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="spec-instant"))
    rt.update_frame(b"fakejpeg", 320, 180, label="screen")
    res = asyncio.run(rt.submit_partial_speech("打开预览", wait=True))
    assert res["status"] == "early_acted" and res.get("instant") is True
    assert rt.status()["speculative"]["instant"] == 1
    assert rt.memory.stats()["kept_turns"] == 2
    asyncio.run(rt.aclose())
