"""Tests for P2 auto context compression (visual/key facts) + long-task memory."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from starlette.testclient import TestClient

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, ContextConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.context.task_memory import (
    TaskMemoryStore,
    extract_facts,
    redact_secrets,
)
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


def test_extract_facts_and_secret_redaction():
    text = (
        "请把地址是 12 Harbor Road 填进去，确认码是 CNF-5827，卡尾号 7319，"
        "邮箱 alice@example.com，日期 2026-12-29 下午3:30，金额 ¥128.50，"
        "电话 13800138000，链接 https://example.com/order?id=7 "
        "key sk-abcdefghijklmnop Bearer supersecrettoken123 api_key=sk-live-999"
    )
    facts = extract_facts(text)
    joined = "\n".join(facts)
    assert "address=12 Harbor Road" in facts
    assert "code=CNF-5827" in facts
    assert "card_last4=7319" in facts
    assert "email=alice@example.com" in facts
    assert any(f.startswith("date=2026-12-29") for f in facts)
    assert any(f.startswith("time=下午3:30") or f.startswith("time=3:30") for f in facts)
    assert any(f.startswith("money=") and "128.50" in f for f in facts)
    assert "phone=13800138000" in facts
    assert any(f.startswith("url=https://example.com/order") for f in facts)
    assert "serial=CNF-5827" in facts
    # Secrets are redacted and never stored as facts
    assert "sk-abcdefghijklmnop" not in joined and "[redacted]" not in joined
    assert "supersecrettoken123" not in joined and "sk-live-999" not in joined
    red = redact_secrets("api_key=sk-live-999 token sk-abcdefghijklmnop Bearer supersecrettoken123")
    assert "sk-live-999" not in red and "supersecrettoken123" not in red
    # Dedupe
    assert extract_facts("确认码是 CNF-5827 确认码是 CNF-5827") == ["code=CNF-5827", "serial=CNF-5827"]
    assert extract_facts("") == []


def test_task_memory_store_persistence_bounds_and_digest(tmp_path):
    path = tmp_path / "task_memory.json"
    store = TaskMemoryStore(path, max_tasks=3, max_facts=10)
    t1 = store.begin_task("帮我结算，地址是 12 Harbor Road", source="voice")
    assert t1["task_id"] == "t1" and t1["status"] == "active"
    store.record_step('click 320 180 -> OK', ok=True)
    store.record_step('type "CNF-5827"', ok=False, error="permission denied")
    store.record_facts("卡尾号 7319 api_key=sk-secret-12345678")
    assert store.finish_task("completed", outcome='done "确认码 CNF-5827 已下单"') is True
    assert store.finish_task("completed") is False

    # Reload from disk
    store2 = TaskMemoryStore(path, max_tasks=3, max_facts=10)
    assert store2.stats()["task_count"] == 1
    facts = [f["fact"] for f in store2.to_dict()["facts"]]
    assert "address=12 Harbor Road" in facts and "card_last4=7319" in facts
    assert any(f.startswith("serial=CNF-5827") or f == "code=CNF-5827" for f in facts)
    assert all("sk-secret" not in f for f in facts)
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 1
    digest = store2.digest()
    assert digest.startswith("[LONG-TASK MEMORY]") and "12 Harbor Road" in digest
    assert "7319" in digest and "CNF-5827" in digest
    task = store2.to_dict()["tasks"][0]
    assert task["status"] == "completed" and "click 320 180" in task["steps"][0]
    assert "ERR(permission denied)" in task["steps"][1]

    # Starting a new task marks an unfinished previous task as superseded; task cap is enforced
    store2.begin_task("first active")
    store2.begin_task("second active")
    statuses = [t["status"] for t in store2.to_dict()["tasks"]]
    assert "superseded" in statuses
    for i in range(4):
        store2.begin_task(f"task {i}")
        store2.finish_task("completed", outcome = f"done {i}")
    assert store2.stats()["task_count"] <= 3
    assert store2.stats()["fact_count"] <= 10

    store2.clear()
    assert store2.stats()["task_count"] == 0 and store2.digest() == ""
    assert TaskMemoryStore(path).stats()["task_count"] == 0


def test_memory_compaction_preserves_facts_and_task_digest():
    mem = SharedKVCacheMemory32K(
        "Immutable system prompt",
        ContextConfig(
            max_tokens=4096,
            reserve_output_tokens=512,
            evict_high_ratio=0.85,
            rollover_idle_ratio=0.80,
            evict_target_ratio=0.50,
            pin_prefix_tokens=0,
            keep_initial_frame=False,
            compact_evicted_summary=True,
            image_token_estimate=512,
        ),
    )
    mem.set_task_memory_digest_provider(
        lambda: "[LONG-TASK MEMORY]\nActive task: settle order | last steps: click 320 180 -> OK\nKey facts: card_last4=7319"
    )
    mem.append_user("请帮我结算，地址是 12 Harbor Road，确认码 CNF-5827，卡尾号 7319")
    mem.append_assistant('say "地址是 12 Harbor Road，确认码 CNF-5827"')
    assert mem.stats()["facts_kept"] >= 2
    for i in range(1, 14):
        f = ScreenFrame(jpeg_bytes=f"f{i}".encode(), width=640, height=480, seq=i)
        mem.append_user(f"Step {i} " + ("detail " * 25), frame=f)
        mem.append_assistant(f"click {i} {i}")
    stats = mem.stats()
    assert stats["has_compaction_summary"] is True and stats["evicted_turns"] > 0
    msgs = mem.messages()
    summary_msgs = [m for m in msgs if m["role"] == "user" and isinstance(m.get("content"), str)
                    and "ARCHIVED MEMORY SUMMARY" in m["content"]]
    assert summary_msgs
    text = summary_msgs[0]["content"]
    assert "[KEY FACTS" in text and "address=12 Harbor Road" in text
    assert "card_last4=7319" in text and "code=CNF-5827" in text
    assert "[LONG-TASK MEMORY]" in text and "settle order" in text
    assert stats["estimated_tokens"] <= stats["input_budget"]

    # Appending more turns after compaction remains append-only (prefix intact) until next eviction
    before = mem.messages()
    evicted = mem.append_user("follow up without facts")
    mem.append_assistant("ok")
    if not evicted:
        after = mem.messages()
        assert after[: len(before)] == before


class _TaskMemoryLLM:
    def __init__(self) -> None:
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms = 2.0

    async def stream_fast_action(self, messages):
        yield 'say "地址是 12 Harbor Road"\ndone "已记录确认码 CNF-5827"\n'

    async def reflect_low_thinking(self, messages) -> LLMCallResult:
        return LLMCallResult(
            content=json.dumps({
                "task_completed": True,
                "should_continue": False,
                "next_action_plan": "",
                "reason": "recorded address and code",
                "confidence": 0.99,
            }),
            elapsed_ms=2.0,
        )

    async def aclose(self) -> None:
        return None


def test_runtime_task_memory_records_persists_restores_and_api(tmp_path):
    cfg = AppConfig()
    cfg.vad.backend = "energy"
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = True
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    hist = HistoryStore(tmp_path / "runs", session_id="task-mem")
    rt = SkyDiveRuntime(cfg, llm=_TaskMemoryLLM(), asr=MockASR(), history=hist)
    res = asyncio.run(rt.submit_text("帮我记录地址和确认码", source="voice", wait=True))
    assert res["status"] == "completed"
    tm_stats = rt.task_memory.stats()
    assert tm_stats["task_count"] == 1 and tm_stats["active_goal"] is None
    assert "address=12 Harbor Road" in tm_stats["recent_facts"]
    assert any("CNF-5827" in f for f in tm_stats["recent_facts"])
    assert (tmp_path / "runs" / "task-mem" / "task_memory.json").is_file()

    # Restart with the same persistent session -> long-task memory digest is restored into context
    rt2 = SkyDiveRuntime(cfg, llm=_TaskMemoryLLM(), asr=MockASR(), history=HistoryStore(tmp_path / "runs", session_id="task-mem"))
    tags = [t.tag for t in rt2.memory._turns]
    assert "long_task_memory" in tags
    mem_user = next(t for t in rt2.memory._turns if t.tag == "long_task_memory")
    assert "[LONG-TASK MEMORY]" in mem_user.text and "12 Harbor Road" in mem_user.text

    # API: GET/POST /v1/memory/task + context stats/clear include task memory
    app = create_app(runtime=rt2)
    with TestClient(app) as client:
        g0 = client.get("/v1/memory/task").json()
        assert g0["ok"] is True and g0["stats"]["task_count"] == 1 and g0["digest"].startswith("[LONG-TASK MEMORY]")
        p = client.post("/v1/memory/task", json={"add_fact": "卡尾号 7319"}).json()
        assert p["ok"] is True and any("card_last4=7319" in f["fact"] for f in p["facts"])
        p2 = client.post("/v1/memory/task", json={"begin_goal": "继续长任务"}).json()
        assert p2["stats"]["active_goal"] == "继续长任务"
        p3 = client.post("/v1/memory/task", json={"finish": True, "status": "completed", "outcome": "done 长任务完成"}).json()
        assert p2["stats"]["task_count"] <= p3["stats"]["task_count"]
        ctx = client.get("/v1/context").json()
        assert "task_memory" in ctx and ctx["task_memory"]["task_count"] >= 2
        assert client.post("/v1/memory/task", json={"foo": 1}).status_code == 400
        clr = client.post("/v1/context/clear").json()
        assert clr["task_memory"]["task_count"] == 0 and clr["task_memory"]["fact_count"] == 0
        assert client.get("/v1/memory/task").json()["stats"]["task_count"] == 0
    asyncio.run(rt.aclose())
    asyncio.run(rt2.aclose())
