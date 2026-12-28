"""无头验证「执行中改口」语义：T1 任务执行途中插入 T2 新指令。

预期（对应 runtime.submit_text → stop_current(superseded_by_new_input)）：
  1. T1 先发出若干动作（证明已在执行）；
  2. T2 到达 → T1 被取消，事件 task.stopped reason=superseded_by_new_input；
  3. T1 历史不被丢弃（superseded 不写 USER STOPPED notice），T2 成为最新目标；
  4. T2 的动作体现新要求（含 REVISED-OK），而非继续 T1。

运行: .venv/bin/python scripts/test_revision.py
"""
import asyncio
import json
import time

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.cli import _make_synthetic_screen
from skydive_agent.config import load_config

T1 = "Click the Search Box, type 'first', then click the Search Button"
T2 = "Type 'REVISED-OK' into the Search Box"


async def main():
    cfg = load_config("config.toml")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.max_steps_per_task = 3
    cfg.agent.early_action_on_partial = False
    cfg.agent.reflect_mode = "smart"

    rt = SkyDiveRuntime(cfg, asr=MockASR())
    rt.update_frame(_make_synthetic_screen("Initial"), 896, 560, label="initial")

    events = []
    t0 = time.monotonic()
    rt.on_event(lambda ev: events.append((round(time.monotonic() - t0, 2), ev.type, ev.data)))

    print(f"[t] submit T1 (wait=False): {T1}", flush=True)
    await rt.submit_text(T1, wait=False)
    await asyncio.sleep(2.2)                      # 让 T1 进入执行（发出动作）
    t1_actions = [d for _, ty, d in events if ty == "action.emit"]
    print(f"[t] T1 已发出 {len(t1_actions)} 个动作，现在插入 T2: {T2}", flush=True)
    res = await rt.submit_text(T2, wait=True)     # 中途改口 → 应 supersede T1
    await rt.aclose()

    # ---- 断言 ----
    stopped = [(t, d) for t, ty, d in events if ty == "task.stopped"]
    superseded = [d for _, d in stopped if d.get("reason") == "superseded_by_new_input"]
    # T2 动作 = 最后一次 input.accepted(T2) 之后的 action.emit
    idx_t2 = max(i for i, (_, ty, d) in enumerate(events)
                 if ty == "input.accepted" and d.get("text") == T2)
    t2_raws = [d.get("raw", "") for _, ty, d in events[idx_t2:] if ty == "action.emit"]

    print("\n=== 事件时间线（节选） ===")
    for t, ty, d in events:
        if ty in ("input.accepted", "task.started", "task.stopped", "action.emit", "task.completed"):
            extra = d.get("raw") or d.get("reason") or d.get("goal") or d.get("status") or ""
            print(f"  {t:5.2f}s {ty:16} {str(extra)[:70]}")

    print("\n=== 断言 ===")
    ok = True
    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond
    check("T1 在执行中已发出动作", len(t1_actions) >= 1)
    check("T2 触发 superseded_by_new_input 打断", len(superseded) >= 1)
    check("T2 动作体现新要求 REVISED-OK", any("REVISED-OK" in r for r in t2_raws))
    check("T2 不再继续 T1 的 click Search Button", not any("Search Button" in r or "535" in r for r in t2_raws))
    print(f"\nT2 summary status={res.get('status')} steps={res.get('total_steps')}")
    print("REVISION_OK" if ok else "REVISION_FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(main()) else 1)