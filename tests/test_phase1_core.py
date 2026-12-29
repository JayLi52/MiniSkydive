"""Phase 1 tests: effect/evidence, semantic signatures, safety policy, interjections, trajectory, Strata metrics."""
from __future__ import annotations

import asyncio
import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from skydive_agent.actions import ax_probe
from skydive_agent.actions.effects import (
    assess_effect,
    has_confirmed_gui_evidence,
    normalize_action_signature,
    step_signature,
)
from skydive_agent.actions.interjections import (
    CANCEL,
    CORRECTION,
    FALSE_TRIGGER,
    NEW_TASK,
    SUPPLEMENT,
    build_continuation_note,
    classify_interjection,
)
from skydive_agent.actions.safety_policy import classify_action, classify_bash_command
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.llm.strata_metrics import build_strata_metrics
from skydive_agent.trajectory import TrajectoryRecorder
from skydive_agent.types import (
    ActionCommand,
    ActionResult,
    EFFECT_CONFIRMED,
    EFFECT_DISPATCHED,
    EFFECT_ERROR,
    EFFECT_UNVERIFIABLE,
    EFFECT_VISIBLE_CHANGE,
    ScreenFrame,
)


# --------------------------------------------------------------------------- effects
def _cmd(verb: str, **args: Any) -> ActionCommand:
    raw = verb + ((" " + " ".join(str(v) for v in args.values())) if args else "")
    return ActionCommand(verb=verb, args=args, raw=raw)


def _ok(verb: str, **args: Any) -> ActionResult:
    return ActionResult(command=_cmd(verb, **args), ok=True, elapsed_ms=1.0)


def _ax(label: str, *, role: str = "AXButton", value: str | None = None, secure: bool = False) -> dict[str, Any]:
    return {
        "ok": True,
        "app": {"pid": 1, "name": "Test", "bundle_id": "test"},
        "window_title": "Win",
        "focus_label": label,
        "element": {"role": role, "subrole": None, "title": None, "description": None,
                    "value": value, "placeholder": None, "secure": secure, "enabled": True,
                    "value_len": len(value) if value is not None else None},
    }


def test_effect_states_strict():
    assert assess_effect(ActionResult(command=_cmd("click", x=1, y=2), ok=False, error="boom")).effect == EFFECT_ERROR
    assert assess_effect(_ok("say", text="hi")).effect == EFFECT_CONFIRMED
    assert assess_effect(_ok("done", text="ok")).effect == EFFECT_CONFIRMED
    assert assess_effect(_ok("pen", points=[[1, 2], [3, 4]])).effect == EFFECT_CONFIRMED
    assert assess_effect(_ok("wait", ms=100)).effect == EFFECT_DISPATCHED
    # screenshot change only -> visible_change (indirect)
    r = assess_effect(_ok("click", x=10, y=20), visual_diff=0.2)
    assert r.effect == EFFECT_VISIBLE_CHANGE
    assert r.evidence["visual_diff"] == 0.2
    # no visible change & no readback -> unverifiable
    r2 = assess_effect(_ok("click", x=10, y=20), visual_diff=0.0)
    assert r2.effect == EFFECT_UNVERIFIABLE
    # stale post frame with no readback -> unverifiable
    r3 = assess_effect(_ok("click", x=10, y=20), visual_diff=0.2, fresh=False)
    assert r3.effect == EFFECT_UNVERIFIABLE


def test_effect_ax_focus_confirms_click_and_type_value_confirms():
    r = assess_effect(_ok("click", x=10, y=20), visual_diff=0.0,
                      ax_before=_ax("A|Win|AXButton"), ax_after=_ax("B|Win|AXButton"))
    assert r.effect == EFFECT_CONFIRMED
    assert r.evidence["readback"] == "ax_focus_changed"

    r_type = assess_effect(
        _ok("type", text="hello world"),
        visual_diff=0.0,
        ax_before=_ax("A|Win|AXTextArea|val=''", role="AXTextArea", value=""),
        ax_after=_ax("A|Win|AXTextArea|val='hello world'", role="AXTextArea", value="hello world"),
    )
    assert r_type.effect == EFFECT_CONFIRMED
    assert r_type.evidence["readback"] == "ax_value"

    r_secure = assess_effect(
        _ok("type", text="secret"),
        visual_diff=0.0,
        ax_before=_ax("A|Secure", role="AXTextField", value="", secure=True),
        ax_after=_ax("A|Secure", role="AXTextField", value="secret", secure=True),
    )
    assert r_secure.effect == EFFECT_UNVERIFIABLE


def test_effect_open_app_confirms_via_running_app():
    r = assess_effect(_ok("open_app", text="Calculator"), app_running={"Calculator": True})
    assert r.effect == EFFECT_CONFIRMED
    assert r.evidence["readback"] == "nsrunningapplication"
    r2 = assess_effect(_ok("open_app", text="Calculator"), app_running={"Calculator": False})
    assert r2.effect == EFFECT_UNVERIFIABLE


def test_has_confirmed_gui_evidence_requires_all_gui_confirmed():
    click_v = assess_effect(_ok("click", x=1, y=1), visual_diff=0.2)  # visible_change only
    done = assess_effect(_ok("done", text="ok"))
    assert not has_confirmed_gui_evidence([click_v, done])
    click_c = assess_effect(_ok("click", x=1, y=1), ax_before=_ax("A"), ax_after=_ax("B"))
    assert has_confirmed_gui_evidence([click_c, done])
    # pure answer (no GUI actions) is not "confirmed GUI evidence"
    assert not has_confirmed_gui_evidence([assess_effect(_ok("say", text="hi")), done])


# --------------------------------------------------------------------------- signatures
def test_semantic_signature_normalization():
    a = normalize_action_signature(_cmd("click", x=100, y=200))
    b = normalize_action_signature(_cmd("click", x=101, y=199))
    c = normalize_action_signature(_cmd("click", x=400, y=200))
    assert a == b
    assert a != c
    assert normalize_action_signature(_cmd("type", text=" Hello   World ")) == "type:hello world"
    assert normalize_action_signature(_cmd("scroll", x=10, y=10, dx=0, dy=-120)) == "scroll:1,1:0-"
    s1 = step_signature([_ok("click", x=100, y=200)])
    s2 = step_signature([_ok("click", x=101, y=199)])
    assert s1 == s2


# --------------------------------------------------------------------------- safety policy
def test_safety_policy_tiers():
    assert classify_action(_cmd("click", x=1, y=2)).outcome == "allow"
    assert classify_action(_cmd("type", text="hello")).outcome == "allow"
    assert classify_action(_cmd("type", text="my password is hunter2")).outcome == "confirm"
    assert classify_bash_command("ls -la").outcome == "allow"
    assert classify_bash_command("cat history.txt | grep foo").outcome == "allow"
    assert classify_bash_command("rm /tmp/x.txt").outcome == "confirm"
    assert classify_bash_command("git push origin main").outcome == "confirm"
    # routine file writes in ordinary folders stay smooth (allow); sensitive targets need confirm
    assert classify_bash_command("echo hi > /tmp/x").outcome == "allow"
    assert classify_bash_command("cp a.txt b.txt").outcome == "allow"
    assert classify_bash_command("echo x > /etc/hosts").outcome == "confirm"
    assert classify_bash_command("cp a /System/Library/x").outcome == "confirm"
    assert classify_bash_command("rm -rf ~").outcome == "deny"
    assert classify_bash_command("sudo shutdown -h now").outcome == "deny"


# --------------------------------------------------------------------------- interjections
def test_interjection_classifier_kinds():
    assert classify_interjection("取消").kind == CANCEL
    assert classify_interjection("停下，别做了").kind == CANCEL
    assert classify_interjection("嗯").kind == FALSE_TRIGGER
    assert classify_interjection("好的").kind == FALSE_TRIGGER
    assert classify_interjection("不对，改成 three").kind == CORRECTION
    assert classify_interjection("还有，再输入 world").kind == SUPPLEMENT
    assert classify_interjection("另外打开计算器").kind == SUPPLEMENT
    assert classify_interjection("打开设置").kind == NEW_TASK
    assert classify_interjection("取消", active=False).kind == NEW_TASK
    note = build_continuation_note(SUPPLEMENT, prev_goal="输入 hello", prev_plan="type hello", digest="fact=42", text="再输入 world")
    assert "USER INTERJECTION: SUPPLEMENT" in note
    assert "Previous goal: 输入 hello" in note
    assert "User said: 再输入 world" in note
    assert "instead of restarting from scratch" in note


# --------------------------------------------------------------------------- strata metrics
def test_strata_metrics_normalization():
    m = build_strata_metrics(
        {"prompt_tokens": 1000, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 800}},
        {"prompt_ms": 10, "prompt_n": 200, "predicted_ms": 50, "predicted_n": 20,
         "draft_n": 18, "draft_n_accepted": 12, "verify_ms": 40},
        total_ms=70, cancel_ack_ms=12.5, cancel_done_ms=30.0, cancel_stop_ms=30.0,
        vision={"cache_hits": 1, "cache_misses": 2},
    )
    assert m["kv_hit_rate"] == 0.8
    assert m["prefill_ms"] == 10.0 and m["prefill_tokens"] == 200
    assert m["decode_ms"] == 50.0
    assert m["mtp_accept_rate"] == 0.6667
    assert m["verify_windows_est"] == 8
    assert m["effective_tokens_per_window"] == 2.5
    assert m["verify_ms"] == 40.0
    assert m["draft_ms_est"] == 10.0
    assert m["cancel_done_ms"] == 30.0
    assert m["vision_cache_hits"] == 1
    # no timings / no usage -> empty (never fabricate numbers)
    assert build_strata_metrics({}, {}) == {}


def test_strata_metrics_prefers_exact_spec_stats():
    m = build_strata_metrics(
        {"prompt_tokens": 1000, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 500}},
        {"prompt_ms": 8, "prompt_n": 500, "predicted_ms": 100, "predicted_n": 40,
         "draft_n": 36, "draft_n_accepted": 20, "verify_ms": 72.5,
         "spec_rounds": 14, "spec_tokens": 40},
    )
    assert m["verify_windows"] == 14
    assert m["effective_tokens_per_window"] == round(40 / 14, 2)
    assert m["decode_ms_per_window"] == round(100 / 14, 2)
    assert m["verify_ms"] == 72.5
    assert m["draft_ms_est"] == 27.5
    assert "verify_windows_est" not in m


# --------------------------------------------------------------------------- trajectory recorder
def test_trajectory_recorder_async_jsonl(tmp_path):
    rec = TrajectoryRecorder(tmp_path / "t.jsonl", enabled=True)
    for i in range(200):
        rec.record("step.actions", step=i, actions=[{"raw": f"click {i} 1", "effect": "visible_change"}])
    assert rec.flush(timeout=2.0)
    rec.close()
    lines = (tmp_path / "t.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 200
    first = json.loads(lines[0])
    assert first["kind"] == "step.actions" and first["step"] == 0
    # disabled recorder never creates/writes the file and returns immediately
    rec2 = TrajectoryRecorder(tmp_path / "off.jsonl", enabled=False)
    rec2.record("noop", a=1)
    rec2.close()
    assert not (tmp_path / "off.jsonl").exists()


# --------------------------------------------------------------------------- runtime integration
def _jpeg(color=(30, 60, 90)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 180), color).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


class _SlowLLM:
    def __init__(self, turns: list[str]):
        self._turns = iter(turns)
        self.calls: list[list[dict[str, Any]]] = []
        self.reflect_calls = 0
        self.last_usage: dict[str, Any] = {"prompt_tokens": 10, "completion_tokens": 2}
        self.last_ttft_ms: float | None = 1.0

    async def stream_fast_action(self, messages):
        self.calls.append(messages)
        await asyncio.sleep(0.15)
        yield next(self._turns, 'done "ok"\n')

    async def reflect_lightweight(self, messages):
        self.reflect_calls += 1
        return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
                             elapsed_ms=1.0, usage={"prompt_tokens": 10, "completion_tokens": 2})

    async def reflect_low_thinking(self, messages):
        self.reflect_calls += 1
        return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
                             elapsed_ms=2.0, usage={"prompt_tokens": 10, "completion_tokens": 2})

    async def aclose(self):
        return None


def test_runtime_interject_active_preserves_context(tmp_path, monkeypatch):
    from skydive_agent.actions import ax_probe as axp

    monkeypatch.setattr(axp, "focus_snapshot", lambda: {"ok": False, "error": "no_ax", "elapsed_ms": 0.0})

    def provider(seq: int) -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=_jpeg(), width=320, height=180, seq=seq, ts=time.time())

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.early_action_on_partial = False
    cfg.agent.reflect_mode = "always"
    cfg.agent.reflect_fast_accept = False

    async def run():
        llm = _SlowLLM(['wait 300\n', 'done "ok"\n'])
        from skydive_agent.actions.executor import DryRunExecutor
        rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=DryRunExecutor(), frame_provider=provider)
        rt.update_frame(_jpeg(), 320, 180, label="screen")
        await rt.submit_text("打开计算器", source="text", wait=False)
        await asyncio.sleep(0.03)
        res2 = await rt.interject_active("还有，再输入 world", "supplement", source="voice", wait=True)
        await rt.aclose()
        return res2, llm

    res2, llm = asyncio.run(run())
    assert res2["status"] == "completed"
    assert len(llm.calls) >= 2
    joined = json.dumps(llm.calls[-1], ensure_ascii=False)
    assert "USER INTERJECTION: SUPPLEMENT" in joined
    assert "Previous goal: 打开计算器" in joined
    assert "User said: 还有，再输入 world" in joined
    # trajectory file records the interjection + turn end
    traj = Path(cfg.context.runs_dir).glob("*/trajectory.jsonl")
    files = list(traj)
    assert files
    content = "\n".join(p.read_text(encoding="utf-8") for p in files)
    assert '"kind": "interjection"' in content
    assert '"kind": "turn.end"' in content


def test_ax_probe_snapshot_never_raises_and_has_fields():
    snap = ax_probe.focus_snapshot()
    assert isinstance(snap, dict)
    assert "ok" in snap and "elapsed_ms" in snap
    assert isinstance(ax_probe.available(), bool)


class _SayOnlyLLM:
    def __init__(self, fast_turns: list[str], slow_decision: str):
        self._turns = iter(fast_turns)
        self._slow = slow_decision
        self.slow_calls = 0
        self.last_usage: dict[str, Any] = {"prompt_tokens": 10, "completion_tokens": 2}
        self.last_ttft_ms: float | None = 1.0

    async def stream_fast_action(self, messages):
        yield next(self._turns, 'say "done"\ndone "ok"\n')

    async def reflect_lightweight(self, messages):
        self.slow_calls += 1
        return LLMCallResult(content=self._slow, elapsed_ms=1.0, usage={"prompt_tokens": 10, "completion_tokens": 2})

    async def reflect_low_thinking(self, messages):
        self.slow_calls += 1
        return LLMCallResult(content=self._slow, elapsed_ms=1.0, usage={"prompt_tokens": 10, "completion_tokens": 2})

    async def aclose(self):
        return None


def test_smart_reflect_say_only_without_done_is_not_fast_completed(tmp_path, monkeypatch):
    """A `say`-only turn without `done` must go through slow verification (no false completion)."""
    from skydive_agent.actions import ax_probe as axp
    from skydive_agent.actions.executor import DryRunExecutor

    monkeypatch.setattr(axp, "focus_snapshot", lambda: {"ok": False, "error": "stub", "elapsed_ms": 0.0})

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.early_action_on_partial = False
    cfg.agent.reflect_mode = "smart"
    cfg.agent.reflect_fast_accept = False

    slow = '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'

    async def run():
        llm = _SayOnlyLLM(['say "正在创建文件"\n'], slow)
        rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=DryRunExecutor())
        res = await rt.submit_text("创建文件 created.txt", source="text", wait=True)
        await rt.aclose()
        return res, llm

    res, llm = asyncio.run(run())
    assert res["status"] == "completed"
    assert llm.slow_calls >= 1, "say-only without done must not skip slow reflection"

    # Contrast: say+done direct answer in smart mode stays fast (no slow reflect).
    async def run_answer():
        llm = _SayOnlyLLM(['say "2"\ndone "answered"\n'], slow)
        rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=DryRunExecutor())
        res = await rt.submit_text("1+1等于几", source="text", wait=True)
        await rt.aclose()
        return res, llm

    res2, llm2 = asyncio.run(run_answer())
    assert res2["status"] == "completed"
    assert llm2.slow_calls == 0
