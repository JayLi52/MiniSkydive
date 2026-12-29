"""Deterministic classifier for voice/text interjections during an active task.

Kinds: supplement / correction / new_task / cancel / false_trigger.
Used to preserve task progress + context instead of hard-stopping on every utterance.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SUPPLEMENT = "supplement"
CORRECTION = "correction"
NEW_TASK = "new_task"
CANCEL = "cancel"
FALSE_TRIGGER = "false_trigger"
INTERJECTION_KINDS = frozenset({SUPPLEMENT, CORRECTION, NEW_TASK, CANCEL, FALSE_TRIGGER})

_PUNCT = "。，,.!！?？…~～、;；:：\"'“”‘’()（）[]【】 \t\n"

_FILLER_FULL = re.compile(
    r"^(?:嗯+|啊+|哦+|呃+|额+|诶+|哎+|唔+|好|好的|好哒|好吧|行|行吧|对|对的|是的|嗯嗯+|哦哦+|ok|okay|uh+|um+|hmm+|yeah)[。，,.!！?？…~～]*$",
    re.IGNORECASE,
)
_CANCEL_RE = re.compile(
    r"^(?:请|帮我|先)?(?:取消|停止|停下|停一下|别做了|不做了|不要做了|算了|不用了|不要了|放弃|退出|取消任务|停止任务|暂停|"
    r"cancel|stop|abort|halt|never\s*mind|forget\s+it)\b",
    re.IGNORECASE,
)
_CANCEL_ANY_RE = re.compile(r"(?:取消(?:刚才|这个|当前)?任务|停下(?:来)?|别做了|算了|停止执行|cancel\s+the\s+task|stop\s+what\s+you)", re.IGNORECASE)
_CORRECTION_RE = re.compile(
    r"(?:不对|不是这个|不是这样|不是让你|不是我要的|错了|我说的是|我是说|改成|改为|应该是|而不是|"
    r"重新来?|重来|纠正|应该是说|实际上|actually|i\s+meant|not\s+that|rather\s+than|change\s+(?:it\s+)?to|"
    r"instead\s+of|\bno[,，]\s|不要点|别点|换一个|换成)",
    re.IGNORECASE,
)
_SUPPLEMENT_RE = re.compile(
    r"(?:还有|另外|顺便|再加|加上|补充|并且|同时|然后呢|接着|记得|别忘|也帮|也要|再把|再加|[，,]\s*再(?:输入|打开|点击|点一下|帮我|写|填|搜索)|"
    r"\balso\b|\bplus\b|\badd\b|\band\s+then\b|\bone\s+more\b|\badditionally\b|\bthen\s+also\b|\bafter\s+that\b)",
    re.IGNORECASE,
)
_SUPPLEMENT_LEAD_RE = re.compile(r"^再(?:输入|打开|点击|点|滚动|写|填|帮我|做|加)", re.IGNORECASE)


@dataclass(frozen=True)
class InterjectionDecision:
    kind: str
    confidence: float
    reason: str = ""
    matched: str = ""

    def to_dict(self) -> dict:
        return {"kind": self.kind, "confidence": self.confidence, "reason": self.reason, "matched": self.matched}


def classify_interjection(text: str, *, active_goal: str = "", active: bool = True) -> InterjectionDecision:
    """Classify an utterance received while a task is active (deterministic, zero-LLM)."""
    raw = (text or "").strip()
    core = raw.strip(_PUNCT)
    if not active:
        return InterjectionDecision(NEW_TASK, 0.9, "no_active_task")
    if not core:
        return InterjectionDecision(FALSE_TRIGGER, 0.95, "empty")
    if _FILLER_FULL.fullmatch(raw) or _FILLER_FULL.fullmatch(core):
        return InterjectionDecision(FALSE_TRIGGER, 0.85, "filler_or_ack", core)
    m = _CANCEL_RE.search(core) or _CANCEL_ANY_RE.search(core)
    if m:
        return InterjectionDecision(CANCEL, 0.92, "cancel_verb", m.group(0)[:32])
    m = _CORRECTION_RE.search(core)
    if m:
        return InterjectionDecision(CORRECTION, 0.8, "correction_marker", m.group(0)[:32])
    m = _SUPPLEMENT_RE.search(core) or _SUPPLEMENT_LEAD_RE.search(core)
    if m:
        return InterjectionDecision(SUPPLEMENT, 0.8, "supplement_marker", m.group(0)[:32])
    # Default while a task is running: it is a new task unless it explicitly modifies the old one.
    return InterjectionDecision(NEW_TASK, 0.6, "default_new_task")


def build_continuation_note(
    kind: str,
    *,
    prev_goal: str,
    prev_plan: str = "",
    digest: str = "",
    text: str = "",
) -> str:
    """Compose the context block prepended to a supplement/correction continuation turn."""
    if kind == SUPPLEMENT:
        header = "The user added a requirement while the previous task was in progress (SUPPLEMENT)."
    elif kind == CORRECTION:
        header = "The user corrected the instruction while the previous task was in progress (CORRECTION). Treat the new instruction as the current priority and keep valid work already done."
    else:
        header = "The user sent a mid-task interjection."
    parts = [f"[USER INTERJECTION: {str(kind).upper()}]", header]
    if prev_goal:
        parts.append(f"Previous goal: {prev_goal}")
    if prev_plan:
        parts.append(f"Last plan: {prev_plan[:400]}")
    if digest:
        parts.append(digest[:700])
    if text:
        parts.append(f"User said: {text}")
    parts.append(
        "Continue from the current screen and progress instead of restarting from scratch. "
        "Keep the original task's valid context, adapt the remaining steps to the user's latest words, "
        "and verify the final result."
    )
    return "\n".join(parts)
