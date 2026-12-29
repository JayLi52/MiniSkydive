"""P2 lightweight voice intent prediction from partial ASR text (zero-LLM, deterministic).

Used to (a) expose observability (`intent.predict` perf events), (b) guide speculative
execution optimizations (skip wasted speculative LLM calls on clearly irreversible commands,
dedupe repeated partial revisions, trigger instant safe app/site launch), and (c) keep the
existing instant-partial tables and guardrails as the single source of truth.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..types import ActionCommand
from .parser import (
    has_open_verb,
    is_destructive_partial,
    match_instant_clear,
    match_instant_partial_prep,
)

_TYPE_RE = re.compile(
    r"(?:输入|打字|键入|填写|填入|填一下|\btype\b|\benter\s+text\b|\bsearch\s+for\b|搜索)",
    re.IGNORECASE,
)
_CLICK_RE = re.compile(r"(?:点击|点一下|单击|双击|选中|按住|\bclick\b|\btap\b|\bpress\b|\bselect\b)", re.IGNORECASE)
_SCROLL_RE = re.compile(r"(?:滚动|滚轮|下滑|上滑|翻页|往下翻|往上翻|\bscroll\b|\bpage\s*(?:down|up)\b)", re.IGNORECASE)
_WAIT_RE = re.compile(r"(?:等待|等一下|稍等|先别动|\bwait\b|\bhold\s+on\b)", re.IGNORECASE)
_CHAT_RE = re.compile(
    r"(?:告诉我|回答|解释|介绍一下|什么是|为什么|怎么样|怎么|能不能|可不可以|\bwhat\b|\bwhy\b|\bhow\b|\bwho\b|"
    r"\bexplain\b|\btell\s+me\b)",
    re.IGNORECASE,
)
_DONE_RE = re.compile(r"(?:好了|完成|结束|可以了|\bdone\b|\bfinish(?:ed)?\b)", re.IGNORECASE)


@dataclass(frozen=True)
class IntentPrediction:
    kind: str
    confidence: float
    command: ActionCommand | None = None
    source: str = ""

    @property
    def actionable(self) -> bool:
        return self.command is not None or self.kind in (
            "open_pending", "type", "click", "scroll", "wait",
        )

    @property
    def safe_to_speculate(self) -> bool:
        """Irreversible/side-effecting partials must wait for the final transcript."""
        return self.kind != "blocked_destructive"

    def to_dict(self) -> dict:
        out: dict = {"intent": self.kind, "confidence": self.confidence}
        if self.command is not None:
            out["command"] = self.command.raw
            out["verb"] = self.command.verb
        if self.source:
            out["source"] = self.source
        return out


def predict_intent(partial_text: str, *, target: str | None = None) -> IntentPrediction:
    """Predict the user's likely intent from a mid-speech partial transcript.

    Never executes anything on its own; only classifies so runtime can choose between
    zero-LLM instant action, speculative fast-LLM step, or waiting for the final transcript.
    """
    text = (partial_text or "").strip()
    if not text:
        return IntentPrediction("unknown", 0.2)

    clear_cmd = match_instant_clear(text)
    if clear_cmd is not None:
        return IntentPrediction("clear_overlay", 0.98, clear_cmd, source="instant_clear")

    if is_destructive_partial(text):
        # Instant clear is checked first above, so `清空画笔` already returned clear_overlay.
        return IntentPrediction("blocked_destructive", 1.0, None, source="destructive_guard")

    instant_cmd = match_instant_partial_prep(text, target=target)
    if instant_cmd is not None:
        kind = "open_url" if instant_cmd.verb == "open_url" else "open_app"
        return IntentPrediction(kind, 0.95, instant_cmd, source="instant_table")

    if has_open_verb(text):
        return IntentPrediction("open_pending", 0.72, None, source="open_verb")

    for kind, conf, pat in (
        ("type", 0.66, _TYPE_RE),
        ("click", 0.62, _CLICK_RE),
        ("scroll", 0.62, _SCROLL_RE),
        ("wait", 0.74, _WAIT_RE),
        ("done", 0.7, _DONE_RE),
        ("chat", 0.58, _CHAT_RE),
    ):
        if pat.search(text):
            return IntentPrediction(kind, conf, None, source="regex")

    return IntentPrediction("unknown", 0.25)


def normalize_partial_key(text: str) -> str:
    """Normalize ASR partial revisions for speculative-dedupe (ignores punctuation/space/case)."""
    return re.sub(r"[\s。，,、！!？?…~～.；;：:]+", "", (text or "").lower())
