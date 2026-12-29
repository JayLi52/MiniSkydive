"""Tiered action safety policy (replaces the hard-coded `allow` safety events).

Three outcomes:
- `allow`: normal desktop actions stay smooth (no confirmation, no extra latency).
- `confirm`: real external impact / irreversible consequences (destructive filesystem ops,
  sudo, git push/reset, package installs, GUI scripting, writes to sensitive system paths...) —
  the caller must not execute until the user confirms; Phase 1 blocks the command and tells
  the slow planner to ask. Routine file writes inside ordinary folders stay `allow`.
- `deny`: catastrophic commands already rejected by `bash_tool.check_bash_safety`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..types import ActionCommand
from .bash_tool import check_bash_safety

_OUTCOME_ALLOW = "allow"
_OUTCOME_CONFIRM = "confirm"
_OUTCOME_DENY = "deny"

# Regexes are matched case-insensitively against the raw command line.
_HIGH_RISK_BASH: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(^|[;&|()\s])rm\s+", re.IGNORECASE), "deletes files/directories (rm)"),
    (re.compile(r"\b(sudo|su)\b", re.IGNORECASE), "privilege escalation (sudo/su)"),
    (re.compile(r"\b(diskutil|dd\s+if=|mkfs|shred|truncate)\b", re.IGNORECASE), "raw disk/filesystem modification"),
    (re.compile(r"\b(kill|killall|pkill)\b", re.IGNORECASE), "terminates processes"),
    (re.compile(r"\bgit\s+(push|reset|clean|rebase|filter-branch|checkout\s+--)\b", re.IGNORECASE), "mutates git history/remotes"),
    (re.compile(r"\bdefaults\s+(write|delete)\b", re.IGNORECASE), "modifies system/user preferences"),
    (re.compile(r"\blaunchctl\b", re.IGNORECASE), "manages launchd services"),
    (re.compile(r"\b(brew|pip|pip3|npm|pnpm|yarn)\s+(install|uninstall|upgrade|remove|add)\b", re.IGNORECASE), "installs/removes packages"),
    (re.compile(r"\b(curl|wget)\b[^|]*\|\s*(sh|bash|zsh)\b", re.IGNORECASE), "pipes downloaded script to a shell"),
    (re.compile(r"\bch(mod|own)\b[^\n]*\s-[a-zA-Z]*R", re.IGNORECASE), "recursive permission/ownership change"),
    (re.compile(r"\bosascript\b", re.IGNORECASE), "runs AppleScript/system automation"),
    (re.compile(r"\bsed\s+-i\b", re.IGNORECASE), "edits files in place (sed -i)"),
    (re.compile(r"\bpython[0-9.]*\b[^\n]*\b(unlink|rmtree|os\.remove|shutil\.move|os\.rename)\b", re.IGNORECASE), "python filesystem mutation"),
)
_FILE_WRITE_BASH = re.compile(r"(?:^|[^0-9])>{1,2}\s*\S|\btee\b|\bcp\s+\S|\bmv\s+\S|\btouch\s+\S|\bmkdir\s+\S", re.IGNORECASE)
_SENSITIVE_WRITE_TARGET = re.compile(
    r"(?:/etc/|/System/|/Library/|/usr/|/bin/|/sbin/|/Applications/|/var/db/"
    r"|~/\.ssh|~/\.aws|~/\.gnupg|~/Library/Launch|~/Library/Keychains)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SafetyDecision:
    outcome: str  # allow | confirm | deny
    risk: float  # 0.0 .. 1.0
    risk_level: str  # low | medium | high
    action_class: str
    reason: str

    @property
    def allowed(self) -> bool:
        return self.outcome == _OUTCOME_ALLOW

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "risk": self.risk,
            "risk_level": self.risk_level,
            "action_class": self.action_class,
            "reason": self.reason,
        }


def classify_bash_command(command: str) -> SafetyDecision:
    """Classify a slow-planner `run_bash` command into allow / confirm / deny."""
    cmd = (command or "").strip()
    if not cmd:
        return SafetyDecision(_OUTCOME_ALLOW, 0.0, "low", "bash_empty", "empty command")
    reason = check_bash_safety(cmd)
    if reason is not None:
        return SafetyDecision(_OUTCOME_DENY, 1.0, "high", "bash_destructive", reason)
    for pat, why in _HIGH_RISK_BASH:
        if pat.search(cmd):
            return SafetyDecision(_OUTCOME_CONFIRM, 0.75, "high", "bash_high_risk", why)
    if _FILE_WRITE_BASH.search(cmd):
        if _SENSITIVE_WRITE_TARGET.search(cmd):
            return SafetyDecision(_OUTCOME_CONFIRM, 0.7, "high", "bash_sensitive_write", "writes to a sensitive system/user location")
        return SafetyDecision(_OUTCOME_ALLOW, 0.15, "low", "bash_file_write", "routine file create/write in ordinary folders")
    return SafetyDecision(_OUTCOME_ALLOW, 0.05, "low", "bash_read", "read-only/benign shell command")


def classify_action(cmd: ActionCommand) -> SafetyDecision:
    """Classify a GUI action command. Ordinary desktop operations stay low-risk and flow freely."""
    verb = str(cmd.verb or "").strip().lower()
    args = cmd.args if isinstance(cmd.args, dict) else {}
    if verb in ("say", "done", "noop", "escalate", "wait", "clear", "pen", "marker", "label", "caption"):
        return SafetyDecision(_OUTCOME_ALLOW, 0.01, "low", f"gui_{verb}", "local / presentation action")
    if verb == "type":
        text = str(args.get("text", "") or "")
        if re.search(r"(?i)\b(?:password|passcode|secret|api[_-]?key|token)\b", text):
            return SafetyDecision(_OUTCOME_CONFIRM, 0.5, "medium", "gui_type_sensitive", "typing possibly sensitive text")
        return SafetyDecision(_OUTCOME_ALLOW, 0.05, "low", "gui_type", "normal text entry")
    if verb in ("click", "double_click", "right_click", "move", "scroll", "drag", "press", "hotkey",
                "mouse_down", "mouse_up", "stroke", "circle", "ellipse"):
        return SafetyDecision(_OUTCOME_ALLOW, 0.05, "low", "gui_pointer_key", "normal pointer/keyboard control")
    if verb in ("open_app", "open_url"):
        return SafetyDecision(_OUTCOME_ALLOW, 0.1, "low", "gui_open", "opens app/URL")
    return SafetyDecision(_OUTCOME_ALLOW, 0.05, "low", "gui_other", "ordinary action")
