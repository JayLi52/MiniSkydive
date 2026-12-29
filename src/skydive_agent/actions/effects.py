"""Post-action effect classification + semantic action signatures.

Pure logic (no I/O) so it can be unit-tested and reused by the runtime, reflect prompt,
history, and the offline evaluation harness.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..types import (
    ActionResult,
    EFFECT_CONFIRMED,
    EFFECT_DISPATCHED,
    EFFECT_ERROR,
    EFFECT_UNVERIFIABLE,
    EFFECT_VISIBLE_CHANGE,
)

OVERLAY_VERBS = frozenset({"pen", "marker", "label", "caption", "clear"})
LOCAL_CONFIRMED_VERBS = frozenset({"say", "done", "noop", "escalate"}) | OVERLAY_VERBS
NON_ACTION_VERBS = frozenset({"wait"})
GUI_EFFECT_VERBS = frozenset({
    "click", "double_click", "right_click", "move", "scroll", "type", "press", "hotkey",
    "drag", "open_app", "open_url", "stroke", "circle", "ellipse", "mouse_down", "mouse_up",
})


def normalize_action_signature(cmd: Any) -> str:
    """Semantic-ish fingerprint for loop / no-progress detection.

    Unlike raw text comparison this ignores whitespace/argument order and rounds coordinates
    to an 8px grid, so `click 100 200` and `click  100,200` (or 101,199) collapse together.
    """
    verb = str(getattr(cmd, "verb", "") or "").strip().lower()
    args = getattr(cmd, "args", None) or {}
    if not isinstance(args, dict):
        return verb

    def _grid(value: Any) -> str:
        try:
            return str(int(round(float(value) / 16.0)))
        except Exception:
            return str(value)

    if verb in ("click", "double_click", "right_click", "move", "mouse_down", "mouse_up", "hover"):
        btn = str(args.get("button", "left")).lower()
        return f"{verb}:{_grid(args.get('x'))},{_grid(args.get('y'))}:{btn}" if verb == "click" else f"{verb}:{_grid(args.get('x'))},{_grid(args.get('y'))}"
    if verb == "drag":
        return f"drag:{_grid(args.get('x1'))},{_grid(args.get('y1'))}->{_grid(args.get('x2'))},{_grid(args.get('y2'))}"
    if verb == "scroll":
        def _sign(v: Any) -> str:
            try:
                n = float(v)
            except Exception:
                return str(v)
            return "0" if n == 0 else ("+" if n > 0 else "-")
        return f"scroll:{_grid(args.get('x'))},{_grid(args.get('y'))}:{_sign(args.get('dx'))}{_sign(args.get('dy'))}"
    if verb in ("press", "hotkey"):
        keys = args.get("keys") or []
        if isinstance(keys, str):
            keys = [keys]
        return f"{verb}:{'+'.join(str(k).strip().lower() for k in keys)}"
    if verb == "type":
        text = " ".join(str(args.get("text", "")).split()).lower()
        return f"type:{text[:60]}"
    if verb in ("say", "done", "escalate", "caption", "label"):
        text = " ".join(str(args.get("text", "")).split()).lower()
        return f"{verb}:{text[:48]}"
    if verb in ("open_app", "open_url"):
        text = " ".join(str(args.get("text", "")).split()).lower()
        return f"{verb}:{text[:80]}"
    if verb in ("pen", "marker", "stroke"):
        pts = args.get("points") or []
        try:
            first = pts[0] if pts else []
            last = pts[-1] if pts else []
            return f"{verb}:{len(pts)}:{','.join(_grid(v) for v in first)}->{','.join(_grid(v) for v in last)}"
        except Exception:
            return verb
    if verb in ("circle", "ellipse"):
        return f"{verb}:{_grid(args.get('cx'))},{_grid(args.get('cy'))}:{_grid(args.get('r', args.get('rx', 0)))}x{_grid(args.get('ry', 0))}"
    if verb == "wait":
        try:
            return f"wait:{int(round(float(args.get('ms', 0)) / 100.0)) * 100}"
        except Exception:
            return "wait"
    if not args:
        return verb
    parts = []
    for k in sorted(args):
        v = args[k]
        if isinstance(v, (int, float)):
            parts.append(f"{k}={_grid(v)}")
        else:
            parts.append(f"{k}={str(v)[:40].lower()}")
    return f"{verb}:{'&'.join(parts)}"


def step_signature(results: list[ActionResult]) -> str:
    """One comparable signature per executed step (ordered, normalized)."""
    sigs = [normalize_action_signature(r.command) for r in results if r.command.verb.lower() != "noop"]
    return "|".join(sigs)


def _typed_value_confirmed(ax_before: dict[str, Any] | None, ax_after: dict[str, Any] | None, text: str) -> tuple[bool, dict[str, Any]]:
    typed = (text or "").strip()
    if not typed or not isinstance(ax_after, dict) or not ax_after.get("ok"):
        return False, {}
    el_after = ax_after.get("element") if isinstance(ax_after.get("element"), dict) else {}
    if not el_after or el_after.get("secure"):
        return False, {}
    role = str(el_after.get("role") or "")
    if role not in ("AXTextArea", "AXTextField", "AXComboBox", "AXSearchField"):
        return False, {}
    after_val = el_after.get("value")
    if not isinstance(after_val, str) or not after_val:
        return False, {}
    probe = typed[:200]
    if probe not in after_val:
        return False, {}
    before_val = None
    if isinstance(ax_before, dict) and ax_before.get("ok"):
        el_before = ax_before.get("element") if isinstance(ax_before.get("element"), dict) else {}
        before_val = el_before.get("value") if isinstance(el_before, dict) else None
    if isinstance(before_val, str) and before_val == after_val:
        return False, {}
    evidence: dict[str, Any] = {
        "readback": "ax_value",
        "role": role,
        "value_len": el_after.get("value_len"),
        "value_preview": after_val[:80],
    }
    if isinstance(before_val, str):
        evidence["value_changed"] = before_val != after_val
    return True, evidence


def _focus_changed(ax_before: dict[str, Any] | None, ax_after: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    if not (isinstance(ax_before, dict) and ax_before.get("ok") and isinstance(ax_after, dict) and ax_after.get("ok")):
        return False, {}
    before_app = (ax_before.get("app") or {}).get("pid") if isinstance(ax_before.get("app"), dict) else None
    after_app = (ax_after.get("app") or {}).get("pid") if isinstance(ax_after.get("app"), dict) else None
    before_label = str(ax_before.get("focus_label") or "")
    after_label = str(ax_after.get("focus_label") or "")
    if before_app != after_app and after_app is not None:
        return True, {"readback": "ax_focus_app_changed", "before": ax_before.get("app"), "after": ax_after.get("app")}
    if before_label and after_label and before_label != after_label:
        return True, {
            "readback": "ax_focus_changed",
            "before": before_label[:120],
            "after": after_label[:120],
        }
    return False, {}


def assess_effect(
    result: ActionResult,
    *,
    visual_diff: float | None = None,
    fresh: bool = True,
    ax_before: dict[str, Any] | None = None,
    ax_after: dict[str, Any] | None = None,
    app_running: dict[str, bool] | None = None,
    min_visible_diff: float = 0.004,
) -> ActionResult:
    """Classify one ActionResult into one of the 5 strict effect states and attach evidence."""
    verb = result.command.verb.lower()
    base_evidence: dict[str, Any] = {}
    if visual_diff is not None:
        base_evidence["visual_diff"] = round(float(visual_diff), 4)
    if not fresh:
        base_evidence["fresh"] = False

    if not result.ok:
        return replace(
            result,
            effect=EFFECT_ERROR,
            evidence={**base_evidence, **({"error": result.error} if result.error else {}),
                      **({"simulated": True} if result.simulated else {})},
        )

    if verb in LOCAL_CONFIRMED_VERBS:
        return replace(result, effect=EFFECT_CONFIRMED, evidence={**base_evidence, "reason": f"local_{verb}"})
    if verb in NON_ACTION_VERBS:
        return replace(result, effect=EFFECT_DISPATCHED, evidence={**base_evidence, "reason": "no_effect_expected"})

    # --- GUI effect verbs -------------------------------------------------
    evidence: dict[str, Any] = dict(base_evidence)

    if verb == "type":
        confirmed, rb = _typed_value_confirmed(ax_before, ax_after, str(result.command.args.get("text", "")))
        if confirmed:
            return replace(result, effect=EFFECT_CONFIRMED, evidence={**evidence, **rb})
    elif verb == "open_app":
        app_name = str(result.command.args.get("text", "") or "").strip()
        running = bool((app_running or {}).get(app_name)) if app_running is not None else False
        evidence["app_running"] = running
        if running:
            return replace(result, effect=EFFECT_CONFIRMED, evidence={**evidence, "readback": "nsrunningapplication"})
    else:
        changed, rb = _focus_changed(ax_before, ax_after)
        if changed:
            return replace(result, effect=EFFECT_CONFIRMED, evidence={**evidence, **rb})

    if fresh and visual_diff is not None and visual_diff >= float(min_visible_diff):
        return replace(result, effect=EFFECT_VISIBLE_CHANGE, evidence={**evidence, "reason": "screenshot_diff_only"})
    return replace(result, effect=EFFECT_UNVERIFIABLE, evidence=evidence or {"reason": "no_observation"})


def assess_step_results(
    results: list[ActionResult],
    *,
    visual_diff: float | None = None,
    fresh: bool = True,
    ax_before: dict[str, Any] | None = None,
    ax_after: dict[str, Any] | None = None,
    app_running: dict[str, bool] | None = None,
    min_visible_diff: float = 0.004,
) -> list[ActionResult]:
    """Assess all results of one step with the shared pre/post screenshot diff + AX snapshots."""
    return [
        assess_effect(
            r,
            visual_diff=visual_diff,
            fresh=fresh,
            ax_before=ax_before,
            ax_after=ax_after,
            app_running=app_running,
            min_visible_diff=min_visible_diff,
        )
        for r in results
    ]


def has_confirmed_gui_evidence(results: list[ActionResult]) -> bool:
    """True when at least one GUI action ran and EVERY GUI action was confirmed by read-back.

    Visible-change-only evidence must NEVER be accepted as task success by deterministic fast-accept.
    """
    gui = [
        r for r in results
        if r.command.verb.lower() not in LOCAL_CONFIRMED_VERBS and r.command.verb.lower() not in NON_ACTION_VERBS
    ]
    return bool(gui) and all(r.effect == EFFECT_CONFIRMED for r in gui)


def summarize_effects(results: list[ActionResult]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in results:
        out[r.effect] = out.get(r.effect, 0) + 1
    return out
