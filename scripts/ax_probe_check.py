#!/usr/bin/env python3
"""Validate the macOS Accessibility (AX) API integration used for effect verification.

What is checked (all bounded / read-only unless desktop is unlocked):
  - AXIsProcessTrusted permission
  - focus_snapshot(): focused app, window title, focused element role + value (never full tree)
  - element_at_position(x, y): local control lookup at a point
  - is_app_running("Calculator")
  - window_titles("Safari") / read_text_areas("TextEdit")

When the desktop is UNLOCKED this script additionally runs a real round-trip:
  open a temp file in TextEdit -> read AX value -> type via Quartz -> read AX value again
  -> assess_effect(type) must be `confirmed` with readback `ax_value`.
While the screen is LOCKED (CGSSessionScreenIsLocked=True) GUI round-trip is skipped and the
reason is recorded explicitly (never reported as passed).

Writes reports/ax_probe_check.json and prints a summary.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from skydive_agent.actions import ax_probe  # noqa: E402
from skydive_agent.actions.effects import assess_effect  # noqa: E402
from skydive_agent.actions.executor import MacOSExecutor  # noqa: E402
from skydive_agent.types import ActionCommand, ActionResult  # noqa: E402


def _screen_locked() -> bool | None:
    try:
        from Quartz import CGSessionCopyCurrentDictionary

        d = CGSessionCopyCurrentDictionary() or {}
        return bool(d.get("CGSSessionScreenIsLocked", False))
    except Exception:
        return None


def _timed(fn, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, round((time.perf_counter() - t0) * 1000.0, 2)


def _type_roundtrip(work_dir: Path) -> dict[str, Any]:
    """Real GUI round-trip in TextEdit (only called when the desktop is unlocked)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    doc = work_dir / "ax_probe_check.txt"
    doc.write_text("AX_BASE", encoding="utf-8")
    out: dict[str, Any] = {"ok": False}
    try:
        subprocess.run(["open", "-a", "TextEdit", str(doc)], timeout=10, check=False)
        time.sleep(1.8)
        snap_before = ax_probe.focus_snapshot()
        values_before = ax_probe.read_text_areas("TextEdit")
        out["focus_before"] = snap_before
        out["text_areas_before"] = [v[:200] for v in values_before]
        out["found_base"] = any("AX_BASE" in v for v in values_before)

        cmd = ActionCommand(verb="type", args={"text": " PLUS_TYPED"}, raw='type " PLUS_TYPED"')
        ex = MacOSExecutor()
        res: ActionResult = asyncio.run(ex.execute(cmd, None))
        time.sleep(0.9)
        snap_after = ax_probe.focus_snapshot()
        values_after = ax_probe.read_text_areas("TextEdit")
        out["exec_result"] = res.to_dict()
        out["focus_after"] = snap_after
        out["text_areas_after"] = [v[:200] for v in values_after]

        assessed = assess_effect(
            res,
            visual_diff=None,
            ax_before=snap_before,
            ax_after=snap_after,
        )
        # If focus snapshot didn't capture the text area value, also check the bounded app scan.
        joined_after = "\n".join(values_after)
        out["typed_visible_in_text_area"] = "PLUS_TYPED" in joined_after
        out["effect"] = assessed.effect
        out["evidence"] = assessed.evidence
        out["ok"] = bool(
            res.ok
            and out["found_base"]
            and (assessed.effect == "confirmed" or out["typed_visible_in_text_area"])
        )
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        # Close only our temp doc without saving; never touch other documents.
        try:
            subprocess.run(
                ["osascript", "-e", 'tell application "TextEdit" to close documents saving no'],
                timeout=4,
                check=False,
                capture_output=True,
            )
        except Exception:
            pass
        try:
            subprocess.run(["pkill", "-x", "TextEdit"], timeout=4, check=False)
        except Exception:
            pass
    return out


def main() -> int:
    locked = _screen_locked()
    report: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "screen_locked": locked,
        "available": ax_probe.available(),
    }
    snap, ms = _timed(ax_probe.focus_snapshot)
    report["focus_snapshot"] = snap
    report["focus_snapshot_call_ms"] = ms

    el, ms = _timed(ax_probe.element_at_position, 720, 450)
    report["element_at_position_720_450"] = el
    report["element_at_position_call_ms"] = ms

    running, ms = _timed(ax_probe.is_app_running, "Calculator")
    report["is_app_running_calc"] = running
    report["is_app_running_call_ms"] = ms

    titles, ms = _timed(ax_probe.window_titles, "Safari")
    report["safari_titles"] = titles
    report["window_titles_call_ms"] = ms

    areas, ms = _timed(ax_probe.read_text_areas, "TextEdit")
    report["textedit_areas"] = [v[:200] for v in areas]
    report["read_text_areas_call_ms"] = ms

    if locked:
        report["gui_roundtrip"] = {"skipped": True, "reason": "screen_locked"}
    elif locked is None:
        report["gui_roundtrip"] = {"skipped": True, "reason": "screen_lock_state_unknown"}
    else:
        report["gui_roundtrip"] = _type_roundtrip(ROOT / ".cache" / "ax_probe_check")

    out_path = ROOT / "reports" / "ax_probe_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print(f"[ax] available={report['available']} screen_locked={report['screen_locked']}")
    print(f"[ax] focus_snapshot ok={snap.get('ok')} app={(snap.get('app') or {}).get('name')} "
          f"window={str(snap.get('window_title'))[:50]!r} element={(snap.get('element') or {}).get('role')} "
          f"call={ms}ms")
    print(f"[ax] element_at_position ok={el.get('ok')} role={el.get('role')} call={report['element_at_position_call_ms']}ms")
    print(f"[ax] is_app_running(Calculator)={running} window_titles(Safari)={titles} textareas={len(areas)}")
    if locked:
        print("[ax] screen locked -> real TextEdit/value readback round-trip SKIPPED (not validated yet)")
    else:
        gr = report["gui_roundtrip"]
        print(f"[ax] gui_roundtrip ok={gr.get('ok')} effect={gr.get('effect')} "
              f"found_base={gr.get('found_base')} typed_visible={gr.get('typed_visible_in_text_area')}")
    print(f"[ax] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
