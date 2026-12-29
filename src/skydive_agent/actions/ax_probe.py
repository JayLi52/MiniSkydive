"""Minimal macOS Accessibility probe used for local verification (NOT a full AX tree).

Design goals:
- Query ONLY the focused app / focused window title / focused UI element and its value,
  plus a point lookup (`element_at_position`) for local control queries. Never dump the full
  AX tree into a prompt.
- Every call is bounded by a short AX messaging timeout and returns `{"ok": False, "error": ...}`
  instead of raising when permission/API is unavailable.
- PyObjC imports happen lazily so non-macOS platforms (and unit tests) never need ApplicationServices.
"""
from __future__ import annotations

import time
from typing import Any

_MAX_VALUE_CHARS = 240


def _now_ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _import_ax():
    import ApplicationServices as AS  # type: ignore[import-not-found]
    return AS


def available() -> bool:
    """True when the current process holds the macOS Accessibility permission."""
    try:
        AS = _import_ax()
        return bool(AS.AXIsProcessTrusted())
    except Exception:
        return False


def _ax_get(AS: Any, el: Any, attr: str) -> Any:
    try:
        err, val = AS.AXUIElementCopyAttributeValue(el, attr, None)
        if err == 0:
            return val
    except Exception:
        pass
    return None


def _set_timeout(AS: Any, el: Any, seconds: float = 0.25) -> None:
    try:
        fn = getattr(AS, "AXUIElementSetMessagingTimeout", None)
        if fn is not None and el is not None:
            fn(el, float(seconds))
    except Exception:
        pass


def _as_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    try:
        return str(val)
    except Exception:
        return None


def _element_summary(AS: Any, el: Any) -> dict[str, Any]:
    """Extract only scalar attributes (role/subrole/title/description/value/secure)."""
    role = _as_str(_ax_get(AS, el, getattr(AS, "kAXRoleAttribute", "AXRole")))
    subrole = _as_str(_ax_get(AS, el, getattr(AS, "kAXSubroleAttribute", "AXSubrole")))
    title = _as_str(_ax_get(AS, el, getattr(AS, "kAXTitleAttribute", "AXTitle")))
    desc = _as_str(_ax_get(AS, el, getattr(AS, "kAXDescriptionAttribute", "AXDescription")))
    placeholder = _as_str(_ax_get(AS, el, getattr(AS, "kAXPlaceholderValueAttribute", "AXPlaceholderValue")))
    secure = bool(subrole == "AXSecureTextField")
    raw_value = _ax_get(AS, el, getattr(AS, "kAXValueAttribute", "AXValue"))
    value: str | None = None
    value_len: int | None = None
    if isinstance(raw_value, (str, int, float)) and not secure:
        sval = str(raw_value)
        value_len = len(sval)
        value = sval[:_MAX_VALUE_CHARS]
    elif isinstance(raw_value, (str, int, float)) and secure:
        value_len = len(str(raw_value))
    enabled = _ax_get(AS, el, getattr(AS, "kAXEnabledAttribute", "AXEnabled"))
    return {
        "role": role,
        "subrole": subrole,
        "title": title,
        "description": desc,
        "placeholder": placeholder,
        "value": value,
        "value_len": value_len,
        "secure": secure,
        "enabled": bool(enabled) if enabled is not None else None,
    }


def _focus_label(app_name: str | None, window_title: str | None, element: dict[str, Any]) -> str:
    label_bits = [
        str(element.get("role") or ""),
        str(element.get("title") or element.get("description") or element.get("placeholder") or ""),
    ]
    el_label = ":".join(bit for bit in label_bits if bit) or "element"
    value_preview = str(element.get("value") or "")[:48]
    parts = [app_name or "", window_title or "", el_label]
    if value_preview:
        parts.append(f"val={value_preview!r}")
    return "|".join(p for p in parts if p)


def _snapshot_impl() -> dict[str, Any]:
    t0 = time.perf_counter()
    AS = _import_ax()
    sysw = AS.AXUIElementCreateSystemWide()
    _set_timeout(AS, sysw, 0.25)
    err, app_el = AS.AXUIElementCopyAttributeValue(sysw, AS.kAXFocusedApplicationAttribute, None)
    out: dict[str, Any] = {
        "ok": False,
        "app": None,
        "window_title": None,
        "element": None,
        "focus_label": "",
        "elapsed_ms": 0.0,
    }
    if err != 0 or app_el is None:
        # No focused application (e.g. lock screen / no foreground window): report cleanly.
        out["error"] = f"focused_application_unavailable(AXError={err})"
        out["elapsed_ms"] = _now_ms(t0)
        return out
    pid = None
    try:
        perr, ppid = AS.AXUIElementGetPid(app_el, None)
        if perr == 0:
            pid = int(ppid)
    except Exception:
        pass
    app_name = None
    bundle_id = None
    if pid is not None:
        try:
            import AppKit  # type: ignore[import-not-found]
            for running in AppKit.NSWorkspace.sharedWorkspace().runningApplications():
                if int(running.processIdentifier()) == pid:
                    app_name = str(running.localizedName() or "")
                    bundle_id = str(running.bundleIdentifier() or "")
                    break
        except Exception:
            pass
    _set_timeout(AS, app_el, 0.25)
    window_title = None
    try:
        werr, win = AS.AXUIElementCopyAttributeValue(app_el, AS.kAXFocusedWindowAttribute, None)
        if werr == 0 and win is not None:
            window_title = _as_str(_ax_get(AS, win, getattr(AS, "kAXTitleAttribute", "AXTitle")))
    except Exception:
        pass
    element: dict[str, Any] | None = None
    try:
        eerr, el = AS.AXUIElementCopyAttributeValue(app_el, AS.kAXFocusedUIElementAttribute, None)
        if eerr == 0 and el is not None:
            element = _element_summary(AS, el)
    except Exception:
        pass
    out.update(
        ok=True,
        app={"name": app_name, "bundle_id": bundle_id, "pid": pid},
        window_title=window_title,
        element=element,
    )
    out["focus_label"] = _focus_label(app_name, window_title, element or {})
    out["elapsed_ms"] = _now_ms(t0)
    return out


def focus_snapshot() -> dict[str, Any]:
    """Return a small snapshot of the focused app/window/UI element (no full AX tree).

    Never raises: unavailable permission or API errors are returned as `{"ok": False, "error": ...}`.
    """
    try:
        return _snapshot_impl()
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_ms": 0.0}


def element_at_position(x: float, y: float) -> dict[str, Any]:
    """Local control query at a screen point (logical/Quartz coordinates)."""
    t0 = time.perf_counter()
    try:
        AS = _import_ax()
        sysw = AS.AXUIElementCreateSystemWide()
        _set_timeout(AS, sysw, 0.25)
        err, el = AS.AXUIElementCopyElementAtPosition(sysw, float(x), float(y), None)
        if err != 0 or el is None:
            return {"ok": False, "error": f"element_at_position(AXError={err})", "elapsed_ms": _now_ms(t0)}
        info = _element_summary(AS, el)
        info["ok"] = True
        info["elapsed_ms"] = _now_ms(t0)
        return info
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_ms": _now_ms(t0)}


def is_app_running(name_hint: str) -> bool:
    """Best-effort check whether an application matching `name_hint` is running (NSWorkspace)."""
    hint = (name_hint or "").strip().lower()
    if not hint:
        return False
    try:
        import AppKit  # type: ignore[import-not-found]
        for app in AppKit.NSWorkspace.sharedWorkspace().runningApplications():
            name = str(app.localizedName() or "").lower()
            bundle = str(app.bundleIdentifier() or "").lower()
            if hint == name or hint in name or hint in bundle:
                return True
    except Exception:
        return False
    return False


def window_titles(name_hint: str, *, max_windows: int = 6) -> list[str]:
    """Return AX window titles for a running application (bounded, read-only, never raises)."""
    hint = (name_hint or "").strip().lower()
    if not hint:
        return []
    try:
        import AppKit  # type: ignore[import-not-found]
        AS = _import_ax()
        target_pid = None
        for app in AppKit.NSWorkspace.sharedWorkspace().runningApplications():
            name = str(app.localizedName() or "").lower()
            bundle = str(app.bundleIdentifier() or "").lower()
            if hint == name or hint in name or hint in bundle:
                target_pid = int(app.processIdentifier())
                break
        if target_pid is None:
            return []
        app_el = AS.AXUIElementCreateApplication(target_pid)
        _set_timeout(AS, app_el, 0.4)
        wins = _ax_get(AS, app_el, getattr(AS, "kAXWindowsAttribute", "AXWindows")) or []
        titles: list[str] = []
        for w in list(wins)[:max_windows]:
            t = _as_str(_ax_get(AS, w, getattr(AS, "kAXTitleAttribute", "AXTitle")))
            if t:
                titles.append(t)
        return titles
    except Exception:
        return []


def any_browser_window_title_contains(text: str) -> bool:
    """Check whether any running browser window title contains `text`."""
    needle = (text or "").strip().lower()
    if not needle:
        return False
    for hint in ("Google Chrome", "Safari", "Arc", "Firefox", "Microsoft Edge"):
        for title in window_titles(hint):
            if needle in title.lower():
                return True
    return False


def read_text_areas(name_hint: str, *, max_nodes: int = 400, max_depth: int = 8) -> list[str]:
    """Bounded, read-only lookup of AXTextArea/AXTextField values inside the app's windows.

    Used by the evaluation harness / slow verification tools only; not called on the fast path.
    Returns up to 8 non-empty values. Never raises.
    """
    hint = (name_hint or "").strip().lower()
    if not hint:
        return []
    t0 = time.perf_counter()
    try:
        import AppKit  # type: ignore[import-not-found]
        AS = _import_ax()
        target_pid = None
        for app in AppKit.NSWorkspace.sharedWorkspace().runningApplications():
            name = str(app.localizedName() or "").lower()
            bundle = str(app.bundleIdentifier() or "").lower()
            if hint == name or hint in name or hint in bundle:
                target_pid = int(app.processIdentifier())
                break
        if target_pid is None:
            return []
        app_el = AS.AXUIElementCreateApplication(target_pid)
        _set_timeout(AS, app_el, 0.4)
        wins = _ax_get(AS, app_el, getattr(AS, "kAXWindowsAttribute", "AXWindows")) or []
        values: list[str] = []
        queue: list[tuple[Any, int]] = [(w, 0) for w in list(wins)[:3]]
        seen = 0
        while queue and seen < max_nodes and len(values) < 8 and (time.perf_counter() - t0) < 2.5:
            el, depth = queue.pop(0)
            seen += 1
            try:
                role = _as_str(_ax_get(AS, el, getattr(AS, "kAXRoleAttribute", "AXRole")))
                if role in ("AXTextArea", "AXTextField"):
                    val = _ax_get(AS, el, getattr(AS, "kAXValueAttribute", "AXValue"))
                    if isinstance(val, str) and val.strip():
                        values.append(val[:2000])
                if depth < max_depth:
                    kids = _ax_get(AS, el, getattr(AS, "kAXChildrenAttribute", "AXChildren")) or []
                    for k in list(kids)[:24]:
                        queue.append((k, depth + 1))
            except Exception:
                continue
        return values
    except Exception:
        return []
