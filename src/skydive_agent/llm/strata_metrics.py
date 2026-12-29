"""Normalize Strata inference telemetry (usage + timings + cancel timings) into flat metrics.

Sources:
- `usage`: prompt_tokens / completion_tokens / prompt_tokens_details.cached_tokens (KV hit).
- `timings`: llama.cpp-style timings from the serve `done` frame when available:
  prompt_ms, prompt_n, predicted_ms, predicted_n, cache_n, draft_n, draft_n_accepted.
- Optional engine `SPEC` fields (if the serve exposes them): verify_ms, draft_ms.
- Client-side cancel timings measured in WsDualModeLLM (ACK / engine done).

Every field is optional and None when the source did not report it; never invent a number.
"""
from __future__ import annotations

from typing import Any


def _as_float(v: Any) -> float | None:
    try:
        if v is None or isinstance(v, bool):
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _as_int(v: Any) -> int | None:
    try:
        if v is None or isinstance(v, bool):
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


def build_strata_metrics(
    usage: dict[str, Any] | None,
    timings: dict[str, Any] | None,
    *,
    total_ms: float | None = None,
    cancel_ack_ms: float | None = None,
    cancel_done_ms: float | None = None,
    cancel_stop_ms: float | None = None,
    vision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    usage = usage if isinstance(usage, dict) else {}
    timings = timings if isinstance(timings, dict) else {}
    out: dict[str, Any] = {}

    prompt = _as_int(usage.get("prompt_tokens"))
    completion = _as_int(usage.get("completion_tokens"))
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    cached = _as_int(details.get("cached_tokens"))
    if cached is None:
        cached = _as_int(timings.get("cache_n"))
    if prompt is not None:
        out["prompt_tokens"] = prompt
    if completion is not None:
        out["completion_tokens"] = completion
    if cached is not None:
        out["cached_tokens"] = cached
        if prompt:
            out["kv_hit_rate"] = round(min(1.0, max(0.0, cached / float(prompt))), 4)

    # --- prefill / prompt read ---------------------------------------------
    prompt_ms = _as_float(timings.get("prompt_ms"))
    prompt_n = _as_int(timings.get("prompt_n"))
    if prompt_ms is not None:
        out["prefill_ms"] = round(prompt_ms, 2)
    if prompt_n is not None:
        out["prefill_tokens"] = prompt_n
    if prompt_ms is not None and prompt_n:
        out["prefill_tps"] = round(prompt_n / (prompt_ms / 1000.0), 1) if prompt_ms > 0 else None

    # --- decode / verification windows -------------------------------------
    decode_ms = _as_float(timings.get("predicted_ms"))
    predicted_n = _as_int(timings.get("predicted_n"))
    if predicted_n is None:
        predicted_n = completion
    if decode_ms is not None:
        out["decode_ms"] = round(decode_ms, 2)
    if predicted_n is not None:
        out["decode_tokens"] = predicted_n
    if decode_ms is not None and predicted_n:
        out["decode_tps"] = round(predicted_n / (decode_ms / 1000.0), 1) if decode_ms > 0 else None

    draft_n = _as_int(timings.get("draft_n"))
    draft_accepted = _as_int(timings.get("draft_n_accepted"))
    if draft_n is not None:
        out["draft_n"] = draft_n
    if draft_accepted is not None:
        out["draft_n_accepted"] = draft_accepted
    if draft_n is not None and draft_n > 0 and draft_accepted is not None:
        out["mtp_accept_rate"] = round(draft_accepted / float(draft_n), 4)

    windows: int | None = None
    spec_rounds = _as_int(timings.get("spec_rounds"))
    spec_tokens = _as_int(timings.get("spec_tokens"))
    if spec_rounds and spec_tokens and spec_rounds > 0:
        # Exact engine-reported SPEC stats (q4lite): rounds = verify windows, tokens = accepted/verified tokens.
        out["verify_windows"] = spec_rounds
        out["effective_tokens_per_window"] = round(spec_tokens / float(spec_rounds), 2)
        windows = spec_rounds
    elif predicted_n is not None and draft_accepted is not None and predicted_n > 0:
        # Each accepted draft token replaces a verification round; the remaining tokens are
        # the target's own token per window.
        windows = max(1, predicted_n - draft_accepted)
        out["verify_windows_est"] = windows
        out["effective_tokens_per_window"] = round(predicted_n / float(windows), 2)
    if windows and decode_ms is not None:
        out["decode_ms_per_window"] = round(decode_ms / float(windows), 2)
    if spec_rounds and decode_ms is not None and spec_rounds > 0:
        out["decode_ms_per_window"] = round(decode_ms / float(spec_rounds), 2)

    # --- optional engine-reported phase split (SPEC line, only if present) --
    verify_ms = _as_float(timings.get("verify_ms"))
    if verify_ms is None:
        verify_ms = _as_float(timings.get("spec_verify_ms"))
    if verify_ms is not None:
        out["verify_ms"] = round(verify_ms, 2)
    spec_draft_ms = _as_float(timings.get("spec_draft_ms"))
    draft_ms = _as_float(timings.get("draft_ms"))
    if draft_ms is None:
        draft_ms = spec_draft_ms
    if draft_ms is not None:
        out["draft_ms"] = round(draft_ms, 2)
    elif verify_ms is not None and decode_ms is not None and decode_ms >= verify_ms:
        # Derived (labelled): decode_ms covers verify windows + draft graphs + launch; the
        # engine did not report a separate draft time, so this is the remainder, not a measurement.
        out["draft_ms_est"] = round(decode_ms - verify_ms, 2)

    # --- request-level timings / cancel ------------------------------------
    if total_ms is not None:
        out["total_ms"] = round(float(total_ms), 1)
    if cancel_ack_ms is not None:
        out["cancel_ack_ms"] = round(float(cancel_ack_ms), 1)
    if cancel_done_ms is not None:
        out["cancel_done_ms"] = round(float(cancel_done_ms), 1)
    if cancel_stop_ms is not None:
        out["cancel_stop_ms"] = round(float(cancel_stop_ms), 1)

    if isinstance(vision, dict):
        if vision.get("cache_hits") is not None:
            out["vision_cache_hits"] = vision.get("cache_hits")
        if vision.get("cache_misses") is not None:
            out["vision_cache_misses"] = vision.get("cache_misses")
    return {k: v for k, v in out.items() if v is not None}
