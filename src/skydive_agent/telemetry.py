"""Lightweight full-chain performance telemetry for MiniSkydive (goal.md P0-1).

Design constraints (goal.md Phase 1):
- Hot path only does `queue.put_nowait` of a small dict; a background daemon thread
  batches and appends JSONL lines. No synchronous disk I/O or network waits on hot paths.
- Bounded queue: when full, records are dropped and counted (never blocks user interaction).
- Never records raw audio, screenshots, full prompts, user text or API keys; only ids,
  byte/char/image counts, durations and status flags.
- Durations use `time.monotonic()` (monotonic clock); `ts` (wall clock) is only for display.
- JSONL file auto-rotates and keeps the most recent N days (default 7, env configurable).
- Can be disabled (`SKYDIVE_PERF_DISABLED=1`) for A/B overhead comparison.

Unified correlation ids:
- trace_id   : one user utterance / request chain (VAD speech_start -> ASR -> turn -> actions)
- session_id : MiniSkydive session (desktop / s_xxx)
- turn_id    : one `_run_goal` execution (a voice final, partial early action or screen watch)
- request_id : one LLM HTTP/WS request

Emitted JSONL record: {"ts": <wall>, "mono": <monotonic>, "kind": <event>, ...fields}
"""
from __future__ import annotations

import contextvars
import json
import os
import queue
import secrets
import threading
import time
from pathlib import Path
from typing import Any


def _env_flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _default_log_path() -> Path:
    env = (os.environ.get("SKYDIVE_PERF_LOG") or "").strip()
    if env:
        return Path(env)
    runs = (os.environ.get("SKYDIVE_RUNS_DIR") or "runs").strip() or "runs"
    return Path(runs) / "perf" / "timeline.jsonl"


class PerfLogger:
    """Async append-only JSONL writer with bounded queue, rotation and retention."""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        enabled: bool | None = None,
        queue_max: int | None = None,
        max_bytes: int | None = None,
        retention_days: float | None = None,
    ):
        self.path = Path(path) if path is not None else _default_log_path()
        if enabled is None:
            enabled = not _env_flag("SKYDIVE_PERF_DISABLED", False)
        self.enabled = bool(enabled)
        self.queue_max = int(queue_max or os.environ.get("SKYDIVE_PERF_QUEUE_MAX", "8192") or 8192)
        self.max_bytes = int(max_bytes or os.environ.get("SKYDIVE_PERF_MAX_BYTES", str(16 * 1024 * 1024)) or 16 * 1024 * 1024)
        try:
            self.retention_days = float(
                retention_days
                if retention_days is not None
                else (os.environ.get("SKYDIVE_PERF_RETENTION_DAYS", "7") or 7)
            )
        except (TypeError, ValueError):
            self.retention_days = 7.0
        self._q: queue.Queue[str] | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._started = False
        self.written = 0
        self.dropped = 0
        self._fh: Any = None
        self._size = 0

    # ---- writer thread lifecycle -------------------------------------------------
    def _ensure_started(self) -> None:
        if self._started or not self.enabled:
            return
        with self._lock:
            if self._started:
                return
            self._q = queue.Queue(maxsize=self.queue_max)
            self._thread = threading.Thread(target=self._writer_loop, name="skydive-perf-writer", daemon=True)
            self._thread.start()
            self._started = True

    def put(self, record: dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            return
        self._ensure_started()
        q = self._q
        if q is None:
            self.dropped += 1
            return
        try:
            q.put_nowait(line)
        except queue.Full:
            self.dropped += 1
        except Exception:
            pass

    # ---- background writer -------------------------------------------------------
    def _open_for_append(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._prune_old_files()
        self._rotate_if_needed()
        self._fh = open(self.path, "a", encoding="utf-8")
        try:
            self._size = self.path.stat().st_size
        except OSError:
            self._size = 0

    def _prune_old_files(self) -> None:
        try:
            cutoff = time.time() - self.retention_days * 86400.0
            parent = self.path.parent
            stem = self.path.stem
            for p in parent.glob(f"{stem}*.jsonl"):
                try:
                    if p.stat().st_mtime < cutoff:
                        p.unlink()
                except OSError:
                    pass
        except Exception:
            pass

    def _rotate_if_needed(self) -> None:
        try:
            if self.path.exists() and self.path.stat().st_size >= self.max_bytes:
                backup = self.path.with_name(f"{self.path.name}.1")
                try:
                    if backup.exists():
                        backup.unlink()
                except OSError:
                    pass
                os.replace(self.path, backup)
        except Exception:
            pass

    def _writer_loop(self) -> None:
        try:
            self._open_for_append()
        except Exception:
            self.enabled = False
            return
        q = self._q
        assert q is not None
        while True:
            try:
                first = q.get()
            except Exception:
                time.sleep(0.2)
                continue
            batch = [first]
            # Drain a bounded batch without delaying other records.
            for _ in range(255):
                try:
                    batch.append(q.get_nowait())
                except queue.Empty:
                    break
            try:
                if self._fh is None:
                    self._open_for_append()
                if self._fh is not None:
                    data = "\n".join(batch) + "\n"
                    self._fh.write(data)
                    self._fh.flush()
                    self._size += len(data)
                    self.written += len(batch)
                    if self._size >= self.max_bytes:
                        try:
                            self._fh.close()
                        except Exception:
                            pass
                        self._fh = None
                        self._rotate_if_needed()
                        self._open_for_append()
            except Exception:
                # Never crash the writer thread; try to reopen on next batch.
                try:
                    if self._fh is not None:
                        self._fh.close()
                except Exception:
                    pass
                self._fh = None

    def stats(self) -> dict[str, int]:
        return {"written": self.written, "dropped": self.dropped}


# ---- module-level singleton + contextvar --------------------------------------
_logger: PerfLogger | None = None
_logger_lock = threading.Lock()

_CTX: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("skydive_perf_ctx", default=None)


def _get_logger() -> PerfLogger:
    global _logger
    if _logger is None:
        with _logger_lock:
            if _logger is None:
                _logger = PerfLogger()
    return _logger


def set_logger(logger: PerfLogger | None) -> None:
    global _logger
    _logger = logger


def perf_enabled() -> bool:
    return _get_logger().enabled


def perf_stats() -> dict[str, int]:
    return _get_logger().stats()


def new_trace_id(prefix: str = "tr") -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


def new_turn_id(prefix: str = "turn") -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


def new_request_id(prefix: str = "req") -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


def current_trace() -> dict[str, Any]:
    return dict(_CTX.get() or {})


def set_trace_ctx(
    *,
    session_id: str | None = None,
    trace_id: str | None = None,
    turn_id: str | None = None,
) -> dict[str, Any]:
    ctx = dict(_CTX.get() or {})
    if session_id is not None:
        ctx["session_id"] = session_id
    if trace_id is not None:
        ctx["trace_id"] = trace_id
    if turn_id is not None:
        ctx["turn_id"] = turn_id
    _CTX.set(ctx)
    return ctx


def clear_trace_ctx(*, keep_session_id: str | None = None) -> None:
    ctx: dict[str, Any] = {}
    if keep_session_id:
        ctx["session_id"] = keep_session_id
    _CTX.set(ctx)


def perf_event(kind: str, **fields: Any) -> None:
    """Record one timeline event (non-blocking; never raises)."""
    try:
        logger = _get_logger()
        if not logger.enabled:
            return
        rec: dict[str, Any] = {"ts": round(time.time(), 3), "mono": round(time.monotonic(), 3), "kind": kind}
        ctx = _CTX.get()
        if ctx:
            if ctx.get("session_id"):
                rec["session_id"] = ctx["session_id"]
            if ctx.get("trace_id"):
                rec["trace_id"] = ctx["trace_id"]
            if ctx.get("turn_id"):
                rec["turn_id"] = ctx["turn_id"]
        for k, v in fields.items():
            if v is not None:
                rec[k] = v
        logger.put(rec)
    except Exception:
        pass
