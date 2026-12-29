"""Asynchronous trajectory recorder (non-blocking, bounded queue, JSONL per session).

Hot paths only enqueue one small JSON string (`put_nowait`, never disk I/O, never waits).
A daemon writer thread appends to `runs/<session>/trajectory.jsonl`; when the queue is full new
records are dropped and counted (`dropped`), never blocking voice / screenshots / inference /
action execution.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any

_MAX_FIELD_CHARS = 600


def _trim(value: Any) -> Any:
    if isinstance(value, str):
        return value if len(value) <= _MAX_FIELD_CHARS else value[:_MAX_FIELD_CHARS] + "..."
    if isinstance(value, dict):
        return {str(k): _trim(v) for k, v in list(value.items())[:24]}
    if isinstance(value, (list, tuple)):
        return [_trim(v) for v in list(value)[:24]]
    return value


class TrajectoryRecorder:
    def __init__(
        self,
        path: str | Path,
        *,
        enabled: bool | None = None,
        queue_max: int | None = None,
    ) -> None:
        self.path = Path(path)
        if enabled is None:
            enabled = not (os.environ.get("SKYDIVE_TRAJECTORY_DISABLED", "").strip().lower() in ("1", "true", "yes", "on"))
        self.enabled = bool(enabled)
        try:
            self.queue_max = int(queue_max or os.environ.get("SKYDIVE_TRAJECTORY_QUEUE_MAX", "8192") or 8192)
        except (TypeError, ValueError):
            self.queue_max = 8192
        self._q: queue.Queue[str | None] | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._started = False
        self.written = 0
        self.dropped = 0
        self._closed = False

    def _ensure_started(self) -> None:
        if self._started or not self.enabled:
            return
        with self._lock:
            if self._started:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._q = queue.Queue(maxsize=self.queue_max)
            self._thread = threading.Thread(target=self._writer_loop, name="skydive-trajectory", daemon=True)
            self._thread.start()
            self._started = True

    def _writer_loop(self) -> None:
        q = self._q
        if q is None:
            return
        fh = None
        try:
            fh = self.path.open("a", encoding="utf-8")
            while True:
                item = q.get()
                if item is None:
                    break
                batch = [item]
                # Drain a few more queued records per write to keep syscall overhead low.
                for _ in range(31):
                    try:
                        nxt = q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        q.put_nowait(None)
                        break
                    batch.append(nxt)
                fh.write("\n".join(batch) + "\n")
                fh.flush()
                self.written += len(batch)
        except Exception:
            pass
        finally:
            try:
                if fh is not None:
                    fh.close()
            except Exception:
                pass

    def record(self, kind: str, **fields: Any) -> None:
        """Enqueue one trajectory record; returns immediately (never raises, never blocks)."""
        if not self.enabled or self._closed:
            return
        try:
            if not self._started:
                self._ensure_started()
        except Exception:
            return
        q = self._q
        if q is None:
            return
        ts = fields.pop("ts", None)
        rec: dict[str, Any] = {"ts": round(float(ts) if ts is not None else time.time(), 3), "kind": kind}
        for k, v in fields.items():
            if v is not None:
                rec[k] = _trim(v)
        try:
            line = json.dumps(rec, ensure_ascii=False, default=str)
        except Exception:
            return
        try:
            q.put_nowait(line)
        except queue.Full:
            self.dropped += 1

    def flush(self, timeout: float = 1.0) -> bool:
        """Best-effort wait until queued records are written (for tests / graceful shutdown)."""
        if not self._started or self._q is None:
            return True
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            if self._q.empty():
                time.sleep(0.01)
                return True
            time.sleep(0.01)
        return self._q.empty()

    def close(self, timeout: float = 1.0) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._started or self._q is None:
            return
        try:
            self._q.put_nowait(None)
        except queue.Full:
            # Queue is full: drain one slot then enqueue sentinel so the writer can exit.
            try:
                self._q.get_nowait()
                self._q.put_nowait(None)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=max(0.1, timeout))

    def stats(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "path": str(self.path), "written": self.written, "dropped": self.dropped,
                "queued": self._q.qsize() if self._q is not None else 0}
