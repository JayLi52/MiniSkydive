"""P2 long-task memory + deterministic visual/key-fact summary.

Survives context compaction (injected into the compaction summary pair) and process restarts
(persisted atomically to `runs/<session>/task_memory.json`). Facts are extracted locally with
regexes only (zero LLM calls, zero image/OCR uploads) and secrets are redacted before storage.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{8,}\b", re.IGNORECASE),
    re.compile(r"\b(?:api[_-]?key|access[_-]?token|secret|password)\s*[:=：]\s*\S+", re.IGNORECASE),
)
_FACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url", re.compile(r"https?://[^\s\"'<>()\]）,，。]+", re.IGNORECASE)),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    (
        "code",
        re.compile(
            r"(?:确认码|验证码|校验码|订单号|取件码|提货码|参考号|编号|单号|"
            r"confirmation\s*code|order\s*(?:id|number)|booking\s*(?:id|reference)|reference\s*code|code|ref)"
            r"\s*(?:是|为|[:：=#])?\s*([A-Za-z0-9][A-Za-z0-9\-_]{2,})",
            re.IGNORECASE,
        ),
    ),
    (
        "address",
        re.compile(r"(?:收货地址|地址|住址|address)\s*(?:是|为|[:：=])?\s*([^,，;；。\n]{3,60})", re.IGNORECASE),
    ),
    ("card_last4", re.compile(r"(?:尾号|后四位|last\s*4|ending\s*in)\s*(?:是|为|[:：=])?\s*(\d{4})", re.IGNORECASE)),
    ("date", re.compile(r"(?:20\d{2}[-/.年]\d{1,2}[-/.月]\d{1,2}日?|\d{1,2}月\d{1,2}[日号])")),
    ("time", re.compile(r"(?:(?:上午|下午|晚上|早上|中午)\s*\d{1,2}[:：]\d{2}|\b\d{1,2}:\d{2}\b)")),
    ("money", re.compile(r"(?:[¥￥$]\s*\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s*(?:元|块|美元|USD|CNY))")),
    ("phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    # Confirmation/serial codes like CNF-5827 that appear without an explicit label.
    ("serial", re.compile(r"\b[A-Z]{2,6}-\d{3,8}\b")),
)
_MAX_FACT_LEN = 80
_MIN_FACT_LEN = 2


def redact_secrets(text: str) -> str:
    out = text or ""
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[redacted]", out)
    return out


def _compact_text(text: str, limit: int) -> str:
    s = re.sub(r"\s+", " ", redact_secrets(text or "")).strip()
    if len(s) > limit:
        s = s[: max(1, limit - 3)].rstrip() + "..."
    return s


def extract_facts(text: str, *, max_facts: int = 12) -> list[str]:
    """Extract canonical `kind=value` key facts (addresses, codes, cards, URLs, dates, amounts...)."""
    src = redact_secrets(text or "")
    if not src.strip():
        return []
    out: list[str] = []
    seen: set[str] = set()
    for kind, pat in _FACT_PATTERNS:
        for m in pat.finditer(src):
            raw = m.group(m.lastindex or 0) if m.groups() else m.group(0)
            val = re.sub(r"\s+", " ", (raw or "").strip()).strip("。，,.!?！？;；:：、\"'()（）[]【】")
            if kind == "address" and re.match(r"^[A-Za-z0-9]", val):
                # ASR often omits the comma: trim trailing CJK verb/filler after a Latin-style address.
                val = re.split(r"[\u4e00-\u9fff]", val, maxsplit=1)[0].strip()
            if len(val) < _MIN_FACT_LEN or len(val) > _MAX_FACT_LEN:
                continue
            if kind == "code" and val.lower() in {"the", "is", "to", "a", "an", "and", "or", "of"}:
                continue
            item = f"{kind}={val}"
            key = item.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
            if len(out) >= max_facts:
                return out
    return out


class TaskMemoryStore:
    """Bounded persistent long-task memory (active task, recent task outcomes, key facts)."""

    def __init__(self, path: str | Path, *, max_tasks: int = 20, max_facts: int = 80):
        self.path = Path(path)
        self.max_tasks = max_tasks
        self.max_facts = max_facts
        self._tasks: list[dict[str, Any]] = []
        self._facts: list[dict[str, Any]] = []
        self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        try:
            if not self.path.is_file():
                return
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        tasks = data.get("tasks")
        if isinstance(tasks, list):
            self._tasks = [t for t in tasks if isinstance(t, dict)][-self.max_tasks :]
        facts = data.get("facts")
        if isinstance(facts, list):
            self._facts = [f for f in facts if isinstance(f, dict) and isinstance(f.get("fact"), str)][-self.max_facts :]

    def _save(self) -> None:
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "tasks": self._tasks[-self.max_tasks :],
            "facts": self._facts[-self.max_facts :],
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".task_memory.", suffix=".tmp", dir=str(self.path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, ensure_ascii=False, indent=1)
                os.replace(tmp_name, self.path)
            finally:
                try:
                    if os.path.exists(tmp_name):
                        os.unlink(tmp_name)
                except OSError:
                    pass
        except OSError:
            pass

    # ------------------------------------------------------------------ mutations
    def _active_task(self) -> dict[str, Any] | None:
        for task in reversed(self._tasks):
            if task.get("status") == "active":
                return task
        return None

    def begin_task(self, goal: str, *, source: str = "text", ts: float | None = None) -> dict[str, Any]:
        now = ts if ts is not None else time.time()
        for task in self._tasks:
            if task.get("status") == "active":
                task["status"] = "superseded"
                task["completed_at"] = now
                task["updated_at"] = now
        seq = 0
        for task in self._tasks:
            m = re.search(r"(\d+)$", str(task.get("task_id") or ""))
            if m:
                seq = max(seq, int(m.group(1)))
        task: dict[str, Any] = {
            "task_id": f"t{seq + 1}",
            "goal": _compact_text(goal, 220),
            "source": source,
            "status": "active",
            "started_at": now,
            "updated_at": now,
            "completed_at": None,
            "steps": [],
            "facts": [],
            "outcome": "",
        }
        self._tasks.append(task)
        self._tasks = self._tasks[-self.max_tasks :]
        self.record_facts(goal, source="goal", ts=now)
        self._save()
        return task

    def record_step(
        self,
        raw: str,
        *,
        ok: bool = True,
        error: str = "",
        ts: float | None = None,
    ) -> None:
        task = self._active_task()
        line = _compact_text(raw, 160)
        if not ok:
            suffix = f" ERR({_compact_text(error, 60)})" if error else " ERR"
            line = f"{line}{suffix}"
        if task is not None:
            steps = task.setdefault("steps", [])
            if isinstance(steps, list):
                steps.append(line)
                del steps[:-40]
            task["updated_at"] = ts if ts is not None else time.time()
        if line:
            self.record_facts(raw, source="action", ts=ts)
        self._save()

    def record_facts(self, text: str, *, source: str = "text", task_id: str | None = None,
                     ts: float | None = None) -> list[str]:
        found = extract_facts(text)
        if not found:
            return []
        now = ts if ts is not None else time.time()
        added: list[str] = []
        for fact in found:
            key = fact.lower()
            self._facts = [f for f in self._facts if str(f.get("fact", "")).lower() != key]
            self._facts.append({"fact": fact, "source": source, "ts": now})
            added.append(fact)
        self._facts = self._facts[-self.max_facts :]
        task = self._active_task()
        if task is not None and (task_id is None or task.get("task_id") == task_id):
            tfacts = task.setdefault("facts", [])
            if isinstance(tfacts, list):
                seen = {str(x).lower() for x in tfacts}
                for fact in added:
                    if fact.lower() not in seen:
                        tfacts.append(fact)
                        seen.add(fact.lower())
                del tfacts[:-20]
            task["updated_at"] = now
        self._save()
        return added

    def finish_task(self, status: str = "completed", *, outcome: str = "", ts: float | None = None) -> bool:
        task = self._active_task()
        if task is None:
            return False
        now = ts if ts is not None else time.time()
        task["status"] = status or "completed"
        task["completed_at"] = now
        task["updated_at"] = now
        if outcome:
            task["outcome"] = _compact_text(outcome, 200)
            self.record_facts(outcome, source="outcome", ts=now)
        self._save()
        return True

    def clear(self) -> None:
        self._tasks.clear()
        self._facts.clear()
        self._save()

    # ------------------------------------------------------------------ views
    def active_task(self) -> dict[str, Any] | None:
        return self._active_task()

    def digest(self, *, max_chars: int = 700) -> str:
        """Compact text-only digest used in compaction summary pairs and startup restore."""
        lines: list[str] = []
        active = self._active_task()
        recent = [t for t in self._tasks if t is not active][-3:]
        if active is not None:
            steps = active.get("steps") or []
            tail = "; ".join(str(s) for s in steps[-3:])
            goal = str(active.get("goal") or "")
            lines.append(f"Active task: {goal}" + (f" | last steps: {tail}" if tail else ""))
        if recent:
            lines.append("Recent tasks:")
            for t in recent:
                stamp = time.strftime("%m-%d %H:%M", time.localtime(float(t.get("completed_at") or t.get("started_at") or 0)))
                outcome = str(t.get("outcome") or "")
                item = f"- [{stamp}] ({t.get('status', 'done')}) {t.get('goal', '')}"
                if outcome:
                    item += f" -> {outcome}"
                lines.append(item)
        if self._facts:
            facts = [str(f.get("fact")) for f in self._facts[-10:]]
            lines.append("Key facts: " + "; ".join(facts))
        if not lines:
            return ""
        body = "[LONG-TASK MEMORY]\n" + "\n".join(lines)
        if len(body) > max_chars:
            body = body[: max(0, max_chars - 3)].rstrip() + "..."
        return body

    def stats(self) -> dict[str, Any]:
        active = self._active_task()
        return {
            "path": str(self.path),
            "task_count": len(self._tasks),
            "fact_count": len(self._facts),
            "active_goal": active.get("goal") if active else None,
            "active_status": active.get("status") if active else None,
            "recent_facts": [str(f.get("fact")) for f in self._facts[-8:]],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "path": str(self.path),
            "tasks": self._tasks[-self.max_tasks :],
            "facts": self._facts[-self.max_facts :],
            "stats": self.stats(),
        }
