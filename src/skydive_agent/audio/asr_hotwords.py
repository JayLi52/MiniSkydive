"""P2 user personalization dictionary for cloud ASR hotwords.

Shared storage format with `scripts/asr_bridge.py`:
  - path: `$SKYDIVE_ASR_HOTWORD_FILE` or `~/Library/Application Support/Skydive-Agent/asr_hotwords.txt`
  - one term per line (commas also accepted on read), `#` starts a comment
  - the bridge re-reads this file on every new utterance WebSocket connection (`build_hotwords()`),
    so API updates take effect on the very next spoken utterance without restarting anything.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

MAX_TERMS = 200
MAX_TERM_LEN = 40
DEFAULT_HOTWORD_FILE = "~/Library/Application Support/Skydive-Agent/asr_hotwords.txt"
_FILE_HEADER = (
    "# MiniSkydive personalized ASR hotwords (one or comma-separated per line; "
    "managed via GET/POST /v1/asr/hotwords)\n"
)


def hotword_file_path() -> Path:
    raw = os.environ.get("SKYDIVE_ASR_HOTWORD_FILE") or DEFAULT_HOTWORD_FILE
    return Path(os.path.expanduser(raw))


def clean_hotword(term: str) -> str:
    """Same normalization as asr_bridge._clean_term so the bridge loads exactly what the API writes."""
    t = (term or "").strip().strip("。，,.!?！？;；:：、~～\"'`()（）[]【】")
    return re.sub(r"\s+", " ", t)


def normalize_hotwords(terms: list[str], *, max_terms: int = MAX_TERMS) -> tuple[list[str], list[str]]:
    """Clean + case-insensitive dedupe; returns `(kept, rejected_over_length)`."""
    kept: list[str] = []
    rejected: list[str] = []
    seen: set[str] = set()
    for raw in terms:
        if not isinstance(raw, str):
            continue
        t = clean_hotword(raw)
        if not t:
            continue
        if len(t) > MAX_TERM_LEN:
            rejected.append(t[:MAX_TERM_LEN + 12])
            continue
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(t)
        if len(kept) >= max_terms:
            break
    return kept, rejected


def load_user_hotwords(path: str | Path | None = None) -> list[str]:
    p = Path(path) if path is not None else hotword_file_path()
    raw: list[str] = []
    try:
        if p.is_file():
            with p.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.split("#", 1)[0]
                    raw.extend(re.split(r"[,，;；]+", line))
    except OSError:
        return []
    kept, _ = normalize_hotwords(raw, max_terms=MAX_TERMS * 2)
    return kept


def save_user_hotwords(terms: list[str], path: str | Path | None = None) -> dict:
    """Atomically persist the personalized hotword list (temp file + os.replace, no torn reads)."""
    p = Path(path) if path is not None else hotword_file_path()
    kept, rejected = normalize_hotwords(terms)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = _FILE_HEADER + "".join(f"{t}\n" for t in kept)
    fd, tmp_name = tempfile.mkstemp(prefix=".asr_hotwords.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
        os.replace(tmp_name, p)
    finally:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
    return {
        "path": str(p),
        "terms": kept,
        "count": len(kept),
        "rejected": rejected,
        "max_terms": MAX_TERMS,
        "max_term_len": MAX_TERM_LEN,
    }


def update_user_hotwords(
    *,
    add: list[str] | None = None,
    remove: list[str] | None = None,
    set_terms: list[str] | None = None,
    path: str | Path | None = None,
) -> dict:
    """Apply add/remove/set edits to the personalized dictionary and persist atomically."""
    p = Path(path) if path is not None else hotword_file_path()
    if set_terms is not None:
        current = list(set_terms)
    else:
        current = load_user_hotwords(p)

    added_n = 0
    removed_n = 0
    rejected_add: list[str] = []
    if set_terms is None and add:
        existing = {t.lower() for t in current}
        for raw in add:
            t = clean_hotword(raw)
            if not t or t.lower() in existing:
                continue
            if len(t) > MAX_TERM_LEN:
                rejected_add.append(t[: MAX_TERM_LEN + 12])
                continue
            current.append(t)
            existing.add(t.lower())
            added_n += 1
    if remove:
        drop = {clean_hotword(r).lower() for r in remove if isinstance(r, str)}
        before = len(current)
        current = [t for t in current if t.lower() not in drop]
        removed_n = before - len(current)

    full_count = len(current)
    saved = save_user_hotwords(current, p)
    merged_rejected = list(dict.fromkeys(rejected_add + list(saved.get("rejected") or [])))
    saved.update({
        "rejected": merged_rejected,
        "added": added_n,
        "removed": removed_n,
        "truncated": max(0, full_count - saved["count"]),
        "total_before_trunc": full_count,
    })
    return saved
