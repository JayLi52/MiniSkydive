"""Unit tests for the P0-1 lightweight telemetry writer."""
from __future__ import annotations

import asyncio
import json
import time

from skydive_agent import telemetry as perf


def _wait_written(logger: perf.PerfLogger, want: int, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if logger.written >= want:
            return
        time.sleep(0.02)
    raise AssertionError(f"writer only wrote {logger.written} of {want} records")


def test_logger_writes_jsonl_with_ctx(tmp_path):
    log_path = tmp_path / "timeline.jsonl"
    logger = perf.PerfLogger(path=log_path, enabled=True, queue_max=64)
    prev = None
    try:
        # replace singleton safely
        from skydive_agent import telemetry

        prev = telemetry._logger
        perf.set_logger(logger)
        perf.set_trace_ctx(session_id="s_test", trace_id="tr_1", turn_id="turn_1")
        perf.perf_event("turn.start", source="voice", goal_chars=5)
        perf.perf_event("llm.request.end", request_id="req_1", total_ms=12.5)
        _wait_written(logger, 2)
    finally:
        if prev is not None:
            perf.set_logger(prev)
        perf.clear_trace_ctx()
    lines = [json.loads(x) for x in log_path.read_text().splitlines() if x.strip()]
    assert len(lines) == 2
    first, second = lines
    assert first["kind"] == "turn.start"
    assert first["session_id"] == "s_test"
    assert first["trace_id"] == "tr_1"
    assert first["turn_id"] == "turn_1"
    assert second["request_id"] == "req_1"
    assert "ts" in second and "mono" in second


def test_logger_counts_drops_without_blocking(tmp_path):
    logger = perf.PerfLogger(path=tmp_path / "t.jsonl", enabled=True, queue_max=1, max_bytes=64)
    # Flood: most records must be dropped, call must return immediately (never blocks).
    t0 = time.perf_counter()
    for i in range(500):
        logger.put({"kind": "flood", "i": i})
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert logger.dropped > 0


def test_disabled_logger_is_noop(tmp_path):
    logger = perf.PerfLogger(path=tmp_path / "t.jsonl", enabled=False)
    logger.put({"kind": "x"})
    assert logger.written == 0 and logger.dropped == 0
    assert not (tmp_path / "t.jsonl").exists()


def test_client_emits_request_timeline_without_network(tmp_path, monkeypatch):
    """UnifiedDualModeLLM must emit start/first_token/end with request_id under the trace context."""
    import httpx
    from skydive_agent.config import LLMConfig
    from skydive_agent.llm.client import UnifiedDualModeLLM

    log_path = tmp_path / "timeline.jsonl"
    logger = perf.PerfLogger(path=log_path, enabled=True)
    from skydive_agent import telemetry

    prev = telemetry._logger
    perf.set_logger(logger)
    try:
        perf.set_trace_ctx(session_id="s_x", trace_id="tr_x", turn_id="turn_x")

        def handler(request: httpx.Request):
            if request.method == "GET":
                return httpx.Response(404)
            sse = (
                'data: {"choices":[{"delta":{"content":"click 1 2 left"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"\\n"}}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":4,'
                '"prompt_tokens_details":{"cached_tokens":100}}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                llm = UnifiedDualModeLLM(LLMConfig(dialect="qwen4"), http_client=http, session_id="s_x")
                out = ""
                async for chunk in llm.stream_fast_action([{"role": "user", "content": "x"}]):
                    out += chunk
                return out

        text = asyncio.run(run())
        assert text.startswith("click")
        _wait_written(logger, 3)
    finally:
        perf.set_logger(prev)
        perf.clear_trace_ctx()

    records = [json.loads(x) for x in log_path.read_text().splitlines() if x.strip()]
    kinds = [r["kind"] for r in records]
    assert "llm.request.start" in kinds
    assert "llm.first_token" in kinds
    end = [r for r in records if r["kind"] == "llm.request.end"][0]
    assert end["status"] == "ok"
    assert end["trace_id"] == "tr_x" and end["turn_id"] == "turn_x"
    assert end["prompt_tokens"] == 120 and end["cached_tokens"] == 100
    # all events in this request share the same request_id
    rids = {r["request_id"] for r in records if "request_id" in r}
    assert len(rids) == 1
