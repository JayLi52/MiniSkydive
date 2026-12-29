import os

# Telemetry writer is a background thread appending to runs/perf/timeline.jsonl; keep tests hermetic.
os.environ.setdefault("SKYDIVE_PERF_DISABLED", "1")

# Starlette's TestClient sends "Host: testserver". The local API guard (skydive_agent.api.security)
# only accepts localhost / IP literals by default, so allow that test-only name here.
os.environ.setdefault("SKYDIVE_ALLOWED_HOSTS", "testserver")
