"""Tests for P2 personalized ASR dictionary (/v1/asr/hotwords + bridge live reload)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from starlette.testclient import TestClient

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.audio.asr_hotwords import (
    hotword_file_path,
    load_user_hotwords,
    save_user_hotwords,
    update_user_hotwords,
)
from skydive_agent.config import AppConfig
from skydive_agent.context.history_store import HistoryStore

ROOT = Path(__file__).resolve().parent.parent
BRIDGE_PATH = ROOT / "scripts" / "asr_bridge.py"


def _load_bridge(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYDIVE_ASR_HOTWORDS_DB", str(tmp_path / "hw.db"))
    monkeypatch.setenv("SKYDIVE_ASR_HOTWORDS", "1")
    monkeypatch.delenv("SKYDIVE_ASR_HOTWORDS_EXTRA", raising=False)
    spec = importlib.util.spec_from_file_location("asr_bridge_hotwords_api_test", BRIDGE_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_hotword_store_roundtrip_add_remove_set_and_bridge_compat(tmp_path, monkeypatch):
    hwfile = tmp_path / "asr_hotwords.txt"
    monkeypatch.setenv("SKYDIVE_ASR_HOTWORD_FILE", str(hwfile))

    assert hotword_file_path() == hwfile
    assert load_user_hotwords() == []

    r1 = update_user_hotwords(add=["钉钉专业版", "KV Cache", "kv cache", "   ", "超长" * 25])
    assert r1["terms"] == ["钉钉专业版", "KV Cache"]
    assert r1["added"] == 2 and len(r1["rejected"]) == 1
    assert hwfile.is_file() and "钉钉专业版" in hwfile.read_text(encoding="utf-8")

    # Case-insensitive dedupe + remove
    r2 = update_user_hotwords(add=["钉钉专业版", "Qwen3-ASR"])
    assert r2["terms"] == ["钉钉专业版", "KV Cache", "Qwen3-ASR"]
    r3 = update_user_hotwords(remove=["kv cache"])
    assert r3["terms"] == ["钉钉专业版", "Qwen3-ASR"] and r3["removed"] == 1

    # Replace-all via set
    r4 = update_user_hotwords(set_terms=["MiniSkydive", "百炼"])
    assert r4["terms"] == ["MiniSkydive", "百炼"] and load_user_hotwords() == ["MiniSkydive", "百炼"]

    # Bridge reads the exact same file format and prioritizes custom terms ahead of domain terms
    mod = _load_bridge(tmp_path, monkeypatch)
    hw = mod.build_hotwords()
    assert hw[:2] == ["MiniSkydive", "百炼"]
    assert "计算器" in hw
    # Hot reload: a later save shows up on the next build (new utterance connection)
    save_user_hotwords(["新词典词", "MiniSkydive"], hwfile)
    hw2 = mod.build_hotwords()
    assert hw2[:2] == ["新词典词", "MiniSkydive"]
    assert len(hw2) >= len(hw)


def test_hotwords_api_get_post_and_validation(tmp_path, monkeypatch):
    hwfile = tmp_path / "api_hotwords.txt"
    monkeypatch.setenv("SKYDIVE_ASR_HOTWORD_FILE", str(hwfile))
    cfg = AppConfig()
    cfg.vad.backend = "energy"
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.context.runs_dir = str(tmp_path / "runs")
    rt = SkyDiveRuntime(cfg, llm=object(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="hw-api"))
    app = create_app(runtime=rt)
    with TestClient(app) as client:
        g0 = client.get("/v1/asr/hotwords")
        assert g0.status_code == 200
        d0 = g0.json()
        assert d0["ok"] is True and d0["terms"] == [] and d0["count"] == 0
        assert d0["path"] == str(hwfile) and d0["max_term_len"] == 40

        p1 = client.post("/v1/asr/hotwords", json={"add": "钉钉专业版, KV Cache，钉钉专业版"})
        assert p1.status_code == 200
        d1 = p1.json()
        assert d1["ok"] is True and d1["terms"] == ["钉钉专业版", "KV Cache"]
        assert d1["added"] == 2 and d1["count"] == 2
        assert client.get("/v1/asr/hotwords").json()["terms"] == ["钉钉专业版", "KV Cache"]

        p2 = client.post("/v1/asr/hotwords", json={"add": ["Qwen3-ASR"], "remove": ["kv cache"]})
        assert p2.status_code == 200
        assert p2.json()["terms"] == ["钉钉专业版", "Qwen3-ASR"]

        p3 = client.post("/v1/asr/hotwords", json={"terms": ["Alpha", "Beta"]})
        assert p3.status_code == 200 and p3.json()["terms"] == ["Alpha", "Beta"]

        # Validation errors never corrupt the saved dictionary
        assert client.post("/v1/asr/hotwords", json={"foo": ["x"]}).status_code == 400
        assert client.post("/v1/asr/hotwords", json={"add": 123}).status_code == 400
        assert client.post("/v1/asr/hotwords", json={"add": ["x" * 41]}).status_code == 400
        assert client.post("/v1/asr/hotwords", json={"add": [1, 2]}).status_code == 400
        bad = client.post("/v1/asr/hotwords", content=b"not-json", headers={"content-type": "application/json"})
        assert bad.status_code == 400
        assert client.get("/v1/asr/hotwords").json()["terms"] == ["Alpha", "Beta"]

        # Guardrail middleware still protects cross-origin POSTs
        evil = client.post(
            "/v1/asr/hotwords",
            json={"add": ["hacked"]},
            headers={"Origin": "https://evil.example.com"},
        )
        assert evil.status_code == 403
