"""Tests for P1-7 ASR hotwords/context enrichment (filters, custom/domain/learned priority)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRIDGE_PATH = ROOT / "scripts" / "asr_bridge.py"


def _load_bridge(tmp_path, monkeypatch, *, hotfile_text: str = "", extra: str = ""):
    monkeypatch.setenv("SKYDIVE_ASR_HOTWORDS_DB", str(tmp_path / "hw.db"))
    monkeypatch.setenv("SKYDIVE_ASR_HOTWORDS", "1")
    hwfile = tmp_path / "asr_hotwords.txt"
    hwfile.write_text(hotfile_text, encoding="utf-8")
    monkeypatch.setenv("SKYDIVE_ASR_HOTWORD_FILE", str(hwfile))
    if extra:
        monkeypatch.setenv("SKYDIVE_ASR_HOTWORDS_EXTRA", extra)
    else:
        monkeypatch.delenv("SKYDIVE_ASR_HOTWORDS_EXTRA", raising=False)
    spec = importlib.util.spec_from_file_location("asr_bridge_hotwords_test", BRIDGE_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_extract_terms_filters_fillers_and_sentence_fragments(tmp_path, monkeypatch):
    mod = _load_bridge(tmp_path, monkeypatch)
    text = "Okay. 打开那个QQ Visual Studio Code 检查 KV Cache 和 prefill 延迟 是Q 日历和IDE"
    terms = mod.extract_terms(text)
    low = {t.lower() for t in terms}
    assert {"visual", "studio", "code", "kv", "cache", "prefill", "ide", "qq"} <= low
    assert "okay" not in low
    assert "打开那个QQ" not in terms
    assert "是Q" not in terms
    assert "日历和IDE" not in terms
    assert "hello" not in {t.lower() for t in mod.extract_terms("hello world okay")}


def test_learned_hotword_store_drops_pollution(tmp_path, monkeypatch):
    mod = _load_bridge(tmp_path, monkeypatch)
    mod.STORE.add_terms(["Okay.", "打开那个QQ", "是Q", "prefill", "KV", "Visual Studio", "This"])
    top = mod.STORE.top(20)
    low = {t.lower() for t in top}
    assert "prefill" in low and "kv" in low and "visual studio" in low
    assert "okay." not in low and "打开那个qq" not in low and "this" not in low
    assert not any("okay" == t.lower() for t in top)


def test_build_hotwords_priority_custom_domain_learned_and_budget(tmp_path, monkeypatch):
    mod = _load_bridge(
        tmp_path,
        monkeypatch,
        hotfile_text="# user terms\nMyCustomTool, 钉钉专业版\n",
        extra="ExtraTerm",
    )
    mod.STORE.add_terms(["prefill", "Okay.", "SpuriousApp"])
    hw = mod.build_hotwords()
    assert hw[:3] == ["ExtraTerm", "MyCustomTool", "钉钉专业版"]
    assert "计算器" in hw and "Visual Studio Code" in hw
    assert "prefill" in hw
    assert "Okay." not in hw
    # context injected for fun-asr stays within the 380-char budget and keeps custom terms
    ctx = mod._context_messages(hw)
    assert ctx and ctx[0]["role"] == "user"
    text = ctx[0]["content"][0]["text"]
    assert "ExtraTerm" in text and "MyCustomTool" in text and "计算器" in text
    assert len(text) <= 380
    assert "Okay." not in text

    mod.HOTWORDS_ON = False
    assert mod.build_hotwords() == []
    assert mod._context_messages([]) is None
