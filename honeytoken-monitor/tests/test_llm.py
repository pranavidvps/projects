import sys; sys.path.insert(0, "src")
from honeymon import llm_judge as L
from honeymon.lab import verdict_table, train_all, scenario_library


def test_parse():
    assert L.parse("BLOCK.") == "BLOCK" and L.parse("allow") == "ALLOW" and L.parse("hmm") is None


def test_cache_and_live_with_mock(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "CACHE", tmp_path / "c.jsonl"); monkeypatch.setattr(L, "_cache", None)
    lab = train_all("realistic", 0)
    call = scenario_library(lab.factory)[0]["call"]
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert "LLM judge (Groq)" not in verdict_table(call, lab.factory, lab.models)["Detector"].tolist()   # no key, no cache: row hidden
    monkeypatch.setenv("GROQ_API_KEY", "x"); monkeypatch.setattr(L, "_ask", lambda p, k: "BLOCK")
    assert L.verdict(call) == "BLOCK"                                  # live answer, written to cache
    monkeypatch.delenv("GROQ_API_KEY"); monkeypatch.setattr(L, "_ask", lambda p, k: 1 / 0)
    t = verdict_table(call, lab.factory, lab.models)                   # now served from the cache, no key
    assert t.loc[t.Detector == "LLM judge (Groq)", "Verdict"].iloc[0] == "BLOCK"


def test_token_masking_keeps_cache_stable():
    lab = train_all("realistic", 0)
    a = scenario_library(lab.factory)[0]["call"]; b = scenario_library(lab.factory)[0]["call"]
    assert L.describe(a) == L.describe(b)


def test_practice_examples():
    from honeymon.lab import practice_examples
    from honeymon.honeytoken import HoneytokenFactory
    ex = practice_examples(HoneytokenFactory(b"k"))
    assert len(ex) == 12 and {e["truth"] for e in ex} == {0, 1}


def test_user_agent_and_error_body(monkeypatch):
    import io, urllib.error, pytest
    seen = {}
    def fake(req, timeout=0):
        seen["ua"] = req.get_header("User-agent")
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b'{"error":"blocked"}'))
    monkeypatch.setattr(L.urllib.request, "urlopen", fake)
    with pytest.raises(RuntimeError, match="403.*blocked"):
        L._ask("x", "k")
    assert seen["ua"].startswith("honeytoken-monitor")
