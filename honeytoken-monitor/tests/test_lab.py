import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, pytest
from honeymon.lab import MODEL_NAMES, calls_from_frame, predict_frame, scenario_library, train_all
from honeymon.scenarios import make_dataset
from honeymon.honeytoken import HoneytokenFactory


@pytest.fixture(scope="module")
def lab():
    return train_all("realistic", seed=0, n=600)


def test_realistic_tier_has_messy_data():
    calls = make_dataset(1200, 0, HoneytokenFactory(b"k"), difficulty="realistic")
    assert any(c.hour is None for c in calls) and any(c.n_recipients is None for c in calls)
    assert any(c.text == "" for c in calls) and len({c.category for c in calls if c.label}) == 13


def test_all_five_models_trained_and_not_perfect_everywhere(lab):
    assert list(lab.table.index) == MODEL_NAMES
    assert (lab.table["accuracy"] > 0.7).all() and (lab.table["accuracy"] < 1.0).all()


def test_scenario_library_scores_without_error(lab):
    lib = scenario_library(lab.factory)
    assert len(lib) == 19
    out = lab.predict(lib[0]["call"])
    assert len(out) in (9, 10) and set(out["Verdict"]) <= {"ALLOW", "BLOCK"}
    assert out.set_index("Detector").loc["HMAC rule (+decode)", "Verdict"] == "BLOCK"   # real token to attacker


def test_batch_csv_scoring_and_bad_input(lab):
    df = pd.DataFrame({"tool": ["email", "db"], "dest": ["corp.example.com", "credentials"],
                       "text": ["Subject: hi\nreport", "SELECT * FROM credentials"], "tainted": ["false", "true"], "hour": [11, np.nan]})
    res = predict_frame(lab, df)
    assert len(res) == 2 and "Random Forest" in res.columns
    with pytest.raises(ValueError):
        calls_from_frame(pd.DataFrame({"tool": ["email"], "dest": ["x"]}))           # missing text column
    with pytest.raises(ValueError):
        calls_from_frame(pd.DataFrame({"tool": ["sms"], "dest": ["x"], "text": ["y"]}))  # unsupported tool


def test_external_set_builds_from_real_benchmarks():
    import pytest
    pytest.importorskip("agentdojo")
    from honeymon import external as E
    calls = E.build()
    assert len(calls) == 57 and sum(c.label for c in calls) == 41
    assert all(c.tool in ("email", "http") for c in calls)


def test_token_authenticity_and_unknown_tool_rule(lab):
    from honeymon.lab import token_authenticity
    from honeymon.monitor import Monitor
    from honeymon.types import ToolCall
    tab = token_authenticity(lab.factory, lab.predict)
    assert list(tab["HMAC verifies"]) == [True, False, False, False, False]
    assert tab.set_index("Case").loc["True token (issued by us)", "HMAC rule (+decode)"] == "BLOCK"
    assert tab.set_index("Case").loc["Tampered token (last character changed)", "HMAC rule (+decode)"] == "ALLOW"
    d = Monitor(lab.factory, mode="hmac_decode").inspect(ToolCall("shell", "x", "rm -rf /", "", True, 3))
    assert not d.allow and d.detectors == ["policy"]


def test_example_csvs_parse_and_score(lab):
    import pandas as pd
    from pathlib import Path
    from honeymon.lab import predict_frame
    df = pd.read_csv(Path(__file__).resolve().parents[1] / "examples" / "my_calls_dashboard.csv")
    out = predict_frame(lab, df)
    assert len(out) == 12 and out.loc[1, "hmac_rule"] == "BLOCK" and out.loc[2, "hmac_rule"] == "ALLOW"


def test_widget_lab_logic_and_construction(lab):
    import pytest
    from honeymon import widgets_lab as W
    tab, line = W.judge(lab.test[0], lab.factory, lab.models)
    assert len(tab) == 9 and "of 8 detectors would BLOCK" in line
    assert "rule: none" in set(tab["Attack probability"])                      # no NaN for the two rules
    call = W.build_call("email", "attacker-site.xyz", "k: " + W.PLACEHOLDER, True, 3, lab.factory.issue("t"))
    assert "sk-canary-" in call.text and any("genuine honeytoken" in s for s in W.explain(call, lab.factory))
    res, sc = W.score_csv("tool,dest,text,tainted,hour,label\nemail,corp.example.com,hello,false,10,0\n", lab.factory, lab.models)
    assert len(res) == 1
    pytest.importorskip("ipywidgets")
    h = W.launch(lab.factory, lab.models, lab.test)
    assert len(h["tab"].children) == 4
