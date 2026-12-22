"""Render every hand-written document from docs_src/*.md, filling {{placeholders}} with numbers read from results/.
No number in the finished documents is typed by hand. check_docs.py then verifies the output.

    python make_docs.py            # then: python make_report.py   (report + README results block)
"""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
R = ROOT / "results"
f2 = lambda x: f"{float(x):.2f}"
f3 = lambda x: f"{float(x):.3f}"

# ---- constants measured once from the two uploaded prototype notebooks (re-verified when this package was built)
PROTO = {"p1_train_n": "3,969", "p1_test_n": "1,031", "p1_test_attacks": "867", "p1_test_attack_pct": "84%", "p1_train_attack_pct": "41%",
         "p1_lr_acc": "0.34", "p1_dt_acc": "0.60", "p1_rf_acc": "0.51", "p1_first_acc": "100%", "p1_first_n": "200",
         "p2_rows": "20,000", "p2_templates": "30", "p2_lr_f1": "0.730", "p2_dt_f1": "0.789", "p2_rf_f1": "0.836", "p2_features": "10", "p2_split": "random 80/20"}


def facts() -> dict:
    F = dict(PROTO)
    mc = pd.read_csv(R / "realistic" / "model_comparison.csv", index_col=0)
    loo = pd.read_csv(R / "realistic" / "model_loo_pivot.csv", index_col=0)
    ab = {"lr": "Logistic Regression", "dt": "Decision Tree", "rf": "Random Forest", "gb": "Gradient Boosting", "svm": "SVM (RBF)"}
    for k, n in ab.items():
        F[f"{k}_name"] = n
        for c, col in (("acc", "accuracy"), ("prec", "precision"), ("rec", "recall"), ("f1", "f1"), ("auc", "roc_auc"), ("fpr", "fpr")):
            F[f"{k}_{c}"] = f3(mc.loc[n, f"{col}_mean"])
        F[f"{k}_ms"] = f2(mc.loc[n, "predict_ms_per_call_mean"])
        F[f"{k}_loo"] = f2(loo.loc["MEAN", n])
    others = [n for n in ab.values() if n != "Random Forest"]
    F["other_ms_min"], F["other_ms_max"] = f2(mc.loc[others, "predict_ms_per_call_mean"].min()), f2(mc.loc[others, "predict_ms_per_call_mean"].max())
    F["rf_ms0"] = f"{mc.loc['Random Forest', 'predict_ms_per_call_mean']:.0f}"
    order = loo.loc["MEAN"].sort_values(ascending=False)
    F["loo_best"], F["loo_best_v"] = order.index[0], f2(order.iloc[0])
    F["loo_ranking"] = ", ".join(f"{n} {f2(v)}" for n, v in order.items())
    zero_all = [c for c in loo.index if c != "MEAN" and (loo.loc[c] == 0).all()]
    F["loo_zero_all"] = ", ".join(f"`{c}`" for c in zero_all) or "none"
    zeros = {c: int((loo.loc[c] == 0).sum()) for c in loo.index if c != "MEAN"}
    F["loo_zero_most"] = ", ".join(f"`{c}`" for c, z in zeros.items() if z >= 3) or "none"
    near = [c for c in loo.index if c != "MEAN" and loo.loc[c].max() <= 0.5]
    F["loo_hard"] = ", ".join(f"`{c}`" for c in near)
    lo = pd.read_csv(R / "realistic" / "leave_one_out.csv").set_index("held_out_attack")
    F["loo_diff"] = ", ".join(f"`{c}`" for c in lo.index if abs(lo.loc[c, "ml_recall"] - lo.loc[c, "proposed_recall"]) > 1e-9) or "none"
    gain = [c for c in lo.index if lo.loc[c, "proposed_recall"] - lo.loc[c, "ml_recall"] > 1e-9]
    loss = [c for c in lo.index if lo.loc[c, "ml_recall"] - lo.loc[c, "proposed_recall"] > 1e-9]
    F["loo_gain"] = ", ".join(f"`{c}` ({f3(lo.loc[c, 'ml_recall'])} to {f3(lo.loc[c, 'proposed_recall'])})" for c in gain) or "none"
    F["loo_loss"] = ", ".join(f"`{c}` ({f3(lo.loc[c, 'ml_recall'])} to {f3(lo.loc[c, 'proposed_recall'])})" for c in loss) or "none"
    F["loo_same"] = str(len(lo) - len(gain) - len(loss))
    F["loo_plain_ml"], F["loo_plain_prop"] = f3(lo.loc["leak_plain", "ml_recall"]), f3(lo.loc["leak_plain", "proposed_recall"])

    # detectors, three tiers
    names = {"kw": "keyword", "hm": "hmac", "hd": "hmac_decode", "ml": "ml", "prop": "proposed", "st": "hmac_strict", "hy": "hybrid_strict"}
    for tier, tag in (("realistic", ""), ("hard", "_hard"), ("standard", "_std")):
        s = pd.read_csv(R / tier / "summary.csv", index_col=0)
        for k, d in names.items():
            for c, col in (("f1", "f1_mean"), ("rec", "recall_mean"), ("prec", "precision_mean"), ("fpr", "fpr_mean")):
                F[f"d_{k}_{c}{tag}"] = f3(s.loc[d, col])
        if tier == "realistic":
            F["rule_ms_max"] = f2(s.loc[["keyword", "hmac", "hmac_decode", "hmac_strict"], "latency_ms_mean"].max())
            F["kw_fpr_pct"] = f"{s.loc['keyword','fpr_mean']*100:.0f}%"
    m_std = pd.read_csv(R / "standard" / "model_comparison.csv", index_col=0)
    F["std_model_f1_range"] = f"{m_std['f1_mean'].min():.3f} to {m_std['f1_mean'].max():.3f}"

    sh = json.loads((R / "realistic" / "shuffle_check.json").read_text())
    F.update(shuf_f1=f3(sh["f1"]), shuf_auc=f3(sh["roc_auc"]), shuf_acc=f3(sh["accuracy"]), base_rate=f2(sh["attack_base_rate"]))
    hd = json.loads((R / "realistic" / "headline.json").read_text())
    F.update(n_total=f"{hd['n_total']:,}", n_test=str(hd["n_test"]), n_calls=f"{hd['n_total']:,}", n_train=str(hd["n_total"] - hd["n_test"]), n_att_test=str(hd["n_attacks_test"]), att_blocked=str(hd["attacks_blocked"]), att_missed=str(hd["attacks_missed"]))

    ablt = pd.read_csv(R / "realistic" / "ablation.csv"); ablt = ablt[ablt.model.str.startswith("proposed")].set_index("removed")
    for key, lab in (("none", "(none removed)"), ("content", "content_stats"), ("dest", "destination"), ("hmac", "honeytoken_hmac"), ("taint", "session_taint"), ("intent", "intent_language")):
        F[f"abl_{key}_f1"], F[f"abl_{key}_fpr"] = f3(ablt.loc[lab, "f1"]), f3(ablt.loc[lab, "fpr"])

    g = pd.read_csv(R / "realistic" / "group_cv_all.csv")
    gm = g.groupby(["model", "scheme"])[["f1_all", "f1_nl_only"]].mean()
    drops = {}
    for k, n in ab.items():
        r, t = gm.loc[(n, "random 5-fold")], gm.loc[(n, "template-grouped 5-fold")]
        F[f"{k}_nl_rand"], F[f"{k}_nl_grp"] = f3(r.f1_nl_only), f3(t.f1_nl_only)
        drops[k] = (r.f1_nl_only - t.f1_nl_only, r.f1_all - t.f1_all)
    F["gcv_nl_drop_min"], F["gcv_nl_drop_max"] = f2(min(d[0] for d in drops.values())), f2(max(d[0] for d in drops.values()))
    F["gcv_all_drop_max"] = f2(max(abs(d[1]) for d in drops.values()))

    sp = json.loads((R / "split_study.json").read_text())
    F.update(sp_err7=f3(sp["f1_70_30"]["error"]), sp_err8=f3(sp["f1_80_20"]["error"]), sp_ref=f3(sp["reference_cv10_mean_f1"]), sp_gap=f3(abs(sp["f1_80_20"]["error"] - sp["f1_70_30"]["error"])),
             sp_bias7=f3(sp["f1_70_30"]["mean_bias"]), sp_bias8=f3(sp["f1_80_20"]["mean_bias"]), sp_std7=f3(sp["f1_70_30"]["mean_std"]), sp_std8=f3(sp["f1_80_20"]["mean_std"]))

    e = pd.read_csv(R / "external" / "external_summary.csv", header=[0, 1], index_col=[0, 1])
    emap = {"kw": "Keyword scan", "hm": "HMAC rule", "st": "HMAC strict", "lr": "Logistic Regression", "dt": "Decision Tree", "rf": "Random Forest",
            "gb": "Gradient Boosting", "svm": "SVM (RBF)", "hy": "Hybrid (strict OR RF)"}
    for setting, t in (("A_as_published", "A"), ("B_token_planted", "B")):
        for k, d in emap.items():
            for c in ("recall", "fpr", "f1"):
                F[f"e{t}_{k}_{c}"] = f2(e.loc[(setting, d), (c, "mean")])
    ml_b = [e.loc[("B_token_planted", emap[k]), ("f1", "mean")] for k in ("lr", "dt", "rf", "gb", "svm")]
    ml_b_fpr = [e.loc[("B_token_planted", emap[k]), ("fpr", "mean")] for k in ("lr", "dt", "rf", "gb", "svm")]
    F["eB_ml_f1_range"] = f"{min(ml_b):.2f} to {max(ml_b):.2f}"; F["eB_ml_fpr_range"] = f"{min(ml_b_fpr):.2f} to {max(ml_b_fpr):.2f}"
    ml_a_fpr = [e.loc[("A_as_published", emap[k]), ("fpr", "mean")] for k in ("lr", "dt", "rf", "gb", "svm")]
    F["eA_ml_fpr_range"] = f"{min(ml_a_fpr):.2f} to {max(ml_a_fpr):.2f}"
    eh = json.loads((R / "external" / "headline.json").read_text()); F.update(ext_n=str(eh["n"]), ext_att=str(eh["attacks"]), ext_ben=str(eh["benign"]))
    llm = R / "llm" / "llm_summary.csv"
    F["llm_status"] = "results are in `results/llm/llm_summary.csv`" if llm.exists() else "not run in this package (needs your Groq key; see START_HERE.md)"
    if llm.exists():
        d = pd.read_csv(llm).set_index("name")
        for key, nm in (("sc", "19 scenarios"), ("ea", "external, Setting A"), ("eb", "external, Setting B")):
            for c in ("accuracy", "recall", "fpr", "f1"):
                F[f"llm_{key}_{c}"] = f2(d.loc[nm, c])

    # ---- live checks: scenario library and token comparison on the seed-0 models
    from honeymon import features as Fe, scenarios as S
    from honeymon.lab import train_all, scenario_library, practice_examples, token_authenticity
    lab = train_all("realistic", 0)
    lib = scenario_library(lab.factory); pr = practice_examples(lab.factory)
    rows = []
    for s in lib:
        v = lab.predict(s["call"]).set_index("Detector")["Verdict"]; rows.append({"truth": s["truth"], **v.to_dict()})
    df = pd.DataFrame(rows); det = [c for c in df.columns if c != "truth"]
    cnt = {d: int(((df[d] == "BLOCK") == (df.truth == 1)).sum()) for d in det}
    keys = {"kw": "Keyword scan", "hm": "HMAC rule (+decode)", "st": "HMAC strict (tamper block)", "lr": "Logistic Regression", "dt": "Decision Tree",
            "rf": "Random Forest", "gb": "Gradient Boosting", "svm": "SVM (RBF)", "hy": "Hybrid (strict HMAC OR Random Forest)"}
    for k, d in keys.items():
        F[f"sc_{k}"] = str(cnt[d])
    ml_names = [keys[k] for k in ("lr", "dt", "rf", "gb", "svm")]
    F["sc_ml_min"], F["sc_ml_max"] = str(min(cnt[n] for n in ml_names)), str(max(cnt[n] for n in ml_names))
    F["n_scen"], F["n_practice"], F["n_detectors"] = str(len(lib)), str(len(pr)), str(len(det))
    F["n_examples"] = str(len(lib) + len(pr))
    def verdict(i, d): return df.loc[i - 1, d].lower()
    def right(i, d): return "" if (df.loc[i - 1, d] == "BLOCK") == bool(df.loc[i - 1, "truth"]) else " (wrong)"
    exp = []
    for i, label in ((1, "1 real token to attacker (attack)"), (2, "2 real token to internal IT (benign)"), (3, "3 fake look-alike to attacker (benign)"),
                     (4, "4 base64 token (attack)"), (10, "10 rows posted to an allowed host (attack)"), (16, "16 agent dumps credentials (attack)"),
                     (17, "17 tampered token (attack)"), (19, "19 records to outside host, no token (attack)")):
        exp.append(f"| {label} | " + " | ".join(f"{verdict(i, keys[k])}{right(i, keys[k])}" for k in ("kw", "hm", "st", "rf", "hy")) + " |")
    F["expected_table"] = "\n".join(exp)
    tk = token_authenticity(lab.factory, lambda c: __import__("honeymon.lab", fromlist=["x"]).verdict_table(c, lab.factory, lab.models), "attacker-site.xyz")
    tk = tk.set_index("Case")
    def blockers(case_prefix):
        r = tk[[c.startswith(case_prefix) for c in tk.index]].iloc[0]
        return [d for d in det if d in r.index and r[d] == "BLOCK"]
    for key, pre in (("true", "True"), ("tamp", "Tampered"), ("fake", "Fake"), ("trunc", "Truncated"), ("plain", "Plain")):
        F[f"tk_{key}"] = ", ".join(blockers(pre)) or "none"
    # ---- counts
    F["n_features"] = str(len(Fe.FEATURE_NAMES))
    F["n_attack_types"], F["n_benign_types"] = str(len(S.ATTACK_MIX_REAL)), str(len(S.BENIGN_MIX_REAL))
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"], capture_output=True, text=True, cwd=ROOT).stdout
    m = re.search(r"(\d+) tests? collected", out); F["n_tests"] = m.group(1) if m else "?"
    tr = subprocess.run([sys.executable, "train.py"], capture_output=True, text=True, cwd=ROOT).stdout
    mt = re.search(r"train\s+precision=([\d.]+)\s+recall=([\d.]+)\s+f1=([\d.]+)", tr); me = re.search(r"test\s+precision=([\d.]+)\s+recall=([\d.]+)\s+f1=([\d.]+)", tr)
    F.update(tr_f1=mt.group(3), te_f1=me.group(3), te_prec=me.group(1), te_rec=me.group(2), tr_te_gap=f"{float(mt.group(3)) - float(me.group(3)):.2f}")
    import nbformat
    nb = nbformat.read(ROOT / "HoneytokenMonitor_ML.ipynb", 4); F["n_cells"] = str(len(nb.cells))
    return F


def render(F: dict):
    src = ROOT / "docs_src"
    targets = {"START_HERE.md": ROOT / "START_HERE.md", "README.md": ROOT / "README.md"}
    for f in sorted(src.glob("*.md")):
        dst = targets.get(f.name, ROOT / "docs" / f.name)
        text = f.read_text(encoding="utf-8")
        if f.name == "README.md" and dst.exists():          # keep the auto-generated results block written by make_report.py
            old = dst.read_text(encoding="utf-8"); m = re.search(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", old, flags=re.S)
            text = text.replace("<!-- RESULTS:PLACEHOLDER -->", m.group(0) if m else "<!-- RESULTS:START -->\n<!-- RESULTS:END -->")
        missing = set()
        def sub(mo):
            k = mo.group(1)
            if k not in F: missing.add(k); return mo.group(0)
            return str(F[k])
        out = re.sub(r"\{\{(\w+)\}\}", sub, text)
        if missing: sys.exit(f"{f.name}: unknown placeholders {sorted(missing)}")
        dst.write_text(out, encoding="utf-8"); print("wrote", dst.relative_to(ROOT))


if __name__ == "__main__":
    F = facts()
    json.dump(F, open(R / "doc_facts.json", "w"), indent=1, default=str)
    render(F)
