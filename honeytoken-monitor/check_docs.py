"""Cross-check the finished documents against the result files and the code. Exit code 1 if anything is wrong.

    python check_docs.py          (run after make_docs.py, make_report.py and make_notebook.py)
"""
import json, re, subprocess, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
errs, oks = [], 0


def check(cond, msg):
    global oks
    if cond: oks += 1
    else: errs.append(msg)


F = json.loads((R / "doc_facts.json").read_text())
docs = {p: p.read_text(encoding="utf-8") for p in [ROOT / "START_HERE.md", ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]}
rep = (ROOT / "docs" / "REPORT.md").read_text(encoding="utf-8"); readme = (ROOT / "README.md").read_text(encoding="utf-8")

# 1. nothing unresolved, no leftovers
for p, t in docs.items():
    check("{{" not in t and "}}" not in t.replace("}}}", ""), f"{p.name}: unresolved placeholder")
    check(not re.search(r"\bTODO\b|\bXXX\b|lorem", t, re.I), f"{p.name}: TODO/placeholder text")
    check("RESULTS:PLACEHOLDER" not in t, f"{p.name}: results placeholder left")

# 2. stale phrases that were true in an earlier version
STALE = ["12 attack types", "13 benign types", "16-scenario", "8 unit tests", "5-minute demo", "(4 passing)", "20 questions", "31 likely", "31 questions",
         "train F1 about 0.998, test about 0.97", "~17 ms", "nine-step", "Nine steps", "F1 0.27", "13-section", "5b"]
for p, t in docs.items():
    for s_ in STALE:
        check(s_ not in t, f"{p.name}: stale phrase '{s_}'")

# 3. every referenced repo path exists (backticked file names)
RUNTIME = {"results/llm/llm_summary.csv", "llm_cache/llm_cache.jsonl", "Honeytoken_Project_Pack.pdf", "llm_summary.csv", "llm_cache.jsonl", "mlcybersee.ipynb",
           "mlcyberseeeee.ipynb", "tool_calls_dataset.csv", "monitor_log.jsonl", "summary.csv", "model_comparison.csv", "model_comparison_all.csv", "model_loo.csv",
           "model_loo_pivot.csv", "leave_one_out.csv", "ablation.csv", "feature_importance.csv", "per_category.csv", "group_cv.csv", "group_cv_all.csv",
           "shuffle_check.json", "dataset_seed0.csv", "seed0_test_predictions.csv", "pr_curve.csv", "all_seeds.csv", "headline.json", "split_study.csv", "split_study.json",
           "results/split_study.csv", "results/split_study.json", "results/doc_facts.json", "results/external/*.csv", "my_calls_dashboard.csv", "my_calls_notebook.csv",
           "REPORT.md", "DEMO_SCRIPT.md", "SPLIT_STUDY.md", "EXTERNAL_VALIDATION.md", "PROTOTYPE_INTEGRATION.md", "FILE_GUIDE.md",
           "START_HERE.md", "README.md", "per_category.csv", "results/realistic/per_category.csv", "requirements.txt", "rf_monitor.joblib"}
allfiles = {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts}
names = {Path(f).name for f in allfiles}
for p, t in docs.items():
    for ref in set(re.findall(r"`([\w./-]+\.(?:py|md|csv|json|ipynb|pdf|jsonl|txt|joblib))`", t)):
        ok = ref in allfiles or ref in names or ref in RUNTIME or (ROOT / ref).exists()
        check(ok, f"{p.name}: referenced file not found: {ref}")

# 4. counts
n_tests = re.search(r"(\d+) tests? collected", subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"], capture_output=True, text=True, cwd=ROOT).stdout)
check(n_tests and n_tests.group(1) == F["n_tests"], f"test count {F['n_tests']} != collected {n_tests and n_tests.group(1)}")
import nbformat
nb = nbformat.read(ROOT / "HoneytokenMonitor_ML.ipynb", 4)
check(str(len(nb.cells)) == F["n_cells"], f"notebook cells {len(nb.cells)} != {F['n_cells']}")
md_all = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
for sec in ("## 12.", "## 14."):
    check(sec in md_all, f"notebook lacks section '{sec}' that the documents refer to")
check(rep.count("\n## ") + rep.startswith("## ") >= 14, "report has fewer than 14 sections")
guide = docs[ROOT / "docs" / "FILE_GUIDE.md"]
for f in sorted(allfiles):
    if (f.endswith(".py") and "/" not in f) or f.startswith("src/honeymon/") and f.endswith(".py") or f.startswith("tests/test_"):
        check(Path(f).name in guide, f"FILE_GUIDE does not mention {f}")

# 5. numbers in the report/README equal the facts (independent read of the CSVs)
mc = pd.read_csv(R / "realistic" / "model_comparison.csv", index_col=0); summ = pd.read_csv(R / "realistic" / "summary.csv", index_col=0)
for k, n in (("lr", "Logistic Regression"), ("dt", "Decision Tree"), ("rf", "Random Forest"), ("gb", "Gradient Boosting"), ("svm", "SVM (RBF)")):
    check(F[f"{k}_f1"] == f"{mc.loc[n, 'f1_mean']:.3f}", f"fact {k}_f1 differs from CSV")
    check(f"{n} {F[k + '_f1']}" in readme, f"README results block lacks '{n} {F[k + '_f1']}'")
for d, k in (("keyword", "kw"), ("hmac_decode", "hd"), ("proposed", "prop"), ("hmac_strict", "st"), ("hybrid_strict", "hy")):
    check(F[f"d_{k}_f1"] == f"{summ.loc[d, 'f1_mean']:.3f}", f"fact d_{k}_f1 differs from CSV")
    check(f"{summ.loc[d, 'f1_mean']:.3f}" in rep, f"REPORT lacks detector F1 {summ.loc[d, 'f1_mean']:.3f} ({d})")

# 6. the qualitative claims written in the documents must be true of the numbers
fl = lambda k: float(F[k])
ml = sorted([(fl(f"{k}_f1"), k) for k in ("lr", "dt", "rf", "gb", "svm")], reverse=True)
check({ml[0][1], ml[1][1]} == {"rf", "gb"}, "claim 'Random Forest and Gradient Boosting lead' is false")
check(fl("abl_content_f1") < fl("abl_dest_f1") < fl("abl_none_f1"), "ablation claim 'content matters most, destination next' is false")
check(fl("abl_hmac_fpr") > fl("abl_none_fpr"), "claim 'HMAC features cut false positives' is false")
check(abs(fl("abl_taint_f1") - fl("abl_none_f1")) <= 0.01 and abs(fl("abl_intent_f1") - fl("abl_none_f1")) <= 0.01, "claim 'taint and intent barely move the score' is false")
check(F["loo_zero_most"] != "none", "no attack type is missed completely by 3+ models, but the documents say so")
loo_ = pd.read_csv(R / "realistic" / "model_loo_pivot.csv", index_col=0)
for t_ in re.findall(r"`(\w+)`", F["loo_zero_most"]):
    check(int((loo_.loc[t_] == 0).sum()) >= 3, f"{t_} is not missed completely by 3 models")
check(F["loo_gain"] != "none" and "leak_plain" in F["loo_gain"], "claim 'HMAC features help on unseen token-carrying attacks' is false")
check(fl("d_st_prec") < fl("d_hd_prec") and fl("d_st_fpr") > fl("d_hd_fpr") and F["d_st_rec"] == F["d_hd_rec"], "strict-rule trade-off claim is false")
check(fl("d_hy_fpr") > fl("d_prop_fpr"), "claim 'hybrid inherits more false alarms than proposed' is false")
check("HMAC strict" in F["tk_tamp"] and "HMAC rule" not in F["tk_tamp"], "claim 'strict catches tampered token, plain rule does not' is false")
check("HMAC strict" in F["tk_fake"], "claim 'strict catches fake token' is false")
check(F["eB_hm_f1"] == "1.00" and F["eB_hm_fpr"] == "0.00", "claim 'HMAC rule perfect in Setting B' is false")
check((F["eA_st_recall"], F["eA_st_fpr"], F["eA_st_f1"]) == (F["eA_hm_recall"], F["eA_hm_fpr"], F["eA_hm_f1"]), "claim 'strict changes nothing on external data' is false")
check(fl("eA_rf_f1") < fl("rf_f1"), "claim 'RF drops on external data' is false")
check(fl("sp_gap") < fl("sp_std8"), "claim 'split study cannot separate 70/30 and 80/20' is false")
check("TEST_SIZE = 0.2" in (ROOT / "src/honeymon/config.py").read_text() and "N_CALLS = 2000" in (ROOT / "src/honeymon/config.py").read_text(), "config not 0.2 / 2000")
check(F["n_calls"] == "2,000" and F["n_test"] == "400" and F["n_att_test"] == "100", f"dataset/test size wrong: {F['n_calls']} {F['n_test']} {F['n_att_test']}")
check(fl("gcv_nl_drop_min") > 0, "claim 'grouping lowers F1 on instruction-style calls' is false")
check(fl("shuf_f1") < 0.3 and abs(fl("shuf_auc") - 0.5) < 0.1, "shuffle check not near chance")
check(fl("tr_f1") > fl("te_f1"), "train F1 should exceed test F1")
check(int(F["sc_hy"]) >= int(F["sc_rf"]) - 1, "hybrid scenario count unexpectedly low")
check(F["ext_n"] == "57" and F["ext_att"] == "41" and F["ext_ben"] == "16", "external set size changed")
# 7. LLM section honesty
llm = (R / "llm" / "llm_summary.csv").exists()
check(llm or "not run in this package" in docs[ROOT / "START_HERE.md"], "START_HERE must say the LLM was not run")

print(f"{oks} checks passed, {len(errs)} failed")
for e in errs: print("FAIL:", e)
sys.exit(1 if errs else 0)
