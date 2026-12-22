"""Run this before a demo.  python preflight.py   (about 1 minute)"""
import subprocess, sys
from pathlib import Path
root = Path(__file__).parent; ok = True
def step(name, fn):
    global ok
    try: fn(); print(f"[ OK ] {name}")
    except Exception as e: ok = False; print(f"[FAIL] {name}: {e}")
def tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-300:]
def results():
    need = ["summary.csv", "headline.json", "monitor_log.jsonl", "ablation.csv", "model_comparison.csv", "model_loo_pivot.csv", "shuffle_check.json",
            "figures/fig1_comparison.png", "figures/fig2_recall_by_attack.png", "figures/fig3_leave_one_out.png", "figures/fig5_confusion_matrices.png"]
    for d in ("realistic", "hard", "standard"):
        for f in need:
            assert (root / "results" / d / f).exists(), f"missing results/{d}/{f} -> run run_experiments.py, run_model_comparison.py, make_figures.py"
def dashboard():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(root / "dashboard.py"), default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    def click(label):
        labels = [b.label for b in at.button]; at.button[labels.index(label)].click().run(); assert not at.exception, [e.value for e in at.exception]
    click("Test this example"); click("Compare token types"); click("Run all scenarios"); click("Inspect my call"); click("Give me a random tool call"); click("Reveal"); click("Run agent")
step("unit tests", tests); step("result files present", results); step("dashboard: results, models, scenarios, hands-on, agent demo", dashboard)
print("\nREADY" if ok else "\nFIX THE FAILURES ABOVE BEFORE THE DEMO"); sys.exit(0 if ok else 1)
