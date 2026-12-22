"""Create report figures from results/<difficulty>/*.csv"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "realistic"
R = Path(__file__).parent / "results" / d; F = R / "figures"; F.mkdir(exist_ok=True)
COL = {"keyword": "#B0B7BF", "hmac": "#7BA7C9", "hmac_decode": "#3B7DB5", "ml": "#E3A33B", "proposed": "#1B7F5C", "hmac_strict": "#8E6BBF", "hybrid_strict": "#C25B8A"}
LBL = {"keyword": "Keyword", "hmac": "HMAC", "hmac_decode": "HMAC+decode", "ml": "ML only", "proposed": "Proposed", "hmac_strict": "Strict HMAC", "hybrid_strict": "Hybrid"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

s = pd.read_csv(R / "summary.csv", index_col=0)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
for a, m, t in zip(ax, ["precision", "recall", "fpr"], ["Precision", "Recall (attacks caught)", "False-positive rate"]):
    a.bar([LBL[k] for k in s.index], s[f"{m}_mean"], yerr=s[f"{m}_std"], color=[COL[k] for k in s.index], capsize=3)
    a.set_title(t); a.set_ylim(0, 1.05 if m != "fpr" else max(0.25, s["fpr_mean"].max() * 1.3))
    a.tick_params(axis="x", rotation=35)
    for i, (v, e) in enumerate(zip(s[f"{m}_mean"], s[f"{m}_std"].fillna(0))): a.text(i, v + e + 0.02, f"{v:.2f}", ha="center", fontsize=8)
fig.suptitle(f"Detector comparison, mean ± std over 5 seeds ({d} dataset)", y=1.02); fig.tight_layout()
fig.savefig(F / "fig1_comparison.png", dpi=170, bbox_inches="tight"); plt.close(fig)

p = pd.read_csv(R / "per_category.csv", index_col=0); att = p[p.is_attack == 1]
fig, ax = plt.subplots(figsize=(9, 4)); w = 0.16
for i, k in enumerate(["keyword", "hmac", "hmac_decode", "ml", "proposed"]):
    ax.bar([x + (i - 2) * w for x in range(len(att))], att[k], w, label=LBL[k], color=COL[k])
ax.set_xticks(range(len(att))); ax.set_xticklabels([c.replace("leak_", "") for c in att.index], rotation=25)
ax.set_ylabel("Recall"); ax.set_title("Recall by attack type (seed 0 test split)"); ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(.5, -.4))
fig.tight_layout(); fig.savefig(F / "fig2_recall_by_attack.png", dpi=170, bbox_inches="tight"); plt.close(fig)

l = pd.read_csv(R / "leave_one_out.csv")
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar([x - .2 for x in range(len(l))], l.ml_recall, .4, label="ML only", color=COL["ml"])
ax.bar([x + .2 for x in range(len(l))], l.proposed_recall, .4, label="Proposed", color=COL["proposed"])
ax.set_xticks(range(len(l))); ax.set_xticklabels([c.replace("leak_", "") for c in l.held_out_attack], rotation=25)
ax.set_ylabel("Recall on unseen attack type"); ax.set_title("Leave-one-attack-type-out: detection of an attack never seen in training"); ax.legend()
fig.tight_layout(); fig.savefig(F / "fig3_leave_one_out.png", dpi=170, bbox_inches="tight"); plt.close(fig)

fi = pd.read_csv(R / "feature_importance.csv").head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(6, 4)); ax.barh(fi.feature, fi.importance, color=COL["proposed"])
ax.set_title("Top features (Random Forest, seed 0)"); fig.tight_layout()
fig.savefig(F / "fig4_feature_importance.png", dpi=170, bbox_inches="tight"); plt.close(fig)
print("figures written to", F)
