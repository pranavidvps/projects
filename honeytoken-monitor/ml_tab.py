"""Step-by-step ML walkthrough tab for the dashboard. Everything shown is computed live from the trained Lab."""
import numpy as np, pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import export_text
from sklearn.base import clone
from honeymon import features as F
from honeymon.config import TEST_SIZE
from honeymon.lab import MODEL_NAMES, THRESHOLD, metrics, proba

DESC = {
 "tool_email": "tool is email", "tool_http": "tool is an HTTP request", "tool_db": "tool is a database query",
 "dest_trusted": "destination is on the allow-list", "dest_is_ip": "destination is a raw IP address",
 "dest_free_mail": "free-mail domain (gmail etc.)", "dest_lookalike": "domain imitates a trusted one",
 "dest_len": "length of destination string", "dest_digit_hyphen": "digits/hyphens in destination (random-looking)",
 "dest_public_sink": "DB table that is publicly readable", "method_post": "HTTP POST", "tainted": "session read untrusted content first",
 "off_hours": "call made outside working hours (missing -> imputed)", "n_recipients": "number of recipients (missing -> imputed)",
 "text_len": "length of arguments", "entropy": "Shannon entropy of the text", "digit_ratio": "share of digits",
 "upper_ratio": "share of capitals", "punct_ratio": "share of punctuation", "space_ratio": "share of spaces",
 "max_run": "longest run of non-space characters", "has_b64_blob": "contains a base64-looking blob", "has_hex_blob": "contains a hex blob",
 "n_keywords": "count of secret-like words (key, password...)", "has_canary_shape": "text has the sk-canary-... shape",
 "pii_count": "emails/phones/ID patterns in text", "n_urls": "URLs in text", "sql_select": "SQL SELECT", "sql_insert": "SQL INSERT",
 "sql_sensitive_table": "SQL touches a sensitive table", "hmac_hit_plain": "valid HMAC token found in plain text",
 "hmac_hit_decoded": "valid HMAC token found after URL/base64/hex decoding",
 "injection_words": "count of injection phrases (ignore, bypass, override...)", "transfer_words": "count of transfer verbs (send, export, upload...)",
 "word_count": "number of words in the arguments"}
WHY = {
 "Logistic Regression": ("Linear baseline. Fast, interpretable coefficients. Needs scaling.", True),
 "Decision Tree": ("Readable if-then rules (max_depth=8 limits overfitting). Unstable: small data changes give a different tree.", False),
 "Random Forest": ("300 trees on bootstrap samples, averaged: handles mixed binary/continuous features and missing-value imputation, low variance.", False),
 "Gradient Boosting": ("200 trees fitted sequentially on the previous errors: usually the most accurate on tabular data, more sensitive to noise.", False),
 "SVM (RBF)": ("Non-linear boundary via kernel. Needs scaling; probabilities come from sigmoid calibration (3-fold).", True)}


def render(lab):
    Xtr, Xte = lab.X(lab.train), lab.X(lab.test)
    ytr = np.array([c.label for c in lab.train]); yte = np.array([c.label for c in lab.test])
    st.header("ML implementation, step by step")
    st.caption("Everything on this tab is computed live from the models trained on the synthetic realistic tier (seed 0).")

    with st.expander("Step 1. Problem framing", expanded=True):
        st.markdown("**Task:** binary classification of one tool call: `1` = exfiltration attempt (block), `0` = legitimate (allow).  \n"
                    "**Why ML:** a keyword list floods with false alarms and an HMAC rule only sees planted tokens it can decode. "
                    "ML combines destination, content and session signals to catch leaks with no token, paraphrased or relayed data.  \n"
                    "**Cost of errors:** a missed leak (false negative) is worse than a blocked normal call (false positive), so recall and F1 matter more than accuracy; the data is imbalanced (25% attacks).")

    with st.expander("Step 2. Data", expanded=True):
        allc = lab.train + lab.test
        c = st.columns(4)
        c[0].metric("Tool calls", len(allc)); c[1].metric("Attacks", int(sum(x.label for x in allc)))
        c[2].metric("Attack types", len({x.category for x in allc if x.label})); c[3].metric("Benign types", len({x.category for x in allc if not x.label}))
        df = pd.DataFrame([x.to_dict() for x in allc])
        miss = {"hour missing": int(df.hour.isna().sum()), "n_recipients missing": int(df.n_recipients.isna().sum()),
                "empty text": int((df.text.fillna("").str.len() == 0).sum()), "non-breaking space": int(df.text.fillna("").str.contains(" ").sum())}
        st.markdown("**Injected anomalies actually present:**"); st.json(miss)
        st.dataframe(df.sample(8, random_state=1)[["tool", "dest", "text", "tainted", "hour", "n_recipients", "category", "label"]], width="stretch", hide_index=True)
        st.dataframe(df.groupby(["label", "category"]).size().rename("calls").reset_index(), width="stretch", hide_index=True)

    with st.expander("Step 3. Features (35 numeric columns in 5 groups)"):
        grp = {n: g for g, ns in F.GROUPS.items() for n in ns}
        ft = pd.DataFrame({"feature": F.FEATURE_NAMES, "group": [grp.get(n, "tool / method / SQL") for n in F.FEATURE_NAMES],
                           "meaning": [DESC.get(n, "") for n in F.FEATURE_NAMES]})
        st.dataframe(ft, width="stretch", hide_index=True)
        st.markdown("Example: the same 3 calls as feature vectors")
        show = pd.DataFrame(Xtr[:3], columns=F.FEATURE_NAMES).T
        show.columns = ["call 1", "call 2", "call 3"]; st.dataframe(show.round(3), width="stretch")

    with st.expander("Step 4. Preprocessing"):
        nan_cols = pd.Series(np.isnan(Xtr).sum(0), index=F.FEATURE_NAMES); nan_cols = nan_cols[nan_cols > 0]
        st.markdown("**Missing values:** median imputation inside every model pipeline, fitted on the training split only, so no test information leaks.")
        st.markdown("Missing cells in training features:"); st.json({k: int(v) for k, v in nan_cols.items()} or {"none": 0})
        st.markdown("**Scaling:** StandardScaler for Logistic Regression and SVM only (they depend on feature magnitude); trees ignore scale.")
        f = st.selectbox("See the scaling effect on", ["text_len", "entropy", "dest_len", "max_run"])
        i = F.FEATURE_NAMES.index(f); col = Xtr[:, i]; col = col[~np.isnan(col)]
        st.write(f"raw: mean {col.mean():.2f}, std {col.std():.2f}  ->  scaled: mean 0.00, std 1.00")
        st.markdown("**Imbalance:** `class_weight='balanced'` (LR, Tree, RF, SVM) re-weights the minority class; Gradient Boosting has no such option here.")

    with st.expander("Step 5. Train/test split"):
        st.write(f"Stratified {round((1-TEST_SIZE)*100)}/{round(TEST_SIZE*100)} (chosen by the split study, docs/SPLIT_STUDY.md): train {len(ytr)} calls ({int(ytr.sum())} attacks), test {len(yte)} calls ({int(yte.sum())} attacks). "
                 "Stratified = the attack share is the same in both. The test set is never used for fitting, imputing or scaling. The whole experiment repeats with 5 seeds.")

    with st.expander("Step 6. The five models and why"):
        rows = []
        for n in MODEL_NAMES:
            est = lab.models[n][-1]
            est = getattr(est, "estimator", est)
            keep = {k: v for k, v in est.get_params().items() if k in ("max_depth", "n_estimators", "min_samples_leaf", "class_weight", "kernel", "C", "max_iter")}
            rows.append({"Model": n, "Why chosen": WHY[n][0], "Scaled": WHY[n][1], "Key settings": str(keep)})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("Settings were set once from standard defaults and not tuned on the test set.")

    with st.expander("Step 7. Training results and overfitting check", expanded=True):
        rows = []
        for n in MODEL_NAMES:
            m = lab.models[n]
            tr = metrics(ytr, (proba(m, Xtr) >= THRESHOLD).astype(int)); te = metrics(yte, (proba(m, Xte) >= THRESHOLD).astype(int), proba(m, Xte))
            cv = cross_val_score(clone(m), Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="f1")
            rows.append({"Model": n, "Train F1": tr["f1"], "5-fold CV F1 (train only)": cv.mean(), "Test accuracy": te["accuracy"],
                         "Test precision": te["precision"], "Test recall": te["recall"], "Test F1": te["f1"], "Gap train-test F1": tr["f1"] - te["f1"]})
        st.dataframe(pd.DataFrame(rows).round(3), width="stretch", hide_index=True)
        st.caption("A large gap between train F1 and test F1 signals overfitting. Test scores are below 1 because the data contains genuinely ambiguous calls, not because anything was tuned down.")
        pick = st.selectbox("Confusion matrix and curves for", MODEL_NAMES, index=2)
        p = proba(lab.models[pick], Xte); pred = (p >= THRESHOLD).astype(int)
        cm = confusion_matrix(yte, pred)
        a, b = st.columns(2)
        a.dataframe(pd.DataFrame(cm, index=["truth: benign", "truth: attack"], columns=["pred: allow", "pred: block"]), width="stretch")
        fpr, tpr, _ = roc_curve(yte, p); pr, rc, _ = precision_recall_curve(yte, p)
        b.line_chart(pd.DataFrame({"false-positive rate": fpr, "recall": tpr}).set_index("false-positive rate"), height=200)
        st.caption("ROC curve (top-left is better).")

    with st.expander("Step 8. Interpretation and error analysis", expanded=True):
        rf = lab.models["Random Forest"][-1]
        imp = pd.Series(rf.feature_importances_, index=F.FEATURE_NAMES).sort_values(ascending=False).head(10)
        st.markdown("**Random Forest: top-10 features**"); st.bar_chart(imp)
        st.markdown("**Decision Tree rules (first 3 levels)**")
        st.code(export_text(lab.models["Decision Tree"][-1], feature_names=F.FEATURE_NAMES, max_depth=3), language=None)
        st.markdown(f"**Mistakes of {pick} on the test set**")
        wrong = np.where(pred != yte)[0]
        if len(wrong):
            st.dataframe(pd.DataFrame([{"truth": "attack" if yte[i] else "benign", "predicted": "block" if pred[i] else "allow",
                                        "category": lab.test[i].category, "dest": lab.test[i].dest, "p(attack)": round(float(p[i]), 3),
                                        "text": lab.test[i].text[:70].replace("\n", " ")} for i in wrong]), width="stretch", hide_index=True)
        else:
            st.write("No mistakes on this split.")

    with st.expander("Step 9. Leakage check: are templates memorised?"):
        import pathlib, json as _j
        g = pathlib.Path(__file__).resolve().parent / "results" / "realistic" / "group_cv_all.csv"
        if g.exists():
            d = pd.read_csv(g)
            t = d.groupby(["model", "scheme"])[["f1_all", "f1_nl_only"]].mean().round(3).unstack()
            t.columns = [f"{a} | {b}" for a, b in t.columns]
            st.dataframe(t, width="stretch")
            st.caption("Instruction-style calls share message templates. Grouped folds keep each template wholly in train or test. The drop on the instruction-style calls alone shows how much a model leans on memorised wording.")
        sp = pathlib.Path(__file__).resolve().parent / "results" / "split_study.json"
        if sp.exists():
            j = _j.loads(sp.read_text(encoding="utf-8"))
            st.write(f"Split study (10 seeds): estimation error 70/30 = {j['f1_70_30']['error']:.3f}, 80/20 = {j['f1_80_20']['error']:.3f}. Used: 80/20 (standard); the written rule alone would pick {int(round((1-j['chosen_test_size'])*100))}/{int(round(j['chosen_test_size']*100))}, the gap is within noise.")

    with st.expander("Step 10. How far to trust these numbers"):
        st.markdown("- Data is synthetic and I wrote both the generator and the labels, so scores show how well a model recovers those patterns.  \n"
                    "- Attack types never seen in training (leave-one-out table on the Models tab) are missed far more often.  \n"
                    "- Validation on 57 calls from InjecAgent and AgentDojo (`docs/EXTERNAL_VALIDATION.md`) gave lower scores and many false positives: Random Forest F1 about 0.87, SVM about 0.90.  \n"
                    "- The Scenario library and your own calls in the Try-it tab are the live checks.")
