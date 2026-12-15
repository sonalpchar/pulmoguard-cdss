"""Build the interactive website in app/web/.

Trains the demographics logistic-regression model the same way as train_clinical.py,
then writes its coefficients, scaler, training background, test-set predictions and the
results from results/ (run train_clinical.py and explain.py first) into four pages:

  login_template.html      -> index.html      log-in page (the entry point)
  dashboard_template.html  -> dashboard.html  patient list: the 64 test patients with COPD risk
  patient_template.html    -> patient.html    one patient: risk explorer, model check, data
  analysis_template.html   -> analysis.html   nine interactive analyses

Each page is self-contained: theme.css replaces __THEME_CSS__, auth.js replaces __AUTH_JS__
and the model JSON replaces __MODEL_JSON__.

Usage:  python src/build_web_app.py
Then open app/web/index.html in a browser, or serve it:
        python -m http.server 8000 --directory app/web   ->  http://localhost:8000
"""
import json
from pathlib import Path
import numpy as np
from config import SEED, TEST_SIZE
from preprocess_clinical import build_dataset, data_quality, load_exasens
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, roc_curve

X, y, names, df = build_dataset("binary", "demographics")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                 ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]).fit(X_tr, y_tr)
p_te = pipe.predict_proba(X_te)[:, 1]
auc = roc_auc_score(y_te, p_te)
sc, clf = pipe.named_steps["scale"], pipe.named_steps["clf"]
feats = list(X.columns)

# cross-validated AUC, 5x5 as in the paper
cv_aucs = []
for r in range(5):
    pr = cross_val_predict(pipe, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED + r),
                           method="predict_proba")[:, 1]
    cv_aucs.append(roc_auc_score(y_tr, pr))

full = data_quality(load_exasens())
out = {
    "features": feats,
    "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(),
    "coef": clf.coef_[0].round(6).tolist(), "intercept": float(round(clf.intercept_[0], 6)),
    "background": X_tr[feats].astype(int).values.tolist(),
    "test": [{"id": str(df.loc[i, "ID"]), "dx": df.loc[i, "Diagnosis"], "gender": int(X_te.loc[i, "Gender"]),
              "age": int(X_te.loc[i, "Age"]), "smoking": int(X_te.loc[i, "Smoking"]), "y": int(t),
              "p": round(float(p), 4)} for i, t, p in zip(X_te.index, y_te, p_te)],
    "cohort": [{"dx": d, "age": int(a), "gender": int(g), "smoking": int(s)}
               for d, a, g, s in zip(df.Diagnosis, df.Age, df.Gender, df.Smoking)],
    "metrics": {"test_auc": round(auc, 3), "cv_auc": round(float(np.mean(cv_aucs)), 3),
                "cv_sd": round(float(np.std(cv_aucs, ddof=1)), 3),
                "age_only_auc": round(roc_auc_score(y, df.Age), 3),
                "n_cohort": int(len(y)), "n_copd": int(y.sum()), "n_train": int(len(y_tr)), "n_test": int(len(y_te))},
    "audit": {"n_raw": int(len(full)), "saliva_measured": int(full.has_saliva.sum()),
              "duplicates": int(full.demo_duplicate.sum()), "suspect": int(full.saliva_suspect.sum()),
              "by_dx": full.Diagnosis.value_counts().to_dict()},
}
ROOT = Path(__file__).resolve().parents[1]
RES, WEB = ROOT / "results", ROOT / "app" / "web"
import pandas as pd
cv = pd.read_csv(RES / "clinical_cv_demographics_binary.csv")
out["models"] = [{"model": r.Model, "smote": bool(r.SMOTE), "auc": round(float(r.AUC), 4), "sd": round(float(r.AUC_sd), 4)}
                 for r in cv.itertuples()]
labels = {"demographics": "Age, gender, smoking: all patients", "saliva_demo": "Saliva patients, without saliva",
          "saliva": "Saliva patients, with saliva", "saliva_all": "With saliva, incl. 10 suspect rows"}
out["cohorts"] = []
for key, label in labels.items():
    f = RES / f"clinical_summary_{key}_binary.json"
    if f.exists():
        d = json.load(open(f))
        out["cohorts"].append({"key": key, "label": label, "n": sum(d["class_counts"].values()),
                               "model": d["best_model"].replace("LogisticRegression", "logistic regression")
                               .replace("RandomForest", "random forest"),
                               "auc": round(d["cv"]["AUC"], 4), "sd": round(d["cv"]["AUC_sd"], 4)})
ex = json.load(open(RES / "explain_summary_demographics_binary.json"))
out["explain"] = {"shap": ex["shap_importance"], "lime": ex["lime_importance"]}

theme = (WEB / "theme.css").read_text(encoding="utf-8")
auth = (WEB / "auth.js").read_text(encoding="utf-8")
data = json.dumps(out)
PAGES = (("login_template.html", "index.html"), ("dashboard_template.html", "dashboard.html"),
         ("patient_template.html", "patient.html"), ("analysis_template.html", "analysis.html"))
for tpl, page in PAGES:
    html = (WEB / tpl).read_text(encoding="utf-8")
    html = html.replace("__THEME_CSS__", theme).replace("__AUTH_JS__", auth).replace("__MODEL_JSON__", data)
    (WEB / page).write_text(html, encoding="utf-8")
    print(f"Wrote {WEB / page}")
m = out["metrics"]
print(f"CV AUC {m['cv_auc']} +/- {m['cv_sd']} | test AUC {m['test_auc']} | age alone {m['age_only_auc']}")
