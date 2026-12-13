"""PulmoGuard live demo for a class presentation (about 1 minute).

Shows the pipeline running end to end on the real Exasens data:
  1. load and audit the data
  2. train and compare models (5-fold cross-validation)
  3. simulate live monitoring: patients arrive one by one, the model scores each,
     explains the score with SHAP, and raises an alert when risk is high.

Run from the project folder:   python src/demo.py
Faster (skip training, use saved model):   python src/demo.py --fast
"""
import sys
import time
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from config import SEED
from preprocess_clinical import data_quality, load_exasens, build_dataset

warnings.filterwarnings("ignore")
FAST = "--fast" in sys.argv
PAUSE = 0.6


def step(n, title):
    print(f"\n{'=' * 64}\n STEP {n}: {title}\n{'=' * 64}")
    time.sleep(PAUSE)


print("\n  PulmoGuard - explainable COPD risk monitoring (live demo)")
print("  Research prototype, not for clinical use.\n")

step(1, "Load and audit the data (Exasens, UCI)")
full = data_quality(load_exasens())
print(f"  Loaded {len(full)} patients: " +
      ", ".join(f"{k} {v}" for k, v in full.Diagnosis.value_counts().items()))
print(f"  Saliva measured for only {int(full.has_saliva.sum())} patients -> never imputed")
print(f"  Duplicated 'Infected' records found: {int(full.demo_duplicate.sum())} -> removed")
X, y, _, df = build_dataset("binary", "demographics")
print(f"  Clean cohort: {len(y)} patients ({int(y.sum())} COPD), features: {list(X.columns)}")

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

step(2, "Train and compare models (5-fold cross-validation)")
if FAST:
    print("  --fast: skipping comparison")
else:
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for name, m in [("Logistic regression", model),
                    ("Random forest", make_pipeline(StandardScaler(),
                                                    RandomForestClassifier(300, random_state=SEED)))]:
        s = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="roc_auc")
        print(f"  {name:20s} AUC = {s.mean():.3f} +/- {s.std():.3f}")
        time.sleep(PAUSE / 2)
model.fit(X_tr, y_tr)
p_te = model.predict_proba(X_te)[:, 1]
print(f"\n  Held-out test AUC (unseen {len(y_te)} patients): {roc_auc_score(y_te, p_te):.3f}")
print(f"  Age alone, no model:                       {roc_auc_score(y_te, X_te['Age']):.3f}"
      "   <- the age gap explains most of it")

step(3, "Live monitoring simulation: patients arrive one by one")
import shap  # noqa: E402
explainer = shap.Explainer(lambda Z: model.predict_proba(Z)[:, 1],
                           shap.maskers.Independent(X_tr.values, max_samples=100),
                           feature_names=list(X.columns), seed=SEED)
smoke = {1: "non-smoker", 2: "ex-smoker", 3: "active smoker"}
rng = np.random.default_rng(7)
idx = rng.choice(len(X_te), size=6, replace=False)
for k, i in enumerate(idx, 1):
    row = X_te.iloc[[i]]
    p = float(model.predict_proba(row)[0, 1])
    sv = explainer(row.values).values[0]
    truth = df.loc[X_te.index[i], "Diagnosis"]
    level = "HIGH" if p >= 0.5 else "MODERATE" if p >= 0.25 else "LOW"
    r = row.iloc[0]
    print(f"\n  [reading {k}] patient: age {int(r.Age)}, "
          f"{'male' if r.Gender == 1 else 'female'}, {smoke[int(r.Smoking)]}")
    time.sleep(PAUSE)
    print(f"    COPD risk: {p:5.1%}   level: {level}")
    reasons = sorted(zip(X.columns, sv), key=lambda t: -abs(t[1]))
    print("    why: " + "; ".join(f"{f} {'raises' if v > 0 else 'lowers'} risk by {abs(v):.2f}"
                                  for f, v in reasons))
    if level == "HIGH":
        print("    >>> ALERT sent to clinician (with the reasons above)")
    print(f"    actual diagnosis in dataset: {truth}")
    time.sleep(PAUSE)

print("\n  Demo finished. Full results: results/RESULTS.md | dashboard: "
      "streamlit run app/dashboard.py\n")
