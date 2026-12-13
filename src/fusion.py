"""Layer 4: late fusion of the clinical and acoustic branches (experiment E3).

Runs on RespiratoryDatabase@TR only, because it is the one free dataset with lung sounds
AND clinical data for the same patients. Needs:
  * results/acoustic_oof_patient_proba.csv   (written by train_acoustic.py)
  * data/raw/respiratorydb_tr_clinical.csv   (you build it: patient_id + numeric clinical
    columns such as FEV1, FVC, FEV1/FVC, SGRQ-C total, age, smoking pack-years)

Compares four patient-level severity graders, all with out-of-fold predictions:
  clinical only | acoustic only | weighted average (w = 0.5) | stacking (logistic regression)

Usage:  python src/fusion.py
"""
import json
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import N_FOLDS, RESPDB_TR_CLINICAL, RESULTS, SEED
from preprocess_audio import SEVERITY, norm_id

warnings.filterwarnings("ignore")


def metrics(t, proba):
    pred = proba.argmax(1)
    return {"accuracy": accuracy_score(t, pred), "f1_macro": f1_score(t, pred, average="macro"),
            "kappa_quadratic": cohen_kappa_score(t, pred, weights="quadratic"),
            "within_one_grade": float(np.mean(np.abs(t - pred) <= 1))}


def full_proba(model, X, y, cv):
    """Out-of-fold probabilities with a column for every grade, even if a fold misses one."""
    out = np.zeros((len(y), len(SEVERITY)))
    for tr, va in cv.split(X, y):
        m = model.fit(X[tr], y[tr])
        out[np.ix_(va, m.classes_)] = m.predict_proba(X[va])
    return out


def main():
    ac_file = RESULTS / "acoustic_oof_patient_proba.csv"
    if not ac_file.exists() or not RESPDB_TR_CLINICAL.exists():
        raise SystemExit(f"Need {ac_file} (run train_acoustic.py) and {RESPDB_TR_CLINICAL}.")
    ac = pd.read_csv(ac_file, index_col=0)
    ac.index = ac.index.astype(str).map(norm_id)
    cl = pd.read_csv(RESPDB_TR_CLINICAL)
    id_col = next(c for c in cl.columns if re.search(r"patient|id", c, re.I))
    cl.index = cl.pop(id_col).astype(str).map(norm_id)
    cl = cl.select_dtypes("number")
    common = ac.index.intersection(cl.index)
    if len(common) < 10:
        raise SystemExit(f"Only {len(common)} patients match between the two files; check ids.")
    ac, cl = ac.loc[common], cl.loc[common]
    t = ac["true"].map({c: i for i, c in enumerate(SEVERITY)}).values
    P_ac = ac[SEVERITY].values

    folds = int(min(N_FOLDS, np.bincount(t).min()))
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    clin = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         RandomForestClassifier(400, class_weight="balanced", random_state=SEED))
    P_cl = full_proba(clin, cl.values, t, cv)

    P_avg = 0.5 * P_cl + 0.5 * P_ac
    stack = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    P_stack = full_proba(stack, np.hstack([P_cl, P_ac]), t, cv)

    res = {"patients": int(len(t)), "clinical_columns": list(cl.columns),
           "clinical_only": metrics(t, P_cl), "acoustic_only": metrics(t, P_ac),
           "late_fusion_average": metrics(t, P_avg), "stacking": metrics(t, P_stack)}
    json.dump(res, open(RESULTS / "fusion_summary.json", "w"), indent=2, default=float)
    print(pd.DataFrame({k: v for k, v in res.items() if isinstance(v, dict)}).T.round(3))


if __name__ == "__main__":
    main()
