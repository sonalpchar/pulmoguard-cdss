"""Layer 3b: acoustic branch, handcrafted features (experiments E2 and E4).

E2  Severity grading COPD0..COPD4 on RespiratoryDatabase@TR.
    Segment-level random forest, evaluated with patient-grouped stratified 5-fold CV
    (all segments of one patient stay in the same fold). Segment probabilities are
    averaged per patient, so every metric below is reported per PATIENT.
E4  External test on ICBHI 2017. ICBHI has diagnoses, not GOLD grades, so the model is
    retrained on RespiratoryDatabase@TR as "COPD present" (COPD1-4) vs "not" (COPD0) and
    tested on ICBHI COPD vs Healthy patients. COPD0 means at-risk, not healthy, so treat
    this as a transfer check, not a like-for-like test.

Usage:  python src/train_acoustic.py          (E2, plus E4 if ICBHI features exist)
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

from config import N_FOLDS, PROCESSED, RESULTS, SEED
from preprocess_audio import SEVERITY

warnings.filterwarnings("ignore")
META = ["patient", "file", "segment", "label"]


def load(name):
    f = PROCESSED / f"audio_features_{name}.csv"
    if not f.exists():
        raise SystemExit(f"Missing {f}. Run: python src/preprocess_audio.py {name}")
    return pd.read_csv(f)


def rf(n_classes):
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                                  n_jobs=-1, random_state=SEED)


def patient_level(df, proba, classes):
    P = pd.DataFrame(proba, columns=classes)
    P["patient"] = df["patient"].values
    agg = P.groupby("patient").mean()
    truth = df.groupby("patient")["label"].first().loc[agg.index]
    return agg, truth


def severity_cv(df):
    feats = [c for c in df.columns if c not in META]
    y = df["label"].map({c: i for i, c in enumerate(SEVERITY)}).values
    groups = df["patient"].values
    n_pat = df.groupby("label").patient.nunique()
    folds = int(min(N_FOLDS, n_pat.min()))
    if folds < 2:
        raise SystemExit(f"Each severity class needs at least 2 patients; got {n_pat.to_dict()}")
    cv = StratifiedGroupKFold(folds, shuffle=True, random_state=SEED)
    proba = np.zeros((len(df), len(SEVERITY)))
    for tr, va in cv.split(df, y, groups):
        m = rf(len(SEVERITY)).fit(df.iloc[tr][feats], y[tr])
        proba[np.ix_(va, m.classes_)] = m.predict_proba(df.iloc[va][feats])
    agg, truth = patient_level(df, proba, SEVERITY)
    t = truth.map({c: i for i, c in enumerate(SEVERITY)}).values
    pred = agg.values.argmax(1)
    metrics = {
        "patients": int(len(agg)), "segments": int(len(df)), "folds": folds,
        "accuracy": accuracy_score(t, pred), "f1_macro": f1_score(t, pred, average="macro"),
        "kappa_quadratic": cohen_kappa_score(t, pred, weights="quadratic"),
        "within_one_grade": float(np.mean(np.abs(t - pred) <= 1)),
    }
    agg.assign(true=truth).to_csv(RESULTS / "acoustic_oof_patient_proba.csv")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(t, pred, labels=range(5)),
                           display_labels=SEVERITY).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Severity grading (patient level, CV)")
    fig.tight_layout(); fig.savefig(RESULTS / "acoustic_confusion.png", dpi=150); plt.close(fig)

    # Explain the final model: which sound features drive the severity grade
    final = rf(len(SEVERITY)).fit(df[feats], y)
    sample = df[feats].sample(min(400, len(df)), random_state=SEED)
    sv = shap.TreeExplainer(final).shap_values(sample)
    sv = np.stack(sv, -1) if isinstance(sv, list) else sv          # (n, features, classes)
    imp = pd.Series(np.abs(sv).mean((0, 2)), index=feats).sort_values(ascending=False)
    metrics["top_sound_features"] = imp.head(10).round(4).to_dict()
    imp.head(15)[::-1].plot.barh(figsize=(6, 5), title="Acoustic branch: mean |SHAP| (top 15)")
    plt.tight_layout(); plt.savefig(RESULTS / "acoustic_shap_bar.png", dpi=150); plt.close("all")
    joblib.dump({"model": final, "features": feats}, RESULTS / "acoustic_rf_severity.joblib")
    return metrics, feats


def external_icbhi(train, feats):
    f = PROCESSED / "audio_features_icbhi.csv"
    if not f.exists():
        return None
    test = pd.read_csv(f)
    test = test[test["label"].isin(["COPD", "Healthy"])]
    if test["label"].nunique() < 2:
        return {"note": "ICBHI needs both COPD and Healthy patients for E4"}
    ytr = (train["label"] != "COPD0").astype(int).values
    m = rf(2).fit(train[feats], ytr)
    p = m.predict_proba(test[feats])[:, 1]
    per = pd.DataFrame({"patient": test["patient"].values, "p": p}).groupby("patient")["p"].mean()
    truth = (test.groupby("patient")["label"].first().loc[per.index] == "COPD").astype(int)
    return {"patients": int(len(per)), "copd_patients": int(truth.sum()),
            "auc_patient": roc_auc_score(truth, per),
            "accuracy_at_0.5": accuracy_score(truth, (per >= 0.5).astype(int))}


def main():
    df = load("respdb")
    sev, feats = severity_cv(df)
    print("E2 severity (patient level):",
          {k: round(v, 3) for k, v in sev.items() if isinstance(v, float)})
    ext = external_icbhi(df, feats)
    if ext:
        print("E4 ICBHI external:", {k: round(v, 3) if isinstance(v, float) else v
                                     for k, v in ext.items()})
    json.dump({"E2_severity": sev, "E4_icbhi_external": ext},
              open(RESULTS / "acoustic_summary.json", "w"), indent=2, default=float)
    print(f"Saved to {RESULTS}")


if __name__ == "__main__":
    main()
