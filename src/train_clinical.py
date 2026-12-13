"""Layer 3a: clinical branch (experiment E1).

Compares six classifiers with stratified 5-fold CV on the training split, with and
without SMOTE. SMOTE runs inside each training fold only (imblearn Pipeline), so no
synthetic sample ever reaches a validation or test fold. The best model by CV AUC is
refit on the full training split and scored once on the held-out 20% test split.

Usage:  python src/train_clinical.py [binary|multiclass] [demographics|saliva|saliva_all]
"""
import json
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, confusion_matrix, f1_score, roc_auc_score,
                             roc_curve, accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import N_FOLDS, N_REPEATS, RESULTS, SEED, TEST_SIZE
from preprocess_clinical import build_dataset

warnings.filterwarnings("ignore")


def model_zoo(n_classes):
    zoo = {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "SVM": SVC(probability=True, random_state=SEED),
    }
    try:
        from xgboost import XGBClassifier
        zoo["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                       eval_metric="logloss", random_state=SEED, verbosity=0)
    except ImportError:
        print("xgboost not installed - skipping")
    try:
        from lightgbm import LGBMClassifier
        zoo["LightGBM"] = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                         min_child_samples=5, random_state=SEED, verbose=-1)
    except ImportError:
        print("lightgbm not installed - skipping")
    try:
        from catboost import CatBoostClassifier
        zoo["CatBoost"] = CatBoostClassifier(iterations=300, depth=4, random_seed=SEED, verbose=0,
                                                allow_writing_files=False)
    except ImportError:
        print("catboost not installed - skipping")
    return zoo


def make_pipe(clf, y_train, smote=True):
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if smote:
        # k_neighbors must be smaller than the smallest class inside a training fold
        min_class = np.bincount(y_train).min()
        k = max(1, min(5, int(min_class * (N_FOLDS - 1) / N_FOLDS) - 1))
        steps.append(("smote", SMOTE(k_neighbors=k, random_state=SEED)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def score(y, proba, n_classes):
    if n_classes == 2:
        p = proba[:, 1]
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        return {"AUC": roc_auc_score(y, p), "F1_macro": f1_score(y, pred, average="macro"),
                "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                "Specificity": tn / (tn + fp) if tn + fp else np.nan,
                "Accuracy": accuracy_score(y, pred), "Brier": brier_score_loss(y, p)}
    pred = proba.argmax(1)
    return {"AUC": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
            "F1_macro": f1_score(y, pred, average="macro"), "Accuracy": accuracy_score(y, pred)}


def l1_logistic(binary):
    """L1 (lasso) logistic regression on any scikit-learn version.
    Newer versions removed `penalty` in favour of `l1_ratio`."""
    solver = "liblinear" if binary else "saga"
    try:
        return LogisticRegression(penalty="l1", C=0.5, solver=solver, max_iter=5000,
                                  random_state=SEED)
    except TypeError:
        return LogisticRegression(l1_ratio=1.0, C=0.5, solver=solver, max_iter=5000,
                                  random_state=SEED)


def lasso_screening(X, y):
    """Feature screening as in the base paper: share of folds in which an L1 model keeps each feature."""
    kept = pd.Series(0.0, index=X.columns)
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for tr, _ in skf.split(X, y):
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                         ("clf", l1_logistic(len(np.unique(y)) == 2))])
        pipe.fit(X.iloc[tr], y[tr])
        coef = np.abs(pipe.named_steps["clf"].coef_).sum(0)
        kept += (coef > 1e-6).astype(float)
    return (kept / N_FOLDS).sort_values(ascending=False)


def bootstrap_auc(y, p, n=2000):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main(task="binary", cohort="saliva"):
    X, y, names, _ = build_dataset(task, cohort)
    tag = f"{cohort}_{task}"
    n_classes = len(np.unique(y))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                              random_state=SEED)
    print(f"Cohort: {cohort} | task: {task} | features {list(X.columns)}")
    print(f"train {len(y_tr)} | test {len(y_te)} | class counts {np.bincount(y)}")

    screening = lasso_screening(X_tr, y_tr)
    print("\nLASSO screening (share of folds keeping each feature):\n" + screening.to_string())

    # Model comparison: 5-fold CV repeated 5 times (25 fits per model) on the training split.
    # Repeats matter here because the saliva cohort is small and one split is noisy.
    rows, oof = [], {}
    for name, clf in model_zoo(n_classes).items():
        for smote in (False, True):
            reps, last = [], None
            for r in range(N_REPEATS):
                skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED + r)
                proba = cross_val_predict(make_pipe(clf, y_tr, smote), X_tr, y_tr, cv=skf,
                                          method="predict_proba")
                reps.append(score(y_tr, proba, n_classes))
                last = proba if r == 0 else last
            m = pd.DataFrame(reps)
            rows.append({"Model": name, "SMOTE": smote,
                         **{k: m[k].mean() for k in m}, "AUC_sd": m["AUC"].std()})
            oof[(name, smote)] = last
            print(f"  {name:18s} SMOTE={str(smote):5s} CV AUC={m.AUC.mean():.3f} "
                  f"+/- {m.AUC.std():.3f}  F1={m.F1_macro.mean():.3f}")

    cv = pd.DataFrame(rows).sort_values("AUC", ascending=False)
    cv.to_csv(RESULTS / f"clinical_cv_{tag}.csv", index=False)
    best = cv.iloc[0]
    best_name, best_smote = best["Model"], bool(best["SMOTE"])
    print(f"\nBest by CV AUC: {best_name} (SMOTE={best_smote})")

    final = make_pipe(model_zoo(n_classes)[best_name], y_tr, best_smote).fit(X_tr, y_tr)
    test_proba = final.predict_proba(X_te)
    test = score(y_te, test_proba, n_classes)
    if n_classes == 2:
        test["AUC_95CI"] = bootstrap_auc(y_te, test_proba[:, 1])
    print("Held-out test: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                        for k, v in test.items()))

    joblib.dump({"model": final, "features": list(X.columns), "classes": names, "task": task,
                 "cohort": cohort, "X_train": X_tr, "y_train": y_tr, "X_test": X_te,
                 "y_test": y_te}, RESULTS / f"clinical_best_{tag}.joblib")
    json.dump({"cohort": cohort, "task": task, "features": list(X.columns),
               "best_model": best_name, "smote": best_smote,
               "cv": {k: float(best[k]) for k in cv.columns if k not in ("Model", "SMOTE")},
               "test": test, "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
               "class_counts": dict(zip(names, map(int, np.bincount(y)))),
               "lasso_keep_rate": screening.round(2).to_dict()},
              open(RESULTS / f"clinical_summary_{tag}.json", "w"), indent=2, default=float)

    if n_classes == 2:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        for (name, smote), proba in oof.items():
            if smote != best_smote:
                continue
            fpr, tpr, _ = roc_curve(y_tr, proba[:, 1])
            ax[0].plot(fpr, tpr, lw=2.2 if name == best_name else 1,
                       label=f"{name} ({roc_auc_score(y_tr, proba[:, 1]):.2f})")
        ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
        ax[0].set(title=f"CV ROC, {cohort} cohort (SMOTE={best_smote})",
                  xlabel="False positive rate", ylabel="True positive rate")
        ax[0].legend(fontsize=8)
        frac, mean_p = calibration_curve(y_te, test_proba[:, 1], n_bins=5 if len(y_te) > 40 else 3)
        ax[1].plot(mean_p, frac, "o-", label=best_name)
        ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
        ax[1].set(title=f"Calibration on test split (n={len(y_te)})",
                  xlabel="Predicted COPD probability", ylabel="Observed COPD rate")
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(RESULTS / f"clinical_roc_calibration_{cohort}.png", dpi=150)
    print(f"\nSaved results to {RESULTS}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "binary",
         sys.argv[2] if len(sys.argv) > 2 else "saliva")
