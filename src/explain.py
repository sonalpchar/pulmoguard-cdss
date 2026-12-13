"""Layer 5: explainability for the clinical branch (experiment E5).

Produces, for the best clinical model saved by train_clinical.py:
  * SHAP global importance (bar + beeswarm) and a per-patient waterfall
  * LIME explanations for every test patient, aggregated to a global ranking
  * SHAP-LIME agreement (Spearman rank correlation, top-3 overlap)
  * SHAP stability: how often each feature is in the top 3 across the 5 CV folds
  * Partial dependence curves for Age and Smoking (as in Wang et al. 2023)

SHAP is computed in the original feature units (after median imputation), so plots
read as "age 70" rather than "age z-score 1.2". The explained quantity is the
predicted probability of COPD.

Usage:  python src/explain.py binary [demographics|saliva|saliva_all]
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
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from config import N_FOLDS, RESULTS, SEED

warnings.filterwarnings("ignore")


def copd_index(classes):
    return classes.index("COPD")


def prob_fn(pipe, cls):
    """Probability of the COPD class as a function of imputed, unscaled features."""
    scale, clf = pipe.named_steps["scale"], pipe.named_steps["clf"]
    return lambda Z: clf.predict_proba(scale.transform(np.asarray(Z, dtype=float)))[:, cls]


def impute(pipe, X):
    return pd.DataFrame(pipe.named_steps["impute"].transform(X), columns=X.columns, index=X.index)


def shap_values(pipe, X_bg, X_eval, cls):
    f = prob_fn(pipe, cls)
    explainer = shap.Explainer(f, shap.maskers.Independent(X_bg.values, max_samples=100),
                               feature_names=list(X_bg.columns), seed=SEED)
    sv = explainer(X_eval.values)
    sv.feature_names = list(X_eval.columns)
    return sv


def lime_importance(pipe, X_bg, X_eval, cls, classes):
    f = prob_fn(pipe, cls)
    predict = lambda Z: np.column_stack([1 - f(Z), f(Z)])
    explainer = LimeTabularExplainer(X_bg.values, feature_names=list(X_bg.columns),
                                     class_names=["other", "COPD"], discretize_continuous=True,
                                     random_state=SEED, mode="classification")
    W = np.zeros((len(X_eval), X_eval.shape[1]))
    for i, row in enumerate(X_eval.values):
        exp = explainer.explain_instance(row, predict, num_features=X_eval.shape[1],
                                         num_samples=2000)
        for j, w in exp.as_map()[1]:
            W[i, j] = w
    return W


def main(task="binary", cohort="saliva"):
    tag = f"{cohort}_{task}"
    bundle = joblib.load(RESULTS / f"clinical_best_{tag}.joblib")
    pipe, classes = bundle["model"], bundle["classes"]
    X_tr, y_tr, X_te = bundle["X_train"], bundle["y_train"], bundle["X_test"]
    cls = copd_index(classes)
    Xb, Xe = impute(pipe, X_tr), impute(pipe, X_te)
    feats = list(X_tr.columns)

    # --- SHAP global + local -------------------------------------------------
    sv = shap_values(pipe, Xb, Xe, cls)
    shap_imp = pd.Series(np.abs(sv.values).mean(0), index=feats).sort_values(ascending=False)
    plt.figure(); shap.plots.bar(sv, show=False, max_display=len(feats))
    plt.title(f"Mean |SHAP| on COPD probability ({cohort} cohort)"); plt.tight_layout()
    plt.savefig(RESULTS / f"shap_bar_{cohort}.png", dpi=150); plt.close("all")
    plt.figure(); shap.plots.beeswarm(sv, show=False, max_display=len(feats))
    plt.tight_layout(); plt.savefig(RESULTS / f"shap_beeswarm_{cohort}.png", dpi=150); plt.close("all")

    risk = prob_fn(pipe, cls)(Xe.values)
    top = int(np.argmax(risk))
    plt.figure(); shap.plots.waterfall(sv[top], show=False, max_display=len(feats))
    plt.title(f"Why patient {X_te.index[top]} scored {risk[top]:.2f} COPD risk")
    plt.tight_layout(); plt.savefig(RESULTS / f"shap_waterfall_{cohort}.png", dpi=150)
    plt.close("all")

    # --- LIME + agreement ----------------------------------------------------
    W = lime_importance(pipe, Xb, Xe, cls, classes)
    lime_imp = pd.Series(np.abs(W).mean(0), index=feats).sort_values(ascending=False)
    rho, p = spearmanr(shap_imp[feats], lime_imp[feats])
    top3 = len(set(shap_imp.index[:3]) & set(lime_imp.index[:3]))
    per_patient = [spearmanr(np.abs(sv.values[i]), np.abs(W[i]))[0] for i in range(len(Xe))]

    # --- SHAP stability across CV folds -------------------------------------
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    fold_imp, top3_count = [], pd.Series(0, index=feats)
    for tr, va in skf.split(X_tr, y_tr):
        m = clone(pipe).fit(X_tr.iloc[tr], y_tr[tr])
        b, v = impute(m, X_tr.iloc[tr]), impute(m, X_tr.iloc[va])
        imp = pd.Series(np.abs(shap_values(m, b, v, cls).values).mean(0), index=feats)
        fold_imp.append(imp)
        top3_count[imp.sort_values(ascending=False).index[:3]] += 1
    pair_rho = [spearmanr(a, b)[0] for i, a in enumerate(fold_imp) for b in fold_imp[i + 1:]]

    # --- Partial dependence ---------------------------------------------------
    f = prob_fn(pipe, cls)
    pdp_feats = [c for c in ("Age", "Smoking") if c in feats]
    fig, axes = plt.subplots(1, len(pdp_feats), figsize=(5 * len(pdp_feats), 4))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, pdp_feats):
        grid = np.unique(Xb[c]) if Xb[c].nunique() <= 5 else np.linspace(Xb[c].min(), Xb[c].max(), 25)
        curve = []
        for g in grid:
            Z = Xb.copy(); Z[c] = g
            curve.append(f(Z.values).mean())
        ax.plot(grid, curve, "o-" if len(grid) <= 5 else "-")
        ax.set(title=f"Partial dependence: {c}", xlabel=c, ylabel="Mean predicted COPD probability")
        if c == "Smoking":
            ax.set_xticks([1, 2, 3], ["Non", "Ex", "Active"])
    fig.tight_layout(); fig.savefig(RESULTS / f"pdp_{cohort}.png", dpi=150); plt.close("all")

    summary = {
        "shap_importance": shap_imp.round(4).to_dict(),
        "lime_importance": lime_imp.round(4).to_dict(),
        "shap_lime_spearman": round(float(rho), 3), "shap_lime_p": round(float(p), 4),
        "shap_lime_top3_overlap": f"{top3}/3",
        "per_patient_spearman_median": round(float(np.nanmedian(per_patient)), 3),
        "fold_top3_frequency": (top3_count / N_FOLDS).to_dict(),
        "fold_pairwise_spearman_mean": round(float(np.nanmean(pair_rho)), 3),
        "example_patient": {"id": str(X_te.index[top]), "copd_probability": round(float(risk[top]), 3),
                            "values": Xe.iloc[top].round(2).to_dict(),
                            "shap": dict(zip(feats, np.round(sv.values[top], 4)))},
    }
    json.dump(summary, open(RESULTS / f"explain_summary_{tag}.json", "w"), indent=2, default=float)
    print("SHAP ranking:", list(shap_imp.index))
    print("LIME ranking:", list(lime_imp.index))
    print(f"SHAP-LIME Spearman = {rho:.3f} (p={p:.3f}), top-3 overlap {top3}/3")
    print(f"Mean pairwise Spearman of SHAP ranking across folds = {np.nanmean(pair_rho):.3f}")
    print(f"Saved plots and explain_summary_{tag}.json to {RESULTS}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "binary",
         sys.argv[2] if len(sys.argv) > 2 else "saliva")
