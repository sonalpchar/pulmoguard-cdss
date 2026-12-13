"""Run every experiment whose data is present, then write results/RESULTS.md.

    python src/run_all.py            # real data in data/raw/
    python src/run_all.py --no-cnn   # skip the CNN (slowest step)
    python src/run_all.py --clinical # clinical branch only
"""
import json
import subprocess
import sys
from pathlib import Path

from config import (EXASENS_CSV, ICBHI_DIR, MODE, RESPDB_TR_CLINICAL, RESPDB_TR_DIR, RESULTS)

SRC = Path(__file__).resolve().parent


def run(script, *args):
    print(f"\n=== {script} {' '.join(args)} ===", flush=True)
    r = subprocess.run([sys.executable, str(SRC / script), *args])
    if r.returncode:
        print(f"!! {script} failed (exit {r.returncode}); continuing with the rest")
    return r.returncode == 0


def load(name):
    f = RESULTS / name
    return json.load(open(f)) if f.exists() else None


def fmt(d, keys):
    return " | ".join(f"{d[k]:.3f}" if isinstance(d.get(k), (int, float)) else str(d.get(k, "-"))
                      for k in keys)


def report():
    L = [f"# PulmoGuard results ({MODE} data)", ""]
    if MODE == "synthetic":
        L += ["> **SMOKE TEST ON FAKE DATA. These numbers only show the code runs. "
              "Do not report them.**", ""]
    L += ["## Data quality (Exasens)", "",
          "- Saliva was measured for only 100 of 399 patients, and measurement depends on diagnosis "
          "(40% COPD among measured vs 13% among the rest). Imputing it would leak the label, so "
          "the saliva model uses measured patients only.",
          "- The 80 Infected rows copy the (gender, age, smoking) of healthy controls 81-160 row "
          "for row; they are dropped from the demographics cohort.",
          "- 10 saliva rows (5 COPD, 5 HC) have Min = Avg on a different scale, one with "
          "Real = -44; excluded from the main saliva cohort, kept in the sensitivity run.", ""]
    keys = ['AUC', 'F1_macro', 'Sensitivity', 'Specificity', 'Brier']
    rows = []
    for cohort, label in (("demographics", "Demographics only, all patients"),
                          ("saliva_demo", "Demographics only, saliva patients (ablation)"),
                          ("saliva", "Demographics + saliva"),
                          ("saliva_all", "Saliva incl. 10 suspect rows (sensitivity)")):
        c = load(f"clinical_summary_{cohort}_binary.json")
        if not c:
            continue
        n = sum(c["class_counts"].values()); k = c["class_counts"].get("COPD", 0)
        ci = c["test"].get("AUC_95CI", [float("nan")] * 2)
        rows.append(f"| {label} | {n} ({k} COPD) | {c['best_model']}{' + SMOTE' if c['smote'] else ''} | "
                    f"{c['cv']['AUC']:.3f} +/- {c['cv']['AUC_sd']:.3f} | "
                    f"{c['test']['AUC']:.3f} [{ci[0]:.2f}-{ci[1]:.2f}] | "
                    f"{c['test']['Sensitivity']:.3f} | {c['test']['Specificity']:.3f} | {c['test']['Brier']:.3f} |")
    if rows:
        L += ["## E1 - Clinical branch (Exasens, COPD vs rest)", "",
              "| Cohort | Patients | Best model | CV AUC (5x5, mean +/- sd) | Test AUC [95% CI] | "
              "Test sensitivity | Test specificity | Brier |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"] + rows + [
              "", "Every model and setting: `clinical_cv_<cohort>_binary.csv`. "
              "Figures: `clinical_roc_calibration_<cohort>.png`.", ""]
    for cohort in ("demographics", "saliva"):
        m = load(f"clinical_summary_{cohort}_multiclass.json")
        if m:
            L += [f"Multiclass ({', '.join(m['class_counts'])}) on the {cohort} cohort: best "
                  f"{m['best_model']}, test macro AUC {m['test']['AUC']:.3f}, macro F1 "
                  f"{m['test']['F1_macro']:.3f}.", ""]
    for cohort in ("demographics", "saliva"):
        e = load(f"explain_summary_{cohort}_binary.json")
        if e:
            L += [f"## E5 - Explanations ({cohort} cohort)", "",
                  f"- SHAP ranking: {', '.join(e['shap_importance'])}",
                  f"- LIME ranking: {', '.join(e['lime_importance'])}",
                  f"- SHAP-LIME Spearman rho = {e['shap_lime_spearman']} (p = {e['shap_lime_p']}); "
                  f"top-3 overlap {e['shap_lime_top3_overlap']}; per-patient median rho "
                  f"{e['per_patient_spearman_median']}",
                  f"- SHAP ranking stability across folds: mean pairwise Spearman "
                  f"{e['fold_pairwise_spearman_mean']}",
                  f"- Figures: `shap_bar_{cohort}.png`, `shap_beeswarm_{cohort}.png`, "
                  f"`shap_waterfall_{cohort}.png`, `pdp_{cohort}.png`", ""]
    a = load("acoustic_summary.json")
    if a:
        s = a["E2_severity"]
        L += ["## E2 - Acoustic severity grading (RespiratoryDatabase@TR, patient level)", "",
              "| Model | Accuracy | F1 macro | Quadratic kappa | Within one grade |",
              "| --- | --- | --- | --- | --- |",
              f"| MFCC + random forest | {fmt(s, ['accuracy','f1_macro','kappa_quadratic','within_one_grade'])} |"]
        n = load("cnn_summary.json")
        if n:
            L += [f"| Log-mel CNN | {fmt(n, ['accuracy','f1_macro','kappa_quadratic','within_one_grade'])} |"]
        L += ["", f"{s['patients']} patients, {s['segments']} segments, {s['folds']}-fold "
              "patient-grouped CV. Figures: `acoustic_confusion.png`, `acoustic_shap_bar.png`, "
              "`gradcam.png`.", ""]
        x = a.get("E4_icbhi_external")
        if x and "auc_patient" in x:
            L += ["## E4 - External test (ICBHI, COPD vs Healthy)", "",
                  f"AUC {x['auc_patient']:.3f}, accuracy {x['accuracy_at_0.5']:.3f} on "
                  f"{x['patients']} unseen patients ({x['copd_patients']} COPD).", ""]
    f = load("fusion_summary.json")
    if f:
        L += ["## E3 - Fusion (RespiratoryDatabase@TR, patient level)", "",
              "| Grader | Accuracy | F1 macro | Quadratic kappa |", "| --- | --- | --- | --- |"]
        for k in ("clinical_only", "acoustic_only", "late_fusion_average", "stacking"):
            L += [f"| {k.replace('_', ' ')} | {fmt(f[k], ['accuracy','f1_macro','kappa_quadratic'])} |"]
        L += [""]
    (RESULTS / "RESULTS.md").write_text("\n".join(L))
    print("\n" + "\n".join(L))


def main():
    if EXASENS_CSV.exists():
        for cohort in ("demographics", "saliva"):
            if run("train_clinical.py", "binary", cohort):
                run("explain.py", "binary", cohort)
            run("train_clinical.py", "multiclass", cohort)
        run("train_clinical.py", "binary", "saliva_demo")
        run("train_clinical.py", "binary", "saliva_all")
    else:
        print(f"Skipping clinical branch: {EXASENS_CSV} not found")
    if "--clinical" in sys.argv:
        pass
    elif RESPDB_TR_DIR.exists():
        ok = run("preprocess_audio.py", "respdb")
        if ICBHI_DIR.exists():
            run("preprocess_audio.py", "icbhi")
        if ok and run("train_acoustic.py"):
            if "--no-cnn" not in sys.argv:
                run("train_cnn.py")
            if RESPDB_TR_CLINICAL.exists():
                run("fusion.py")
    else:
        print(f"Skipping acoustic branch: {RESPDB_TR_DIR} not found")
    report()


if __name__ == "__main__":
    main()
