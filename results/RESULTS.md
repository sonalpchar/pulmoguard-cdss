# PulmoGuard results (real data)

## Data quality (Exasens)

- Saliva was measured for only 100 of 399 patients, and measurement depends on diagnosis (40% COPD among measured vs 13% among the rest). Imputing it would leak the label, so the saliva model uses measured patients only.
- The 80 Infected rows copy the (gender, age, smoking) of healthy controls 81-160 row for row; they are dropped from the demographics cohort.
- 10 saliva rows (5 COPD, 5 HC) have Min = Avg on a different scale, one with Real = -44; excluded from the main saliva cohort, kept in the sensitivity run.

## E1 - Clinical branch (Exasens, COPD vs rest)

| Cohort | Patients | Best model | CV AUC (5x5, mean +/- sd) | Test AUC [95% CI] | Test sensitivity | Test specificity | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Demographics only, all patients | 319 (79 COPD) | LogisticRegression | 0.934 +/- 0.002 | 0.915 [0.83-0.97] | 0.688 | 0.896 | 0.102 |
| Demographics only, saliva patients (ablation) | 90 (35 COPD) | SVM + SMOTE | 0.975 +/- 0.004 | 1.000 [1.00-1.00] | 1.000 | 1.000 | 0.001 |
| Demographics + saliva | 90 (35 COPD) | RandomForest + SMOTE | 0.951 +/- 0.003 | 1.000 [1.00-1.00] | 1.000 | 1.000 | 0.031 |
| Saliva incl. 10 suspect rows (sensitivity) | 100 (40 COPD) | CatBoost | 0.963 +/- 0.008 | 1.000 [1.00-1.00] | 0.875 | 1.000 | 0.034 |

Every model and setting: `clinical_cv_<cohort>_binary.csv`. Figures: `clinical_roc_calibration_<cohort>.png`.

Multiclass (COPD, HC, Asthma) on the demographics cohort: best LogisticRegression, test macro AUC 0.748, macro F1 0.526.

Multiclass (COPD, HC, Asthma, Infected) on the saliva cohort: best RandomForest, test macro AUC 0.805, macro F1 0.687.

## E5 - Explanations (demographics cohort)

- SHAP ranking: Age, Smoking, Gender
- LIME ranking: Age, Smoking, Gender
- SHAP-LIME Spearman rho = 1.0 (p = 0.0); top-3 overlap 3/3; per-patient median rho 0.5
- SHAP ranking stability across folds: mean pairwise Spearman 0.8
- Figures: `shap_bar_demographics.png`, `shap_beeswarm_demographics.png`, `shap_waterfall_demographics.png`, `pdp_demographics.png`

## E5 - Explanations (saliva cohort)

- SHAP ranking: Age, Smoking, Real_Avg, Gender, Imag_Min, Imag_Avg, Real_Min
- LIME ranking: Age, Smoking, Imag_Min, Real_Avg, Gender, Imag_Avg, Real_Min
- SHAP-LIME Spearman rho = 0.893 (p = 0.0068); top-3 overlap 2/3; per-patient median rho 0.732
- SHAP ranking stability across folds: mean pairwise Spearman 0.739
- Figures: `shap_bar_saliva.png`, `shap_beeswarm_saliva.png`, `shap_waterfall_saliva.png`, `pdp_saliva.png`
