# PulmoGuard web app

An interactive website for the PulmoGuard COPD risk model, built by Sumit Arya. It sits next to the Streamlit app in `app/dashboard.py`. It uses the same data, the same trained logistic-regression model and the same results.

Unlike the Streamlit app, it needs no Python to view. Each page is a single HTML file, and the model runs in the browser.

> Student research prototype. Not a medical device and not for clinical use.

## Pages

| Page | File | What it does |
| --- | --- | --- |
| Log in | `index.html` | Entry point. Sign in with a demo staff account. |
| Patient list | `dashboard.html` | The 64 held-out test patients, ranked by COPD risk. |
| Patient view | `patient.html` | One patient: risk explorer, model check, data. |
| Analysis | `analysis.html` | Nine interactive analyses of the model and the data. |

## Run it

From the repository root:

```bash
python -m http.server 8000 --directory app/web    # then open http://localhost:8000
```

You can also double-click `app/web/index.html` (tested in Chrome). Keep the four pages in the same folder so the links between them work.

## Demo accounts

Click an account on the log-in page to fill it in, then press **Log in**. Every account uses the password `pulmo123`.

| Staff ID | Name | Role |
| --- | --- | --- |
| `doctor` | Dr. A. Mehta | Pulmonologist |
| `nurse` | R. Iyer | Respiratory nurse |
| `sumit` | Sumit Arya | Project admin |

This is a demo sign-in. There is no server, the accounts are fixed in `auth.js`, and the sign-in is kept only in that browser tab (`sessionStorage`). Opening any other page without signing in sends you to the log-in page, and **Log out** in the header ends the session. A real system would check accounts on a server.

## What each page does

### Patient list

The 64 Exasens patients held back from training, each scored by the model from age, gender and smoking status.

- **Count tiles:** high risk (refer for spirometry), moderate, low, and current smokers. Click a tile to show only those patients; click it again to show everyone.
- **Patient rows:** each row shows the risk, the risk level, and the two factors that moved the risk most (exact SHAP values). You can search by ID or age, and sort by risk, age or ID.
- **Show confirmed diagnosis:** adds each patient's real diagnosis and whether the model caught it, missed it or raised a false alarm.
- **Risk by age chart:** every patient as a dot. Click a dot to open that patient.
- **Alert threshold slider:** moves the referral line. It updates the tiles, the list and a summary of how many patients are caught, missed or falsely referred.
- **Assess new patient:** enter age, gender and smoking status to see an instant estimate, then open the full patient view.

### Patient view

- **Risk explorer:**
  - Change age, gender and smoking status on the patient wristband.
  - See the risk and its SHAP explanation.
  - Compare "what if" cases, such as quitting smoking or being ten years older.
  - See where the patient sits among the 64 test patients.
  - Drag the patient along the age curve.
- **Model check:** move the alert threshold and watch sensitivity, specificity, the confusion matrix and the ROC point change. Compare the model against age alone, and click any test patient to load them.
- **Data:** the data audit and how the model was built.

### Analysis

The orange **Open analysis** button opens `analysis.html` with the same patient and threshold, passed in the link (for example `analysis.html?age=72&gender=1&smoke=2&thr=50`). It has nine interactive analyses:

1. A risk map for every combination of age, gender and smoking.
2. Who is in the data.
3. How each factor changes the prediction (SHAP, with LIME for comparison).
4. Choosing the alert threshold.
5. The cost of missed patients against false alarms.
6. Precision and recall.
7. Calibration.
8. The model comparison, with and without SMOTE.
9. The saliva sensor experiment.

## How to rebuild it

The pages are plain HTML, CSS and JavaScript with no frameworks. You only need Python to rebuild them, for example after retraining the model.

1. Install the requirements: `pip install -r requirements.txt`.
2. Make sure `results/` holds the training outputs. They are already in this repository; to regenerate them, run `python src/run_all.py --clinical`.
3. Build the pages from the repository root:
   ```bash
   python src/build_web_app.py
   ```
   It should print `CV AUC 0.934 +/- 0.002 | test AUC 0.915 | age alone 0.904`.

The build script works in three steps:

1. It trains the logistic-regression model on age, gender and smoking, using the same 80/20 split as the rest of the project.
2. It exports the model's weights, the training patients used as the SHAP background, the 64 test patients, the cohort and the metrics as JSON. It also reads the model comparison, the saliva results and the SHAP/LIME summary from `results/`.
3. It fills the four templates, putting `theme.css` in place of `__THEME_CSS__`, `auth.js` in place of `__AUTH_JS__` and the JSON in place of `__MODEL_JSON__`:

| Template | Page |
| --- | --- |
| `login_template.html` | `index.html` |
| `dashboard_template.html` | `dashboard.html` |
| `patient_template.html` | `patient.html` |
| `analysis_template.html` | `analysis.html` |

Edit the templates, not the four built pages, because those are overwritten on every build. To change the look, edit `theme.css` (the colours are CSS variables at the top). To change the demo accounts, edit `PG.ACCOUNTS` in `auth.js`. Then rebuild.

## What runs in the browser

- **Risk:** the logistic regression `p = 1 / (1 + e^-(b + sum of w_i * (x_i - mean_i) / sd_i))`, using the exported weights.
- **SHAP:** exact Shapley values over the 3 features (all 8 feature subsets), averaged over the training background. They match the Python SHAP output.
- **Charts:** drawn as SVG by hand-written JavaScript.
