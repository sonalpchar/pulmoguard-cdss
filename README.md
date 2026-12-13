# PulmoGuard

**Explainable machine learning for COPD (Chronic Obstructive Pulmonary Disease) risk, designed as a remote patient monitoring (RPM) system.**

COPD is the third leading cause of death worldwide ([WHO](https://www.who.int/news-room/fact-sheets/detail/chronic-obstructive-pulmonary-disease-(COPD))). Flare-ups start at home, between clinic visits, where nobody is watching the patient's lungs. Doctors also won't act on an AI risk score they can't check. PulmoGuard monitors patients at home, predicts COPD risk, and explains every prediction with **SHAP** and **LIME**, so the clinician sees *why* an alert was raised.

> Student research prototype. Not a medical device and not for clinical use.

## Architecture

![PulmoGuard RPM architecture](docs/architecture.png)

1. **At the patient:** a digital stethoscope records lung sounds; a pulse oximeter and a chest band record SpO2, heart rate and breathing rate; an app stores age, gender and smoking status.
2. **Edge gateway (phone or Raspberry Pi):** checks recording quality, removes noise, cuts 5-second segments and extracts features.
3. **Secure ingestion:** encrypted upload into a per-patient time-series store.
4. **Three models:** acoustic (COPD severity 0–4 from lung sounds), vitals trend (change from the patient's own baseline), and clinical risk (baseline risk from the patient profile).
5. **Fusion and explainability:** one risk score with its reasons (SHAP, LIME, Grad-CAM).
6. **Outputs:** alerts to the care team, a patient app and a clinician dashboard. Doctor corrections are fed back as new training labels.

The full write-up is in [`docs/PulmoGuard_RPM_Architecture.pdf`](docs/PulmoGuard_RPM_Architecture.pdf). The datasets for each part are in [`docs/PulmoGuard_RPM_Datasets.pdf`](docs/PulmoGuard_RPM_Datasets.pdf).

## What is implemented

| Part | Status |
| --- | --- |
| Clinical risk model + explainability (SHAP, LIME, PDP) | **Trained and evaluated on real data** (Exasens) |
| Live monitoring demo and clinician dashboard | **Working** (`src/demo.py`, `app/dashboard.py`) |
| Acoustic model (MFCC + random forest, CNN + Grad-CAM), fusion | Code written and tested on synthetic data; needs the lung-sound datasets |
| Vitals trend model | Designed; next step |

## Results (clinical model, Exasens data)

| Setting | Patients | Best model | Cross-validated AUC | Test AUC [95% CI] |
| --- | --- | --- | --- | --- |
| Age, gender, smoking | 319 (79 COPD) | Logistic regression | 0.934 ± 0.002 | 0.915 [0.83–0.97] |
| Same + saliva sensor | 90 (35 COPD) | Random forest | 0.951 ± 0.003 | small test set (18) |
| Saliva patients, without saliva | 90 (35 COPD) | SVM | 0.975 ± 0.004 | small test set (18) |

**Key findings**
- **Age alone scores AUC 0.904.** COPD patients in this dataset average 71 years and healthy controls 40, so most of the accuracy comes from the age gap. SHAP and LIME both show age as the top factor, followed by smoking.
- **The saliva sensor adds no measurable value** on this data.
- **The data audit found three problems:** diagnosis-dependent missing values, 80 duplicated records and 10 off-scale readings. All three are handled before training, and saliva is never imputed, because imputing it would leak the label.
- So the real value of the system has to come from the lung-sound and vitals models, which track change in the same patient over time.

Full numbers are in [`results/RESULTS.md`](results/RESULTS.md); figures are in [`results/`](results/).

| SHAP: what drives the prediction | Partial dependence: risk vs age and smoking |
| --- | --- |
| ![SHAP](results/shap_beeswarm_saliva.png) | ![PDP](results/pdp_demographics.png) |

## Run it

Requires Python 3.10+.

```bash
git clone https://github.com/sumit-aryaa/pulmoguard.git
cd pulmoguard
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**1. Live demo (about 15 seconds).** This runs the data audit, trains and compares the models, then simulates patients arriving one by one, showing each one's COPD risk, the SHAP reasons and an alert when risk is high.

```bash
python src/demo.py
```

**2. Train the models used by the dashboard (about 1–2 minutes each).**

```bash
python src/train_clinical.py binary demographics
python src/train_clinical.py binary saliva
python src/explain.py binary demographics      # optional: regenerates the SHAP/LIME figures
```

**3. Clinician dashboard.** This opens in the browser at http://localhost:8501. Enter a patient's age, gender and smoking status to see the risk and its SHAP explanation.

```bash
streamlit run app/dashboard.py
```

**Full pipeline** (all experiments whose data is present): `python src/run_all.py`. For the lung-sound branch, install `requirements-full.txt` and add the datasets listed in `docs/PulmoGuard_RPM_Datasets.pdf` under `data/raw/`.

## Project structure

```
pulmoguard/
├── app/dashboard.py            Streamlit clinician dashboard
├── src/
│   ├── demo.py                 live monitoring demo
│   ├── preprocess_clinical.py  data audit and patient cohorts
│   ├── train_clinical.py       6 models, with/without SMOTE, repeated cross-validation
│   ├── explain.py              SHAP, LIME, agreement, stability, partial dependence
│   ├── preprocess_audio.py     lung-sound cleaning and features (MFCC, spectrogram)
│   ├── train_acoustic.py       acoustic model (random forest)
│   ├── train_cnn.py            acoustic model (CNN + Grad-CAM)
│   ├── fusion.py               late fusion of the branches
│   ├── run_all.py              runs every available experiment, writes RESULTS.md
│   ├── make_synthetic.py       fake data for testing the code only
│   └── config.py               paths and settings
├── data/raw/Exasens.csv        clinical dataset
├── results/                    metrics, figures, RESULTS.md
└── docs/                       architecture, datasets and paper draft PDFs
```

## Data

`data/raw/Exasens.csv` is the **Exasens** dataset from the UCI Machine Learning Repository ([link](https://archive.ics.uci.edu/dataset/523/exasens)), by P. S. Zarrin, N. Roeckendorf and C. Wenger, licensed CC BY 4.0. It is included unchanged.

## Author

**Sumit Arya** · B.E. Computer Science, BMS College of Engineering · [GitHub](https://github.com/sumit-aryaa)
