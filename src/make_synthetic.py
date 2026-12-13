"""SMOKE TEST ONLY - generates FAKE data shaped like the real datasets.

Use it to check that the pipeline installs and runs end to end before the real data
is downloaded. Numbers it produces mean nothing and must never go in a report.

    PULMOGUARD_MODE=synthetic python src/make_synthetic.py
    PULMOGUARD_MODE=synthetic python src/run_all.py

Everything goes to data/synthetic/ and results_synthetic/, never data/raw or results/.
"""
import numpy as np
import pandas as pd
import soundfile as sf

from config import MODE, RAW, AUDIO_SR

assert MODE == "synthetic", "Run with PULMOGUARD_MODE=synthetic so fake data stays separate."
rng = np.random.default_rng(0)

# --- Exasens-shaped table (same two-row header and blank padding as the UCI file) ----
groups = {"COPD": 40, "HC": 40, "Asthma": 10, "Infected": 10}
rows = []
for g, n in groups.items():
    for i in range(n):
        copd = g == "COPD"
        age = rng.normal(68 if copd else 50, 10)
        smoke = rng.choice([1, 2, 3], p=[.15, .45, .40] if copd else [.6, .25, .15])
        im = rng.normal(-320 if copd else -300, 15)
        re = rng.normal(-480 if copd else -470, 20)
        rows.append([g, f"S{len(rows):03d}", round(im, 2), round(im + rng.normal(15, 5), 4),
                     round(re, 2), round(re + rng.normal(20, 5), 4),
                     int(rng.integers(0, 2)), int(age), int(smoke)])
lines = ["Diagnosis,ID,Imaginary Part,,Real Part,,Gender,Age,Smoking", ",,Min,Avg,Min,Avg,,,"]
lines += [",".join(map(str, r)) for r in rows] + [",,,,,,,,"] * 20
(RAW / "Exasens.csv").write_text("\n".join(lines) + "\n")

# --- Lung sounds: noise + wheeze tones that grow with severity ----------------------
def lung_sound(grade, seconds=12):
    t = np.arange(int(seconds * AUDIO_SR)) / AUDIO_SR
    breath = np.sin(2 * np.pi * 0.25 * t) ** 2
    y = rng.normal(0, 0.3, len(t)) * breath
    if grade > 0:
        f0 = 300 + 120 * grade + rng.normal(0, 30)
        y += 0.08 * grade * np.sin(2 * np.pi * f0 * t) * breath
    for c in rng.integers(0, len(t) - 50, size=int(4 * grade)):     # crackles
        y[c:c + 40] += rng.normal(0, 0.8, 40) * np.hanning(40)
    return (y / np.abs(y).max() * 0.9).astype(np.float32)

tr_dir = RAW / "respiratorydb_tr"; tr_dir.mkdir(parents=True, exist_ok=True)
labels, clinical = [], []
for p in range(30):
    grade = p % 5
    pid = f"H{p+1:03d}"
    for ch in range(1, 4):
        sf.write(tr_dir / f"{pid}_L{ch}.wav", lung_sound(grade), AUDIO_SR)
    labels.append({"Patient ID": pid, "Diagnosis": f"COPD{grade}"})
    clinical.append({"patient_id": pid, "FEV1_pct": 95 - 15 * grade + rng.normal(0, 8),
                     "FEV1_FVC": 0.78 - 0.07 * grade + rng.normal(0, .04),
                     "SGRQ_total": 10 + 12 * grade + rng.normal(0, 8), "Age": rng.normal(60, 8)})
pd.DataFrame(labels).to_excel(tr_dir / "Labels.xlsx", index=False)
pd.DataFrame(clinical).to_csv(RAW / "respiratorydb_tr_clinical.csv", index=False)

ic_dir = RAW / "icbhi"; ic_dir.mkdir(parents=True, exist_ok=True)
dx = []
for p in range(101, 121):
    copd = p % 2 == 0
    sf.write(ic_dir / f"{p}_1b1_Al_sc_Meditron.wav", lung_sound(3 if copd else 0, 20), AUDIO_SR)
    dx.append(f"{p},{'COPD' if copd else 'Healthy'}")
(ic_dir / "patient_diagnosis.csv").write_text("\n".join(dx) + "\n")
print(f"Synthetic data written to {RAW}")
