"""Layer 1b + 2b: lung-sound preprocessing for RespiratoryDatabase@TR and ICBHI 2017.

Each recording is resampled to 4 kHz, band-pass filtered to 100-1800 Hz (the lung-sound
band; removes heart sounds and hiss), cut into 5-second segments, and turned into:
  * a handcrafted feature row per segment (MFCC + delta stats, spectral shape, energy)
  * a log-mel spectrogram per segment (input to the CNN)
Every segment keeps its patient id, so later splits can be done by patient.

Labels
  RespiratoryDatabase@TR: the loader looks for a spreadsheet (xlsx/csv) in the dataset
  folder with one column of patient ids and one column holding COPD0..COPD4. If it can't
  work this out, create data/raw/respiratorydb_tr/labels.csv with columns patient_id,label.
  ICBHI: uses patient_diagnosis.csv (no header: patient id, diagnosis).

Usage:  python src/preprocess_audio.py respdb     |   python src/preprocess_audio.py icbhi
"""
import re
import sys
import warnings
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from config import (AUDIO_SEGMENT_S, AUDIO_SR, ICBHI_DIR, N_MFCC, PROCESSED, RESPDB_TR_DIR)

warnings.filterwarnings("ignore")
SEVERITY = ["COPD0", "COPD1", "COPD2", "COPD3", "COPD4"]
N_MELS = 64


def norm_id(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def patient_of(path: Path):
    return norm_id(re.split(r"[_\-. ]", path.stem)[0])


# ---------------------------------------------------------------- labels
def respdb_labels(root: Path) -> dict:
    manual = root / "labels.csv"
    tables = [manual] if manual.exists() else sorted(
        [p for p in root.rglob("*") if p.suffix.lower() in (".xlsx", ".xls", ".csv")])
    for t in tables:
        sheets = pd.read_excel(t, sheet_name=None, dtype=str) if t.suffix.lower() != ".csv" \
            else {"csv": pd.read_csv(t, dtype=str)}
        for df in sheets.values():
            df = df.dropna(how="all")
            lab_col = next((c for c in df.columns
                            if df[c].astype(str).str.upper().str.replace(" ", "")
                            .str.fullmatch(r"COPD[0-4]").mean() > 0.5), None)
            if lab_col is None:
                continue
            id_col = next((c for c in df.columns if c != lab_col and
                           df[c].notna().mean() > 0.9 and df[c].nunique() == df[c].notna().sum()),
                          None)
            if id_col is None:
                continue
            labels = {norm_id(i): str(l).upper().replace(" ", "")
                      for i, l in zip(df[id_col], df[lab_col]) if pd.notna(i)}
            print(f"Labels from {t.name}: id column '{id_col}', label column '{lab_col}', "
                  f"{len(labels)} patients")
            return labels
    sys.exit(f"Could not find COPD0..COPD4 labels under {root}. Create {manual} with columns "
             "patient_id,label (label = COPD0..COPD4).")


def icbhi_labels(root: Path) -> dict:
    f = next(root.rglob("patient_diagnosis.csv"), None)
    if f is None:
        sys.exit(f"patient_diagnosis.csv not found under {root}")
    df = pd.read_csv(f, header=None, names=["pid", "dx"], dtype=str)
    if not df["pid"].iloc[0].strip().isdigit():          # file shipped with a header row
        df = df.iloc[1:]
    return {norm_id(p): d.strip() for p, d in zip(df["pid"], df["dx"])}


# ---------------------------------------------------------------- signal → features
SOS = butter(4, [100, 1800], btype="bandpass", fs=AUDIO_SR, output="sos")


def segments(y):
    n = int(AUDIO_SEGMENT_S * AUDIO_SR)
    out = []
    for start in range(0, len(y), n):
        seg = y[start:start + n]
        if len(seg) < n * 0.4:          # drop tails shorter than 2 s
            continue
        out.append(np.pad(seg, (0, n - len(seg))))
    return out


def seg_features(seg):
    mfcc = librosa.feature.mfcc(y=seg, sr=AUDIO_SR, n_mfcc=N_MFCC, n_fft=512, hop_length=128)
    d = librosa.feature.delta(mfcc)
    spec = {
        "centroid": librosa.feature.spectral_centroid(y=seg, sr=AUDIO_SR, n_fft=512, hop_length=128),
        "bandwidth": librosa.feature.spectral_bandwidth(y=seg, sr=AUDIO_SR, n_fft=512, hop_length=128),
        "rolloff": librosa.feature.spectral_rolloff(y=seg, sr=AUDIO_SR, n_fft=512, hop_length=128),
        "flatness": librosa.feature.spectral_flatness(y=seg, n_fft=512, hop_length=128),
        "zcr": librosa.feature.zero_crossing_rate(seg, frame_length=512, hop_length=128),
        "rms": librosa.feature.rms(y=seg, frame_length=512, hop_length=128),
    }
    row = {}
    for i in range(N_MFCC):
        row[f"mfcc{i+1}_mean"], row[f"mfcc{i+1}_std"] = mfcc[i].mean(), mfcc[i].std()
        row[f"dmfcc{i+1}_mean"] = np.abs(d[i]).mean()
    for k, v in spec.items():
        row[f"{k}_mean"], row[f"{k}_std"] = v.mean(), v.std()
    mel = librosa.power_to_db(librosa.feature.melspectrogram(
        y=seg, sr=AUDIO_SR, n_fft=512, hop_length=128, n_mels=N_MELS, fmax=AUDIO_SR // 2),
        ref=np.max).astype(np.float32)
    return row, mel


def process(name):
    root, labeler = {"respdb": (RESPDB_TR_DIR, respdb_labels),
                     "icbhi": (ICBHI_DIR, icbhi_labels)}[name]
    if not root.exists():
        sys.exit(f"Missing folder {root}")
    labels = labeler(root)
    wavs = sorted(root.rglob("*.wav"))
    if not wavs:
        sys.exit(f"No .wav files under {root}")
    rows, mels, skipped = [], [], set()
    for k, w in enumerate(wavs):
        pid = patient_of(w)
        if pid not in labels:
            # ids like "H001" in labels vs "h1" in files: try digits only
            alt = {re.sub(r"\D", "", key).lstrip("0"): key for key in labels}
            pid = alt.get(re.sub(r"\D", "", pid).lstrip("0"), pid)
        if pid not in labels:
            skipped.add(pid)
            continue
        y, _ = librosa.load(w, sr=AUDIO_SR, mono=True)
        if len(y) < AUDIO_SR:
            continue
        y = sosfiltfilt(SOS, y)
        y = y / (np.abs(y).max() + 1e-9)
        for s, seg in enumerate(segments(y)):
            r, mel = seg_features(seg)
            rows.append({"patient": pid, "file": w.name, "segment": s, "label": labels[pid], **r})
            mels.append(mel)
        if (k + 1) % 100 == 0:
            print(f"  {k+1}/{len(wavs)} files")
    if skipped:
        print(f"Skipped {len(skipped)} patient ids with no label, e.g. {sorted(skipped)[:5]}")
    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED / f"audio_features_{name}.csv", index=False)
    np.savez_compressed(PROCESSED / f"audio_mels_{name}.npz", mels=np.stack(mels))
    print(f"{name}: {len(wavs)} files -> {len(df)} segments from {df.patient.nunique()} patients")
    print(df.groupby("label").patient.nunique().rename("patients").to_string())


if __name__ == "__main__":
    process(sys.argv[1] if len(sys.argv) > 1 else "respdb")
