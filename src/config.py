"""Central paths and settings for PulmoGuard. Edit the paths here if your data lives elsewhere."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# PULMOGUARD_MODE=synthetic points everything at data/synthetic + results_synthetic,
# so a smoke test can never mix with real data or real results.
MODE = os.environ.get("PULMOGUARD_MODE", "real")
if MODE == "synthetic":
    RAW = ROOT / "data" / "synthetic"
    PROCESSED = ROOT / "data" / "synthetic_processed"
    RESULTS = ROOT / "results_synthetic"
else:
    RAW = ROOT / "data" / "raw"
    PROCESSED = ROOT / "data" / "processed"
    RESULTS = ROOT / "results"

# ---- Clinical branch -------------------------------------------------------
# Put the file downloaded from https://archive.ics.uci.edu/dataset/523/exasens here.
EXASENS_CSV = RAW / "Exasens.csv"

# ---- Acoustic branch -------------------------------------------------------
# RespiratoryDatabase@TR (https://data.mendeley.com/datasets/p9z4h98s6j/2)
# Unzip so that all .wav files sit somewhere under this folder (subfolders are fine)
# and the label spreadsheet (xlsx or csv) is inside it too.
RESPDB_TR_DIR = RAW / "respiratorydb_tr"

# ICBHI 2017 (external test). Folder containing the .wav/.txt files and patient_diagnosis.csv.
ICBHI_DIR = RAW / "icbhi"

# Optional: per-patient clinical table for fusion (patient_id + numeric columns such as
# PFT values, SGRQ-C score, age). Build it from the RespiratoryDatabase@TR spreadsheets.
RESPDB_TR_CLINICAL = RAW / "respiratorydb_tr_clinical.csv"

# ---- Experiment settings ---------------------------------------------------
SEED = 42
N_FOLDS = 5
N_REPEATS = 5        # repeated CV for model comparison
TEST_SIZE = 0.20
AUDIO_SR = 4000          # resample rate (Hz); lung sounds live below 2 kHz
AUDIO_SEGMENT_S = 5.0    # recordings are cut into 5-second segments
N_MFCC = 20

for p in (RAW, PROCESSED, RESULTS):
    p.mkdir(parents=True, exist_ok=True)
