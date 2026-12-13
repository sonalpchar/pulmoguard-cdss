"""Layer 1a + 2a: load the Exasens table and turn it into a clean feature matrix.

Exasens.csv from UCI has a two-row header (the second row says Min/Avg under the
permittivity columns) and blank padding rows at the end. This loader handles both,
and also accepts an already-flat CSV (e.g. one exported from `ucimlrepo`).
"""
import re
import sys
import pandas as pd
import numpy as np

from config import EXASENS_CSV, PROCESSED

LABELS = ["COPD", "HC", "Asthma", "Infected"]
FEATURES = ["Imag_Min", "Imag_Avg", "Real_Min", "Real_Avg", "Gender", "Age", "Smoking"]


def _norm(s):
    return re.sub(r"[^a-z]", "", str(s).lower())


def load_exasens(path=EXASENS_CSV) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"Missing {path}. Download Exasens.csv from "
                 "https://archive.ics.uci.edu/dataset/523/exasens and put it there.")
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)

    # Rows that hold a real diagnosis are the data; everything above the first one is header.
    is_data = raw.iloc[:, 0].str.strip().isin(LABELS)
    if not is_data.any():
        sys.exit("No rows with a diagnosis (COPD/HC/Asthma/Infected) found in the first column.")
    first = int(np.argmax(is_data.values))
    header = [" ".join(_norm(raw.iat[r, c]) for r in range(first)).strip()
              for c in range(raw.shape[1])]
    data = raw[is_data].reset_index(drop=True)

    # Map columns by header text; fall back to the standard UCI column order.
    cols = {}
    for i, h in enumerate(header):
        # First match wins: the UCI file repeats "Gender"/"Smoking" as a legend in
        # columns 12-13, which must not override the real data columns 7-9.
        def put(key, idx):
            cols.setdefault(key, idx)
        if h.startswith("diagnosis"): put("Diagnosis", i)
        elif h.startswith("id"): put("ID", i)
        elif "imag" in h: put("Imag_Min", i); put("Imag_Avg", i + 1)
        elif "real" in h: put("Real_Min", i); put("Real_Avg", i + 1)
        elif "gender" in h: put("Gender", i)
        elif "smok" in h or "somk" in h: put("Smoking", i)
        elif h.startswith("age"): put("Age", i)
    standard = dict(Diagnosis=0, ID=1, Imag_Min=2, Imag_Avg=3, Real_Min=4, Real_Avg=5,
                    Gender=6, Age=7, Smoking=8)
    for k, v in standard.items():
        cols.setdefault(k, v)

    df = pd.DataFrame({k: data.iloc[:, v] for k, v in cols.items()})
    df["Diagnosis"] = df["Diagnosis"].str.strip()
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce")
    return df[["ID", "Diagnosis"] + FEATURES]


DEMOGRAPHIC = ["Gender", "Age", "Smoking"]
SALIVA = ["Imag_Min", "Imag_Avg", "Real_Min", "Real_Avg"]
COHORTS = ("demographics", "saliva", "saliva_demo", "saliva_all")


def data_quality(df):
    """Flags three problems found in the UCI Exasens file (see README)."""
    df = df.copy()
    df["has_saliva"] = df[SALIVA].notna().all(axis=1)
    # Rows whose Min == Avg sit on a different scale (about -230 / -445) and include a
    # likely typo (Real = -44): probably another instrument or calibration.
    df["saliva_suspect"] = df["has_saliva"] & ((df["Imag_Min"] == df["Imag_Avg"]) |
                                               (df["Real_Avg"] > -300))
    # Rows whose (Gender, Age, Smoking) sequence copies another group's rows exactly.
    df["demo_duplicate"] = False
    demo = df[DEMOGRAPHIC].astype(str).agg("|".join, axis=1)
    for g in df["Diagnosis"].unique():
        own = demo[df.Diagnosis == g].tolist()
        others = demo[df.Diagnosis != g]
        n = len(own)
        for start in range(len(others) - n + 1):
            if others.iloc[start:start + n].tolist() == own:
                df.loc[df.Diagnosis == g, "demo_duplicate"] = True
                break
    return df


def build_dataset(task="binary", cohort="saliva"):
    """
    cohort
      demographics : Gender, Age, Smoking for every real patient. Infected rows are dropped
                     because their demographics duplicate healthy controls 81-160 row for row.
      saliva       : all 7 features, only patients with saliva measured, excluding the 10
                     suspect saliva rows. Main saliva analysis.
      saliva_demo  : the saliva patients, demographic features only (ablation: what saliva adds).
      saliva_all   : as saliva but keeping the 10 suspect rows (sensitivity analysis).
    Saliva values are never imputed across the whole table: who got measured depends
    strongly on diagnosis, so imputation would leak the label.
    task: binary = COPD (1) vs rest (0); multiclass = the groups present in the cohort.
    """
    df = data_quality(load_exasens())
    if cohort == "demographics":
        df = df[~df["demo_duplicate"]]
        feats = DEMOGRAPHIC
    elif cohort == "saliva":
        df = df[df["has_saliva"] & ~df["saliva_suspect"]]
        feats = DEMOGRAPHIC + SALIVA
    elif cohort == "saliva_demo":
        df = df[df["has_saliva"] & ~df["saliva_suspect"]]
        feats = DEMOGRAPHIC
    elif cohort == "saliva_all":
        df = df[df["has_saliva"]]
        feats = DEMOGRAPHIC + SALIVA
    else:
        raise ValueError(f"cohort must be one of {COHORTS}")
    df = df.reset_index(drop=True)
    X = df[feats].copy()
    if task == "binary":
        y = (df["Diagnosis"] == "COPD").astype(int).values
        names = ["non-COPD", "COPD"]
    else:
        names = [l for l in LABELS if l in set(df["Diagnosis"])]
        y = df["Diagnosis"].map({l: i for i, l in enumerate(names)}).values
    df.to_csv(PROCESSED / f"exasens_{cohort}.csv", index=False)
    return X, y, names, df


if __name__ == "__main__":
    full = data_quality(load_exasens())
    print(full.groupby("Diagnosis")[["has_saliva", "saliva_suspect", "demo_duplicate"]].sum()
          .assign(total=full.Diagnosis.value_counts()).to_string())
    for c in COHORTS:
        X, y, names, df = build_dataset("binary", c)
        print(f"\n{c}: {len(df)} patients, {y.sum()} COPD, features {list(X.columns)}, "
              f"missing values {int(X.isna().sum().sum())}")
