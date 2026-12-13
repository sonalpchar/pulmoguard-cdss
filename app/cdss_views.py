"""Page views and helpers for the PulmoGuard 5-page Clinical Decision Support System."""
from datetime import datetime
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from config import RESULTS
from explain import impute, prob_fn, shap_values
from preprocess_clinical import data_quality, load_exasens

SMOKING_LABELS = ["Non-smoker", "Ex-smoker", "Active smoker"]
COHORT_LABELS = {
    "demographics": "Demographics only (n=319)",
    "saliva": "Demographics + saliva (n=90)",
    "saliva_demo": "Saliva cohort, demographics only ablation (n=90)",
    "saliva_all": "Saliva incl. 10 suspect rows (n=100)",
}

PAGE_INTAKE = "1. Patient Intake"
PAGE_RISK = "2. Risk Assessment"
PAGE_BATCH = "3. Batch Triage"
PAGE_AUDIT = "4. Data Audit & EDA"
PAGE_LAB = "5. Model Lab & XAI"
PAGES = [PAGE_INTAKE, PAGE_RISK, PAGE_BATCH, PAGE_AUDIT, PAGE_LAB]


def risk_tier(prob: float):
    """Return risk tier label, hex accent color, and brief non-diagnostic guidance."""
    if prob >= 0.50:
        return (
            "High Risk",
            "#DC2626",
            "Prioritize clinical review and confirmatory spirometry referral.",
        )
    if prob >= 0.25:
        return (
            "Moderate Risk",
            "#D97706",
            "Consider follow-up screening and modifiable risk-factor counseling.",
        )
    return (
        "Low Risk",
        "#16A34A",
        "Low predicted baseline risk; continue routine preventive care.",
    )


def render_risk_banner(prob: float, model_label: str):
    """Render a color-coded COPD risk card."""
    tier, color, guidance = risk_tier(prob)
    st.markdown(
        f"""
        <div style="border-left: 6px solid {color}; background: rgba(128,128,128,0.10);
                    padding: 1.1rem 1.3rem; border-radius: 0.5rem; margin-bottom: 0.9rem;">
            <div style="font-size: 0.85rem; opacity: 0.8;">Predicted COPD Probability ({model_label})</div>
            <div style="display: flex; align-items: baseline; gap: 0.8rem; margin: 0.25rem 0;">
                <span style="font-size: 2.5rem; font-weight: 700;">{prob:.1%}</span>
                <span style="background: {color}; color: white; padding: 0.22rem 0.7rem;
                             border-radius: 999px; font-size: 0.88rem; font-weight: 600;">
                    {tier}
                </span>
            </div>
            <div style="font-size: 0.92rem; opacity: 0.9;">{guidance}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_shap_waterfall(sv_row):
    """Render a cleanly sized SHAP waterfall chart without bottom clipping."""
    plt.figure(figsize=(7.2, 3.8), dpi=140)
    shap.plots.waterfall(sv_row, max_display=len(sv_row.values), show=False)
    fig = plt.gcf()
    fig.set_size_inches(7.2, max(3.4, 0.55 * len(sv_row.values) + 1.2))
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True, width="stretch")


def score_dataframe(bundle: dict, df_in: pd.DataFrame):
    """Impute and predict COPD probabilities for a dataframe matching bundle features."""
    pipe = bundle["model"]
    cls = bundle["classes"].index("COPD")
    feats = bundle["features"]
    Z = impute(pipe, df_in[feats])
    probs = prob_fn(pipe, cls)(Z.values)
    return Z, probs


def explain_single_row(bundle: dict, row_df: pd.DataFrame):
    """Compute probability and SHAP explanation for a 1-row feature dataframe."""
    pipe, X_tr = bundle["model"], bundle["X_train"]
    cls = bundle["classes"].index("COPD")
    Z = impute(pipe, row_df[bundle["features"]])
    X_bg = impute(pipe, X_tr)
    prob = float(prob_fn(pipe, cls)(Z.values)[0])
    sv = shap_values(pipe, X_bg, Z, cls)
    return Z, prob, sv


def format_patient_report(
    model_label: str,
    vals: dict,
    prob: float,
    sv,
    features: list,
    what_if: dict,
    patient_id: str = "PT-001",
    notes: str = "",
):
    """Create a plain-text clinical screening summary for download."""
    tier, _, guidance = risk_tier(prob)
    order = np.argsort(-np.abs(sv.values[0]))
    lines = [
        "PULMOGUARD - EXPLAINABLE COPD SCREENING REPORT",
        "Research prototype only - not a medical device or clinical diagnosis.",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Patient ID: {patient_id}",
        f"Active Model: {model_label}",
    ]
    if notes.strip():
        lines.append(f"Clinical Notes: {notes.strip()}")
    lines += [
        "",
        "PATIENT INPUTS",
        f"- Age: {int(vals['Age'])} years",
        f"- Gender: {'Male (1)' if vals['Gender'] == 1 else 'Female (0)'}",
        f"- Smoking: {SMOKING_LABELS[int(vals['Smoking']) - 1]} ({int(vals['Smoking'])})",
    ]
    for k in features:
        if k.startswith(("Imag", "Real")):
            lines.append(f"- {k}: {vals[k]:.2f}")
    lines += [
        "",
        "RISK ASSESSMENT",
        f"- Predicted COPD Probability: {prob:.1%}",
        f"- Risk Tier: {tier}",
        f"- Guidance: {guidance}",
        "",
        "TOP SHAP EXPLANATION FACTORS (probability units)",
    ]
    for j in order:
        f, v = features[j], float(sv.values[0][j])
        lines.append(f"- {f} = {vals[f]:.2f} -> {'raises' if v > 0 else 'lowers'} risk by {abs(v):.3f}")
    lines += ["", "MODIFIABLE FACTOR WHAT-IF (SMOKING STATUS)"]
    for label, p_cf in what_if.items():
        lines.append(f"- {label}: {p_cf:.1%}")
    return "\n".join(lines) + "\n"


def _normalize_uploaded_df(raw: pd.DataFrame, features: list):
    """Normalize common column encodings (Gender/Smoking text or numeric) for batch CSVs."""
    df = raw.copy()
    missing = [c for c in features if c not in df.columns]
    if missing:
        return None, f"Missing required columns: {', '.join(missing)}"
    if df["Gender"].dtype == object:
        g_map = {"female": 0, "f": 0, "0": 0, "male": 1, "m": 1, "1": 1}
        df["Gender"] = df["Gender"].astype(str).str.strip().str.lower().map(g_map)
    if df["Smoking"].dtype == object:
        s_map = {
            "non-smoker": 1, "non": 1, "never": 1, "1": 1,
            "ex-smoker": 2, "ex": 2, "former": 2, "2": 2,
            "active smoker": 3, "active": 3, "current": 3, "3": 3,
        }
        df["Smoking"] = df["Smoking"].astype(str).str.strip().str.lower().map(s_map)
    for c in features:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, None


@st.cache_data
def load_audit_table():
    """Load raw Exasens records with data-quality flags."""
    return data_quality(load_exasens())


def _load_json(name: str):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def _default_patient_vals(bundle: dict) -> dict:
    """Return cohort-median defaults for a patient intake record."""
    med = impute(bundle["model"], bundle["X_train"]).median()
    vals = {
        "Age": float(round(med["Age"])),
        "Gender": float(round(med["Gender"])),
        "Smoking": float(round(med["Smoking"])),
    }
    for k in bundle["features"]:
        if k.startswith(("Imag", "Real")):
            vals[k] = float(round(med[k], 2))
    return vals


def page_patient_intake(bundle: dict, model_label: str):
    """Page 1: Clean patient intake form that stores inputs and routes to Risk Assessment."""
    st.subheader("Patient Clinical Intake")
    st.caption(
        "Enter patient demographics and optional saliva permittivity readings, then click "
        "**Predict COPD Risk** to generate the full risk & SHAP report on the next page."
    )

    features = bundle["features"]
    saliva_cols = [f for f in features if f.startswith(("Imag", "Real"))]
    defaults = _default_patient_vals(bundle)
    saved = st.session_state.get("patient_record", {})
    saved_vals = saved.get("vals", {})

    c_form, c_summary = st.columns([1.45, 1.0], gap="large")
    with c_form:
        st.markdown("#### 1. Patient Identification")
        id_col, note_col = st.columns([1, 2])
        patient_id = id_col.text_input("Patient ID", value=saved.get("patient_id", "PT-001"))
        notes = note_col.text_input(
            "Visit / Symptom Notes (optional)",
            value=saved.get("notes", ""),
            placeholder="e.g. Persistent cough, shortness of breath on exertion",
        )

        st.markdown("#### 2. Demographics & Smoking History")
        d1, d2, d3 = st.columns(3)
        age = d1.number_input(
            "Age (years)",
            min_value=18,
            max_value=100,
            value=int(saved_vals.get("Age", defaults["Age"])),
        )
        gender_idx = 1 if saved_vals.get("Gender", defaults["Gender"]) == 1 else 0
        gender_str = d2.radio("Gender", ["Female", "Male"], index=gender_idx, horizontal=True)
        smoke_idx = max(0, min(2, int(saved_vals.get("Smoking", defaults["Smoking"])) - 1))
        smoke_str = d3.selectbox("Smoking status", SMOKING_LABELS, index=smoke_idx)

        vals = {
            "Age": float(age),
            "Gender": 1.0 if gender_str == "Male" else 0.0,
            "Smoking": float(SMOKING_LABELS.index(smoke_str) + 1),
        }

        if saliva_cols:
            st.markdown("#### 3. Saliva Dielectric Permittivity")
            st.caption("Exasens sensor measurements (pre-filled with clean cohort medians).")
            s_cols = st.columns(2)
            for idx, k in enumerate(saliva_cols):
                vals[k] = s_cols[idx % 2].number_input(
                    k,
                    value=float(saved_vals.get(k, defaults[k])),
                    format="%.2f",
                )

    with c_summary:
        clf_name = type(bundle["model"].named_steps["clf"]).__name__
        st.markdown("#### Intake Summary")
        st.info(
            f"**Patient ID:** `{patient_id or 'PT-001'}`\n\n"
            f"**Profile:** {int(age)} yrs · {gender_str} · {smoke_str}\n\n"
            f"**Selected Model:** `{model_label}` ({clf_name})\n\n"
            f"**Features Included:** {', '.join(features)}"
        )

        if st.button("Predict COPD Risk & View Report ->", type="primary", width="stretch"):
            st.session_state["patient_record"] = {
                "patient_id": patient_id or "PT-001",
                "notes": notes,
                "vals": vals,
            }
            st.session_state["pending_page"] = PAGE_RISK
            st.rerun()

        if st.button("Reset Inputs to Cohort Medians", width="stretch"):
            st.session_state["patient_record"] = {
                "patient_id": "PT-001",
                "notes": "",
                "vals": defaults,
            }
            st.rerun()


def page_risk_assessment(bundle: dict, model_label: str):
    """Page 2: Dedicated Risk Prediction, SHAP Explainability, What-If Simulator, and Report Export."""
    st.subheader("COPD Risk Assessment & Explainability Report")

    record = st.session_state.get("patient_record")
    if not record:
        st.warning("No patient data submitted yet. Please enter patient details on **1. Patient Intake** first.")
        b1, b2 = st.columns(2)
        if b1.button("<- Go to Patient Intake", type="primary", width="stretch"):
            st.session_state["pending_page"] = PAGE_INTAKE
            st.rerun()
        if b2.button("Load Sample Patient (Age 75, Female, Active smoker)", width="stretch"):
            vals = _default_patient_vals(bundle)
            vals.update({"Age": 75.0, "Gender": 0.0, "Smoking": 3.0})
            st.session_state["patient_record"] = {
                "patient_id": "SAMPLE-75F",
                "notes": "Sample profile for demonstration",
                "vals": vals,
            }
            st.rerun()
        return

    features = bundle["features"]
    defaults = _default_patient_vals(bundle)
    vals = {**defaults, **record["vals"]}
    patient_id = record.get("patient_id", "PT-001")
    notes = record.get("notes", "")

    top_left, top_right = st.columns([3, 1])
    gender_txt = "Male" if vals["Gender"] == 1 else "Female"
    smoke_txt = SMOKING_LABELS[int(vals["Smoking"]) - 1]
    top_left.caption(
        f"**Patient:** `{patient_id}` · **Age:** `{int(vals['Age'])}` · "
        f"**Gender:** `{gender_txt}` · **Smoking:** `{smoke_txt}`"
        + (f" · **Notes:** {notes}" if notes else "")
    )
    if top_right.button("<- Edit Patient Inputs", width="stretch"):
        st.session_state["pending_page"] = PAGE_INTAKE
        st.rerun()

    row = pd.DataFrame([vals])[features]
    Z, prob, sv = explain_single_row(bundle, row)

    render_risk_banner(prob, model_label)

    c_reasons, c_water = st.columns([1.0, 1.5], gap="large")
    order = np.argsort(-np.abs(sv.values[0]))
    with c_reasons:
        st.markdown("#### Top Contributing Factors (SHAP)")
        for j in order[:3]:
            f_name = features[j]
            val = float(Z.iloc[0, j])
            phi = float(sv.values[0][j])
            direction = "Raises risk" if phi > 0 else "Lowers risk"
            st.metric(
                f"{f_name} = {val:.2f}",
                f"{phi:+.3f}",
                direction,
                delta_color="inverse" if phi > 0 else "normal",
            )
        with st.expander("View all feature contributions", expanded=False):
            attr_df = pd.DataFrame(
                {
                    "Feature": [features[j] for j in order],
                    "Input Value": [round(float(Z.iloc[0, j]), 2) for j in order],
                    "SHAP Impact (Prob.)": [round(float(sv.values[0][j]), 4) for j in order],
                }
            )
            st.dataframe(attr_df, hide_index=True, width="stretch")

    with c_water:
        st.markdown("#### SHAP Waterfall Breakdown")
        render_shap_waterfall(sv[0])

    st.divider()
    st.markdown("#### What-If Simulator: Modifiable Factor (Smoking Cessation)")
    st.caption("Keeps Age, Gender, and saliva values fixed while testing each smoking category on the trained model.")
    what_if = {}
    cf_cols = st.columns(3)
    for idx, label in enumerate(SMOKING_LABELS, start=1):
        cf_vals = {**vals, "Smoking": float(idx)}
        _, p_cf = score_dataframe(bundle, pd.DataFrame([cf_vals])[features])
        p_val = float(p_cf[0])
        what_if[label] = p_val
        delta_p = p_val - prob
        cf_cols[idx - 1].metric(
            label,
            f"{p_val:.1%}",
            "Current selection" if abs(delta_p) < 1e-6 else f"{delta_p:+.1%} vs current",
            delta_color="off" if abs(delta_p) < 1e-6 else "inverse",
        )

    report_txt = format_patient_report(model_label, vals, prob, sv, features, what_if, patient_id, notes)
    st.download_button(
        "Download Clinical Screening Report (.txt)",
        data=report_txt,
        file_name=f"pulmoguard_{patient_id}_report.txt",
        mime="text/plain",
    )


def page_batch_triage(bundle: dict, model_label: str):
    """Page 3: Batch CSV screening, triage ranking, distribution, and drill-down."""
    st.subheader("Batch Screening & Clinical Triage Queue")
    st.caption(
        f"Score multiple patients at once using **{model_label}**, stratify by risk tier, "
        "and inspect or open any patient's full Risk Assessment."
    )

    features = bundle["features"]
    source = st.radio(
        "Patient batch source",
        ["Held-out Exasens test cohort", "Upload patient CSV"],
        horizontal=True,
    )

    batch_df, y_true = None, None
    if source == "Held-out Exasens test cohort":
        batch_df = bundle["X_test"].copy().reset_index(drop=True)
        batch_df.insert(0, "Patient_Row", [f"Test-{i+1:02d}" for i in range(len(batch_df))])
        show_truth = st.checkbox("Show ground-truth COPD label for validation", value=True)
        if show_truth:
            y_true = bundle["y_test"]
    else:
        template_df = bundle["X_test"].head(5).copy()
        st.download_button(
            "Download sample CSV template",
            data=template_df.to_csv(index=False),
            file_name=f"pulmoguard_template_{bundle['cohort']}.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload CSV with patient features", type=["csv"])
        if uploaded is not None:
            raw = pd.read_csv(uploaded)
            norm_df, err = _normalize_uploaded_df(raw, features)
            if err:
                st.error(err)
                return
            batch_df = norm_df
            if "Patient_Row" not in batch_df.columns:
                id_col = next((c for c in raw.columns if c.lower() in ("id", "patient_id")), None)
                ids = raw[id_col].astype(str) if id_col else [f"Row-{i+1:02d}" for i in range(len(batch_df))]
                batch_df.insert(0, "Patient_Row", ids)

    if batch_df is None or batch_df.empty:
        st.info("Upload a CSV or switch to the held-out test cohort to run batch triage.")
        return

    _, probs = score_dataframe(bundle, batch_df)
    tiers = [risk_tier(p)[0] for p in probs]
    triage = batch_df[["Patient_Row"] + features].copy()
    triage.insert(1, "COPD_Probability", np.round(probs, 4))
    triage.insert(2, "Risk_Tier", tiers)
    if y_true is not None:
        triage.insert(3, "Actual_Diagnosis", ["COPD" if y == 1 else "non-COPD" for y in y_true])

    n_total = len(triage)
    n_high = sum(t == "High Risk" for t in tiers)
    n_mod = sum(t == "Moderate Risk" for t in tiers)
    n_low = sum(t == "Low Risk" for t in tiers)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Screened", n_total)
    k2.metric("High Risk (>=50%)", n_high)
    k3.metric("Moderate Risk (25-49%)", n_mod)
    k4.metric("Low Risk (<25%)", n_low)

    c_tbl, c_hist = st.columns([1.6, 1.0], gap="large")
    with c_tbl:
        tier_filter = st.multiselect(
            "Filter triage queue by risk tier",
            ["High Risk", "Moderate Risk", "Low Risk"],
            default=["High Risk", "Moderate Risk", "Low Risk"],
        )
        filtered = triage[triage["Risk_Tier"].isin(tier_filter)].sort_values(
            "COPD_Probability", ascending=False
        )
        st.dataframe(
            filtered.style.format({"COPD_Probability": "{:.1%}"}),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Export Triage Results (.csv)",
            data=filtered.to_csv(index=False),
            file_name=f"pulmoguard_triage_{bundle['cohort']}.csv",
            mime="text/csv",
        )

    with c_hist:
        fig, ax = plt.subplots(figsize=(5, 3.6), dpi=130)
        ax.hist(probs * 100, bins=10, range=(0, 100), color="#3B82F6", edgecolor="white", alpha=0.85)
        ax.axvline(25, color="#D97706", linestyle="--", lw=1.5, label="Moderate (25%)")
        ax.axvline(50, color="#DC2626", linestyle="--", lw=1.5, label="High (50%)")
        ax.set(title="Cohort Risk Distribution", xlabel="Predicted COPD Risk (%)", ylabel="Patients")
        ax.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True, width="stretch")

    st.divider()
    st.markdown("#### Patient Drill-Down Explanation")
    if not filtered.empty:
        selected_id = st.selectbox("Select patient from queue to inspect", filtered["Patient_Row"].tolist())
        if selected_id:
            idx = triage.index[triage["Patient_Row"] == selected_id][0]
            _, p_sel, sv_sel = explain_single_row(bundle, batch_df.loc[[idx], features])
            d1, d2 = st.columns([1, 2])
            with d1:
                render_risk_banner(p_sel, model_label)
                if st.button("Open Full Report on Risk Assessment Page ->", width="stretch"):
                    st.session_state["patient_record"] = {
                        "patient_id": selected_id,
                        "notes": "Loaded from Batch Triage Queue",
                        "vals": {k: float(batch_df.loc[idx, k]) for k in features},
                    }
                    st.session_state["pending_page"] = PAGE_RISK
                    st.rerun()
            with d2:
                render_shap_waterfall(sv_sel[0])


def page_data_audit():
    """Page 4: Exasens data-quality audit funnel and interactive exploratory charts."""
    st.subheader("Dataset Audit & Exploratory Cohort Analysis")
    st.caption("Why data hygiene comes before modeling on the UCI Exasens dataset (399 raw records).")

    full = load_audit_table()
    n_raw = len(full)
    n_dup = int(full["demo_duplicate"].sum())
    n_saliva = int(full["has_saliva"].sum())
    n_suspect = int(full["saliva_suspect"].sum())
    n_demo_clean = int((~full["demo_duplicate"]).sum())
    n_saliva_clean = int((full["has_saliva"] & ~full["saliva_suspect"]).sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Raw Exasens Patients", n_raw)
    k2.metric("Duplicated 'Infected' Dropped", n_dup)
    k3.metric("Clean Demographics Cohort", n_demo_clean)
    k4.metric("Clean Saliva Cohort", n_saliva_clean, f"{n_suspect} suspect isolated", delta_color="off")

    st.markdown("#### Three Data-Quality Findings Handled Before Training")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.info(
            "**1. Diagnosis-Dependent Missingness**\n\n"
            f"Saliva was measured for only **{n_saliva} / {n_raw}** patients "
            "(40% COPD among measured vs. 13% among unmeasured). "
            "Global imputation would leak the diagnosis label, so saliva is never imputed."
        )
    with f2:
        st.warning(
            "**2. 80 Row-for-Row Duplicate Records**\n\n"
            "All 80 `Infected` rows copy `(Gender, Age, Smoking)` from healthy controls 81–160 "
            "row-for-row. They are excluded from the `demographics` cohort."
        )
    with f3:
        st.error(
            "**3. 10 Off-Scale Saliva Readings**\n\n"
            "10 saliva rows (5 COPD, 5 HC) have `Imag_Min == Imag_Avg` or `Real_Avg > -300` "
            "(one with `Real = -44`). Excluded from main `saliva` (n=90), tested in `saliva_all` (n=100)."
        )

    audit_summary = (
        full.groupby("Diagnosis")[["has_saliva", "saliva_suspect", "demo_duplicate"]]
        .sum()
        .assign(total=full["Diagnosis"].value_counts())[["total", "has_saliva", "saliva_suspect", "demo_duplicate"]]
    )
    with st.expander("Audit breakdown by diagnosis group", expanded=True):
        st.dataframe(audit_summary, width="stretch")

    st.divider()
    cohort_view = st.radio(
        "Explore clean processed cohort",
        ["Clean Demographics (n=319)", "Clean Saliva (n=90)"],
        horizontal=True,
    )
    sub = full[~full["demo_duplicate"]] if "319" in cohort_view else full[full["has_saliva"] & ~full["saliva_suspect"]]
    sub = sub.copy()
    sub["Group"] = np.where(sub["Diagnosis"] == "COPD", "COPD", "non-COPD")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=130)
        for grp, col in [("COPD", "#DC2626"), ("non-COPD", "#2563EB")]:
            ax.hist(
                sub.loc[sub["Group"] == grp, "Age"],
                bins=14,
                alpha=0.55,
                label=f"{grp} (mean {sub.loc[sub['Group']==grp, 'Age'].mean():.1f})",
                color=col,
            )
        ax.set(title="Age Distribution: COPD vs non-COPD", xlabel="Age (years)", ylabel="Patients")
        ax.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True, width="stretch")

    with c2:
        smoke_tbl = pd.crosstab(sub["Smoking"], sub["Group"])
        smoke_tbl.index = [SMOKING_LABELS[int(i) - 1] for i in smoke_tbl.index]
        fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=130)
        smoke_tbl.plot(kind="bar", ax=ax, color={"COPD": "#DC2626", "non-COPD": "#2563EB"}, rot=0)
        ax.set(title="Smoking Status vs COPD Count", xlabel="", ylabel="Patients")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True, width="stretch")

    with st.expander("Preview clean cohort records"):
        st.dataframe(sub.head(50), hide_index=True, width="stretch")


def page_model_lab():
    """Page 5: 6-model CV benchmarks, ablation comparison, XAI validation, and audio module status."""
    st.subheader("Model Benchmarking & Explainability Validation Lab")
    st.caption("Leak-free 5x5 repeated stratified CV benchmarks, ablation tests, and SHAP vs. LIME checks.")

    t_bench, t_xai, t_ext = st.tabs(
        ["Model Comparison & Ablation", "XAI Validation (SHAP & LIME)", "Multiclass & Audio Modules"]
    )

    with t_bench:
        cohort = st.selectbox("Select experiment cohort", list(COHORT_LABELS), format_func=lambda k: COHORT_LABELS[k])
        cv_path = RESULTS / f"clinical_cv_{cohort}_binary.csv"
        summ = _load_json(f"clinical_summary_{cohort}_binary.json")
        if summ and cv_path.exists():
            cv_df = pd.read_csv(cv_path)
            test_m = summ["test"]
            ci = test_m.get("AUC_95CI", [float("nan"), float("nan")])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Best Model", f"{summ['best_model']}{' + SMOTE' if summ['smote'] else ''}")
            m2.metric("5x5 CV AUC", f"{summ['cv']['AUC']:.3f} ± {summ['cv']['AUC_sd']:.3f}")
            m3.metric("Held-Out Test AUC", f"{test_m['AUC']:.3f}", f"95% CI [{ci[0]:.2f}-{ci[1]:.2f}]", delta_color="off")
            m4.metric("Test Sensitivity / Spec.", f"{test_m['Sensitivity']:.2f} / {test_m['Specificity']:.2f}")

            c_left, c_right = st.columns([1.2, 1.0], gap="large")
            with c_left:
                fig, ax = plt.subplots(figsize=(6, 4.2), dpi=130)
                labels = [f"{r.Model} ({'SMOTE' if r.SMOTE else 'No SMOTE'})" for _, r in cv_df.iterrows()]
                ax.barh(labels[::-1], cv_df["AUC"].values[::-1], color="#2563EB", alpha=0.85)
                ax.set(xlim=(0.8, 1.0), title=f"CV ROC-AUC Comparison ({cohort})", xlabel="Mean 5x5 CV AUC")
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True, width="stretch")

            with c_right:
                roc_png = RESULTS / f"clinical_roc_calibration_{cohort}.png"
                if roc_png.exists():
                    st.image(str(roc_png), caption=f"ROC & Calibration ({cohort})")

            st.dataframe(cv_df.round(4), hide_index=True, width="stretch")

            st.markdown("#### Key Ablation Finding: Does Saliva Improve Over Demographics?")
            st.info(
                "On the exact same 90 saliva-measured patients, **Demographics only (`saliva_demo`, SVM + SMOTE)** "
                "achieves CV AUC **0.975**, while **Demographics + Saliva (`saliva`, RandomForest + SMOTE)** "
                "achieves **0.951**. Meanwhile, **Age alone** on Exasens yields AUC ~0.904. "
                "Therefore, saliva permittivity adds no measurable predictive gain on this dataset."
            )

    with t_xai:
        x_cohort = st.radio("Cohort for XAI validation", ["demographics", "saliva"], horizontal=True)
        ex = _load_json(f"explain_summary_{x_cohort}_binary.json")
        if ex:
            x1, x2, x3, x4 = st.columns(4)
            x1.metric("SHAP-LIME Spearman rho", f"{ex['shap_lime_spearman']:.3f}", f"p = {ex['shap_lime_p']}")
            x2.metric("Top-3 Feature Overlap", ex["shap_lime_top3_overlap"])
            x3.metric("Per-Patient Median rho", f"{ex['per_patient_spearman_median']:.3f}")
            x4.metric("5-Fold SHAP Stability", f"{ex['fold_pairwise_spearman_mean']:.3f}")

        p1, p2 = st.columns(2)
        for col, fname, cap in [
            (p1, f"shap_bar_{x_cohort}.png", "Mean |SHAP| Global Importance"),
            (p2, f"shap_beeswarm_{x_cohort}.png", "SHAP Beeswarm (Feature Impact Direction)"),
        ]:
            if (RESULTS / fname).exists():
                col.image(str(RESULTS / fname), caption=cap)

        p3, p4 = st.columns(2)
        for col, fname, cap in [
            (p3, f"pdp_{x_cohort}.png", "Partial Dependence (Age & Smoking)"),
            (p4, f"shap_waterfall_{x_cohort}.png", "Example High-Risk Test Patient Waterfall"),
        ]:
            if (RESULTS / fname).exists():
                col.image(str(RESULTS / fname), caption=cap)

    with t_ext:
        st.markdown("#### Multiclass Screening (COPD vs HC vs Asthma vs Infected)")
        mc_rows = []
        for c in ("demographics", "saliva"):
            m = _load_json(f"clinical_summary_{c}_multiclass.json")
            if m:
                mc_rows.append(
                    {
                        "Cohort": c,
                        "Classes": ", ".join(m["class_counts"].keys()),
                        "Best Model": m["best_model"],
                        "CV Macro AUC": round(m["cv"]["AUC"], 3),
                        "Test Macro AUC": round(m["test"]["AUC"], 3),
                        "Test Macro F1": round(m["test"]["F1_macro"], 3),
                    }
                )
        if mc_rows:
            st.dataframe(pd.DataFrame(mc_rows), hide_index=True, width="stretch")

        st.markdown("#### Implemented Acoustic & Multimodal Code Modules (Not Yet Trained on Real Audio)")
        st.write(
            "The repository also includes a lung-sound auscultation pipeline in `src/` tested on synthetic data; "
            "downloading `RespiratoryDatabase@TR` or `ICBHI 2017` into `data/raw/` enables point-of-care audio grading:"
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {"Module": "src/preprocess_audio.py", "Role": "4 kHz resampling, 100-1800 Hz bandpass, 5s segments, 72 MFCC/spectral features + log-mel spectrograms"},
                    {"Module": "src/train_acoustic.py", "Role": "Patient-grouped StratifiedGroupKFold Random Forest for COPD0-COPD4 severity + TreeExplainer SHAP + ICBHI transfer check"},
                    {"Module": "src/train_cnn.py", "Role": "PyTorch LungCNN on log-mel spectrograms + Grad-CAM time-frequency heatmaps"},
                    {"Module": "src/fusion.py", "Role": "Patient-level late fusion (weighted average & logistic stacking) of clinical + acoustic branches"},
                ]
            ),
            hide_index=True,
            width="stretch",
        )
