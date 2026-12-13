"""PulmoGuard Clinical Decision Support System (CDSS) for COPD Screening.

Run with:  streamlit run app/dashboard.py
Pages:
  1. Patient Intake (collects patient profile and routes to Risk Assessment)
  2. Risk Assessment & Explainability (predicted COPD risk, SHAP, What-If, export)
  3. Batch Triage (multi-patient screening and queue export)
  4. Data Audit & EDA (Exasens cleaning funnel & exploratory plots)
  5. Model Lab & XAI (6-model CV benchmarks, ablation, SHAP vs. LIME validation)

Research prototype only - not a medical device.
"""
import sys
from pathlib import Path

import joblib
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import RESULTS  # noqa: E402
from cdss_views import (  # noqa: E402
    PAGE_AUDIT,
    PAGE_BATCH,
    PAGE_INTAKE,
    PAGE_LAB,
    PAGE_RISK,
    PAGES,
    page_batch_triage,
    page_data_audit,
    page_model_lab,
    page_patient_intake,
    page_risk_assessment,
)

st.set_page_config(page_title="PulmoGuard CDSS", layout="wide")


@st.cache_resource
def load_bundle(filename: str):
    """Load and cache a trained scikit-learn/imblearn model bundle."""
    return joblib.load(RESULTS / filename)


MODEL_FILES = {
    "Demographics only": "clinical_best_demographics_binary.joblib",
    "Demographics + saliva": "clinical_best_saliva_binary.joblib",
}
available_models = {k: v for k, v in MODEL_FILES.items() if (RESULTS / v).exists()}
if not available_models:
    st.error("No trained model yet. Run `python src/run_all.py --clinical` first.")
    st.stop()

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = PAGE_INTAKE
if "pending_page" in st.session_state:
    st.session_state["nav_page"] = st.session_state.pop("pending_page")

st.sidebar.title("PulmoGuard CDSS")
st.sidebar.caption("Explainable COPD Screening Prototype")

active_page = st.sidebar.radio("Navigation", PAGES, key="nav_page")

st.sidebar.divider()
model_choice = st.sidebar.radio("Active Screening Model", list(available_models))
bundle = load_bundle(available_models[model_choice])

clf_name = type(bundle["model"].named_steps["clf"]).__name__
n_cohort = len(bundle["X_train"]) + len(bundle["X_test"])
st.sidebar.caption(
    f"Classifier: `{clf_name}`\n\n"
    f"Cohort size: `{n_cohort}` patients ({len(bundle['features'])} features)"
)
st.sidebar.divider()
st.sidebar.caption("Student research prototype. Not for clinical diagnosis.")

st.title("PulmoGuard — Explainable COPD Screening CDSS")
st.caption(
    "Clinical Decision Support prototype combining Exasens cohort modeling, "
    "data-quality auditing, and SHAP/LIME explainability. Not for clinical use."
)

if active_page == PAGE_INTAKE:
    page_patient_intake(bundle, model_choice)
elif active_page == PAGE_RISK:
    page_risk_assessment(bundle, model_choice)
elif active_page == PAGE_BATCH:
    page_batch_triage(bundle, model_choice)
elif active_page == PAGE_AUDIT:
    page_data_audit()
elif active_page == PAGE_LAB:
    page_model_lab()
