"""Breast Cancer Diagnostic Assistant — Streamlit deployment of the best model.

Launch from the project root:

    streamlit run app/app.py

The application loads the full scikit-learn pipeline saved by the notebook
(models/breast_cancer_model.joblib) together with its metadata
(models/metadata.json), so the exact same preprocessing (median imputation +
standardisation) used during training is applied to every new instance.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "breast_cancer_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"
MODEL_CARD_PATH = BASE_DIR / "models" / "model_card.md"
EXAMPLE_PATH = BASE_DIR / "data" / "example_patients.csv"

st.set_page_config(
    page_title="Breast Cancer Diagnostic Assistant",
    page_icon="🩺",
    layout="wide",
)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata() -> dict:
    with open(METADATA_PATH, encoding="utf-8") as handle:
        return json.load(handle)


if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error(
        "Model artefacts not found. Run the notebook `final_project.ipynb` first: "
        "it saves `models/breast_cancer_model.joblib` and `models/metadata.json`."
    )
    st.stop()

model = load_model()
metadata = load_metadata()
FEATURES: list[str] = metadata["features"]
MEDIANS: dict = metadata["medians"]
MINIMUMS: dict = metadata["minimums"]
MAXIMUMS: dict = metadata["maximums"]
TOP_FEATURES: list[str] = metadata["top_features"]
METRICS: dict = metadata["holdout_metrics"]


def predict_frame(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Score a frame that contains the 30 feature columns (any extra columns are kept)."""
    features = frame.reindex(columns=FEATURES).apply(pd.to_numeric, errors="coerce")
    probability = model.predict_proba(features)[:, 1]
    result = frame.copy()
    result["probability_malignant"] = probability.round(4)
    result["prediction"] = np.where(probability >= threshold, "Malignant", "Benign")
    return result


def risk_badge(probability: float, threshold: float) -> None:
    label = "Malignant" if probability >= threshold else "Benign"
    colour = "#e76f51" if label == "Malignant" else "#2a9d8f"
    st.markdown(
        f"""
        <div style="border-radius:12px;padding:18px 22px;background:{colour}15;
                    border:2px solid {colour};">
          <div style="font-size:0.9rem;color:#555;">Predicted class</div>
          <div style="font-size:2rem;font-weight:700;color:{colour};">{label}</div>
          <div style="font-size:1rem;color:#333;">
            Estimated probability of malignancy: <b>{probability:.1%}</b>
            &nbsp;·&nbsp; decision threshold: {threshold:.2f}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("🩺 Diagnostic Assistant")
    st.caption("Breast Cancer Wisconsin (Diagnostic) — ML & DM final project")
    st.markdown(f"**Model:** {metadata['model_name']}")
    st.markdown(f"**Trained on:** {metadata['training_samples']} patients")
    threshold = st.slider(
        "Decision threshold (P(malignant) ≥ threshold → malignant)",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Lower the threshold to increase sensitivity (fewer missed cancers) "
        "at the cost of more false alarms.",
    )
    st.divider()
    st.markdown("**Hold-out performance (114 unseen patients)**")
    col_a, col_b = st.columns(2)
    col_a.metric("Accuracy", f"{METRICS['accuracy']:.3f}")
    col_b.metric("Recall (M)", f"{METRICS['recall']:.3f}")
    col_a.metric("F1 (M)", f"{METRICS['f1']:.3f}")
    col_b.metric("ROC-AUC", f"{METRICS['roc_auc']:.3f}")
    st.divider()
    st.warning("Educational prototype — **not a medical device**. Do not use for clinical decisions.", icon="⚠️")

st.title("Breast Cancer Diagnostic Assistant")
st.write(
    "Estimate whether a breast mass is **malignant** or **benign** from the 30 nuclear "
    "descriptors computed on a fine-needle aspirate (FNA) image."
)

tab_single, tab_batch, tab_card = st.tabs(["Single patient", "Batch prediction (CSV)", "Model card"])

# --------------------------------------------------------------------------- #
# Single patient
# --------------------------------------------------------------------------- #
with tab_single:
    st.subheader("Single-patient prediction")
    st.caption(
        f"The {len(TOP_FEATURES)} most influential features (permutation importance) are adjustable. "
        f"The remaining {len(FEATURES) - len(TOP_FEATURES)} features are fixed at the training-cohort "
        "medians; expand the panel below to edit them as well."
    )

    values: dict[str, float] = {}
    left, right = st.columns(2)
    for index, feature in enumerate(TOP_FEATURES):
        low, high, median = MINIMUMS[feature], MAXIMUMS[feature], MEDIANS[feature]
        step = float((high - low) / 200) or 0.001
        column = left if index % 2 == 0 else right
        values[feature] = column.slider(
            feature,
            min_value=float(low),
            max_value=float(high),
            value=float(median),
            step=step,
            format="%.4f" if high < 10 else "%.2f",
        )

    with st.expander("Other features (default = cohort median)"):
        other = [feature for feature in FEATURES if feature not in TOP_FEATURES]
        cols = st.columns(3)
        for index, feature in enumerate(other):
            values[feature] = cols[index % 3].number_input(
                feature,
                min_value=float(MINIMUMS[feature]) * 0.5,
                max_value=float(MAXIMUMS[feature]) * 1.5,
                value=float(MEDIANS[feature]),
                format="%.5f",
            )

    row = pd.DataFrame([values])[FEATURES]
    probability = float(model.predict_proba(row)[0, 1])
    st.divider()
    result_col, chart_col = st.columns([1.1, 1])
    with result_col:
        risk_badge(probability, threshold)
        st.progress(min(max(probability, 0.0), 1.0), text="P(malignant)")
    with chart_col:
        st.markdown("**Entered values vs. cohort median (top features)**")
        comparison = pd.DataFrame(
            {
                "value": [values[f] for f in TOP_FEATURES],
                "median": [MEDIANS[f] for f in TOP_FEATURES],
            },
            index=TOP_FEATURES,
        )
        comparison["relative to median"] = comparison["value"] / comparison["median"]
        st.dataframe(comparison.style.format("{:.3f}"))

# --------------------------------------------------------------------------- #
# Batch
# --------------------------------------------------------------------------- #
with tab_batch:
    st.subheader("Batch prediction")
    st.write(
        "Upload a CSV file whose columns include the 30 feature names (same spelling as the "
        "scikit-learn dataset, e.g. `mean radius`, `worst concave points`). Missing values are "
        "imputed with the training medians by the saved pipeline."
    )
    if EXAMPLE_PATH.exists():
        st.download_button(
            "Download an example CSV (12 test patients)",
            EXAMPLE_PATH.read_bytes(),
            file_name="example_patients.csv",
            mime="text/csv",
        )
    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is not None:
        frame = pd.read_csv(uploaded)
        missing = [feature for feature in FEATURES if feature not in frame.columns]
        if len(missing) == len(FEATURES):
            st.error("None of the expected feature columns were found in the file.")
        else:
            if missing:
                st.info(f"{len(missing)} feature column(s) missing; they will be imputed: {missing}")
            scored = predict_frame(frame, threshold)
            n_malignant = int((scored["prediction"] == "Malignant").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Patients scored", len(scored))
            c2.metric("Predicted malignant", n_malignant)
            c3.metric("Predicted benign", len(scored) - n_malignant)
            st.dataframe(
                scored[["probability_malignant", "prediction"] + FEATURES[:6]],
            )
            buffer = io.StringIO()
            scored.to_csv(buffer, index=False)
            st.download_button(
                "Download predictions",
                buffer.getvalue(),
                file_name="predictions.csv",
                mime="text/csv",
            )

# --------------------------------------------------------------------------- #
# Model card
# --------------------------------------------------------------------------- #
with tab_card:
    st.subheader("Model card")
    if MODEL_CARD_PATH.exists():
        st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    metrics_table = pd.DataFrame(
        {"metric": list(METRICS.keys()), "hold-out value": list(METRICS.values())}
    ).set_index("metric")
    st.markdown("#### Hold-out metrics")
    st.dataframe(metrics_table.style.format("{:.4f}"))
    st.markdown("#### Most influential features")
    st.write(", ".join(TOP_FEATURES))
    st.caption(
        f"scikit-learn {metadata['sklearn_version']} · random seed {metadata['random_state']} · "
        f"artefact created {metadata['created']}"
    )
