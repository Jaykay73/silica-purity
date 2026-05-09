from pathlib import Path
from typing import Dict, List, Tuple, Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# SILICA PROCESS PREDICTION APP
# Supports:
# 1. Acidity-based model bundle
# 2. Alkalinity-based model bundle
#
# Expected model files in same folder as app.py:
# - acidity_silica_multi_output_models.pkl
# - alkalinity_silica_multi_output_models.pkl
#
# Each bundle should be a dictionary with:
# {
#   "input_features": [...],
#   "targets": [...],
#   "models": {target_name: trained_pipeline, ...}
# }
# ============================================================

st.set_page_config(
    page_title="Silica Process Predictor",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =========================
# FILE PATHS
# =========================
ACIDITY_MODEL_PATH = Path("acidity_silica_multi_output_models.pkl")
ALKALINITY_MODEL_PATH = Path("alkalinity_silica_multi_output_models.pkl")

# =========================
# FEATURE SCHEMAS
# =========================
ACIDITY_FEATURES = [
    "Calcination Temp (°C)",
    "Calcination Time (h)",
    "Calcination Atmosphere",
    "Acid Type",
    "Acid Concentration (M)",
    "Leaching Duration (min)",
]

ALKALINITY_FEATURES = [
    "Calcination Temp (°C)",
    "Calcination Time (h)",
    "Atmosphere",
    "Alkali Type",
    "Alkali Conc. (M)",
    "Leach Duration (min)",
]

TARGET_DISPLAY_ORDER = [
    "Final SiO₂ Purity (wt%)",
    "SiO₂ Purity (wt%)",
    "Silica Yield (%)",
    "Particle Size (nm)",
]

# =========================
# UI OPTIONS
# =========================
ATMOSPHERE_OPTIONS = [
    "Air",
    "Oxygen",
    "Nitrogen",
    "Argon",
    "Inert",
    "Vacuum",
    "Controlled",
    "Unknown",
]

ACID_TYPE_OPTIONS = [
    "HCl",
    "HNO₃",
    "H2SO4",
    "Citric acid",
    "Acetic acid",
    "Oxalic acid",
    "Mixed acid",
    "Unknown",
]

ALKALI_TYPE_OPTIONS = [
    "NaOH",
    "KOH",
    "NH4OH",
    "Na2CO3",
    "K2CO3",
    "Mixed alkali",
    "Unknown",
]

# =========================
# EXAMPLE CSV TEMPLATES
# =========================
ACIDITY_EXAMPLE = pd.DataFrame(
    [
        {
            "Calcination Temp (°C)": 700.0,
            "Calcination Time (h)": 2.0,
            "Calcination Atmosphere": "Air",
            "Acid Type": "HCl",
            "Acid Concentration (M)": 1.0,
            "Leaching Duration (min)": 60.0,
        },
        {
            "Calcination Temp (°C)": 650.0,
            "Calcination Time (h)": 3.0,
            "Calcination Atmosphere": "Air",
            "Acid Type": "Citric acid",
            "Acid Concentration (M)": 0.5,
            "Leaching Duration (min)": 90.0,
        },
        {
            "Calcination Temp (°C)": 800.0,
            "Calcination Time (h)": 1.5,
            "Calcination Atmosphere": "Nitrogen",
            "Acid Type": "HNO₃",
            "Acid Concentration (M)": 1.5,
            "Leaching Duration (min)": 45.0,
        },
    ]
)

ALKALINITY_EXAMPLE = pd.DataFrame(
    [
        {
            "Calcination Temp (°C)": 700.0,
            "Calcination Time (h)": 2.0,
            "Atmosphere": "Air",
            "Alkali Type": "NaOH",
            "Alkali Conc. (M)": 2.0,
            "Leach Duration (min)": 120.0,
        },
        {
            "Calcination Temp (°C)": 650.0,
            "Calcination Time (h)": 3.0,
            "Atmosphere": "Air",
            "Alkali Type": "KOH",
            "Alkali Conc. (M)": 1.5,
            "Leach Duration (min)": 90.0,
        },
        {
            "Calcination Temp (°C)": 800.0,
            "Calcination Time (h)": 1.5,
            "Atmosphere": "Nitrogen",
            "Alkali Type": "Na2CO3",
            "Alkali Conc. (M)": 1.0,
            "Leach Duration (min)": 60.0,
        },
    ]
)


# ============================================================
# STYLING
# ============================================================
def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #07111f;
            --bg-soft: rgba(255,255,255,0.055);
            --bg-softer: rgba(255,255,255,0.075);
            --text: #f6f8ff;
            --muted: #aeb8d6;
            --accent: #5eead4;
            --accent-2: #8b5cf6;
            --accent-3: #38bdf8;
            --border: rgba(255,255,255,0.13);
            --green: #22c55e;
            --amber: #f59e0b;
            --red: #ef4444;
        }

        .stApp {
            background:
                radial-gradient(circle at 10% 5%, rgba(94,234,212,0.14), transparent 26%),
                radial-gradient(circle at 85% 0%, rgba(139,92,246,0.16), transparent 30%),
                radial-gradient(circle at 50% 95%, rgba(56,189,248,0.10), transparent 30%),
                linear-gradient(180deg, #07111f 0%, #0a1530 100%);
            color: var(--text);
        }

        [data-testid="stHeader"] { background: transparent; }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(7,17,31,0.98), rgba(11,22,45,0.98));
            border-right: 1px solid var(--border);
        }

        .hero {
            padding: 1.65rem 1.6rem;
            border-radius: 28px;
            border: 1px solid var(--border);
            background:
                linear-gradient(135deg, rgba(94,234,212,0.12), rgba(139,92,246,0.12)),
                rgba(255,255,255,0.045);
            box-shadow: 0 20px 60px rgba(0,0,0,0.22);
            margin-bottom: 1rem;
        }

        .hero-kicker {
            color: var(--accent);
            font-weight: 700;
            font-size: 0.88rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }

        .hero-title {
            font-size: 2.45rem;
            line-height: 1.05;
            font-weight: 850;
            letter-spacing: -0.045em;
            margin-bottom: 0.45rem;
        }

        .hero-subtitle {
            color: var(--muted);
            font-size: 1.02rem;
            max-width: 72rem;
            line-height: 1.55;
        }

        .panel {
            border: 1px solid var(--border);
            border-radius: 24px;
            background: var(--bg-soft);
            padding: 1rem 1.05rem 0.55rem 1.05rem;
            box-shadow: 0 18px 48px rgba(0,0,0,0.16);
            backdrop-filter: blur(12px);
        }

        .metric-card {
            border: 1px solid var(--border);
            border-radius: 22px;
            background:
                linear-gradient(180deg, rgba(255,255,255,0.075), rgba(255,255,255,0.038));
            padding: 1rem;
            min-height: 126px;
            box-shadow: 0 12px 34px rgba(0,0,0,0.13);
        }

        .metric-label {
            color: var(--muted);
            font-size: 0.92rem;
            margin-bottom: 0.4rem;
        }

        .metric-value {
            font-size: 2rem;
            line-height: 1.05;
            font-weight: 850;
            letter-spacing: -0.02em;
            color: var(--text);
        }

        .metric-note {
            color: var(--muted);
            font-size: 0.84rem;
            margin-top: 0.5rem;
            line-height: 1.35;
        }

        .status-box {
            padding: 0.85rem 1rem;
            border-radius: 18px;
            border: 1px solid rgba(94,234,212,0.24);
            background: rgba(94,234,212,0.08);
            color: var(--text);
            margin: 0.75rem 0 1rem 0;
        }

        .warning-box {
            padding: 0.85rem 1rem;
            border-radius: 18px;
            border: 1px solid rgba(245,158,11,0.26);
            background: rgba(245,158,11,0.085);
            color: var(--text);
            margin: 0.75rem 0 1rem 0;
        }

        .error-box {
            padding: 0.85rem 1rem;
            border-radius: 18px;
            border: 1px solid rgba(239,68,68,0.30);
            background: rgba(239,68,68,0.095);
            color: var(--text);
            margin: 0.75rem 0 1rem 0;
        }

        .small-note {
            color: var(--muted);
            font-size: 0.9rem;
            line-height: 1.45;
        }

        .pill {
            display: inline-block;
            padding: 0.35rem 0.72rem;
            margin: 0 0.35rem 0.35rem 0;
            border-radius: 999px;
            border: 1px solid var(--border);
            background: rgba(255,255,255,0.065);
            color: var(--text);
            font-size: 0.82rem;
        }

        .footer-note {
            color: var(--muted);
            text-align: center;
            font-size: 0.84rem;
            margin-top: 1.35rem;
            padding-bottom: 1.1rem;
        }

        div[data-testid="stNumberInput"] input,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        div[data-testid="stFileUploader"],
        div[data-testid="stTextInput"] input {
            border-radius: 14px !important;
        }

        .stButton > button {
            border-radius: 14px !important;
            font-weight: 700 !important;
            min-height: 3rem;
        }

        .stDownloadButton > button {
            border-radius: 14px !important;
            font-weight: 700 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# MODEL LOADING
# ============================================================
@st.cache_resource(show_spinner=False)
def load_bundle(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner=False)
def example_csv_bytes() -> bytes:
    return EXAMPLE_ROWS.to_csv(index=False).encode("utf-8")



def validate_inputs(df: pd.DataFrame) -> list[str]:
    errors: list[str] = []

    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        errors.append(f"Missing required column(s): {', '.join(missing)}")

    if not missing:
        numeric_cols = [
            "Calcination Temp (°C)",
            "Calcination Time (h)",
            "Acid Concentration (M)",
            "Leaching Duration (min)",
        ]
        for col in numeric_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                try:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                except Exception:
                    errors.append(f"Column '{col}' must be numeric.")

        if df[numeric_cols].isna().any().any():
            bad_cols = df[numeric_cols].columns[df[numeric_cols].isna().any()].tolist()
            errors.append(
                "Some numeric values are invalid or empty in: " + ", ".join(bad_cols)
            )

        if (df["Calcination Temp (°C)"] < 0).any():
            errors.append("Calcination temperature cannot be negative.")
        if (df["Calcination Time (h)"] <= 0).any():
            errors.append("Calcination time must be greater than 0.")
        if (df["Acid Concentration (M)"] < 0).any():
            errors.append("Acid concentration cannot be negative.")
        if (df["Leaching Duration (min)"] <= 0).any():
            errors.append("Leaching duration must be greater than 0.")

    return errors



def classify_prediction(value: float) -> tuple[str, str]:
    if value >= 98:
        return "High purity", "Excellent predicted purity level."
    if value >= 95:
        return "Moderate-to-high purity", "Promising purity range with room for process optimization."
    return "Lower purity", "Consider revisiting calcination and acid leaching conditions."



def calculate_process_severity(temp_c: float, time_h: float) -> float:
    return float(temp_c * time_h)



def render_metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class='metric-card'>
            <div class='metric-label'>{label}</div>
            <div class='metric-value'>{value}</div>
            <div class='metric-note'>{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def build_single_input_df(
    temp_c: float,
    time_h: float,
    atmosphere: str,
    acid_type: str,
    acid_concentration: float,
    leaching_duration: float,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Calcination Temp (°C)": temp_c,
                "Calcination Time (h)": time_h,
                "Calcination Atmosphere": atmosphere,
                "Acid Type": acid_type,
                "Acid Concentration (M)": acid_concentration,
                "Leaching Duration (min)": leaching_duration,
            }
        ]
    )



def render_sidebar() -> str:
    st.sidebar.markdown("## Navigation")
    mode = st.sidebar.radio(
        "Choose a mode",
        options=["Single prediction", "Batch prediction"],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Required Inputs")
    for col in EXPECTED_COLUMNS:
        st.sidebar.markdown(f"- {col}")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Enter one experiment manually or upload a CSV file to score multiple experiments at once."
    )
    return mode



def render_hero() -> None:
    st.markdown(
        """
        <div class='hero'>
            <div class='hero-title'>Silica Purity Predictor</div>
            <div class='hero-subtitle'>
                Estimate final SiO₂ purity from process settings using a clean, fast, and user-friendly prediction interface.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def render_model_status(model_loaded: bool) -> None:
    left, mid, right = st.columns(3)
    with left:
        render_metric_card(
            "App Status",
            "Ready" if model_loaded else "Unavailable",
            "Prediction is available" if model_loaded else "Model file is missing",
        )
    with mid:
        render_metric_card(
            "Prediction Type",
            "Regression",
            "Returns predicted final silica purity",
        )
    with right:
        render_metric_card(
            "Inputs Required",
            str(len(EXPECTED_COLUMNS)),
            "Complete all required process fields",
        )


def single_prediction_view(model) -> None:
    st.markdown("### Single Experiment Simulation")
    st.markdown("<div class='small-note'>Enter one process configuration and generate a purity estimate instantly.</div>", unsafe_allow_html=True)

    with st.container(border=False):
        col1, col2 = st.columns(2)

        with col1:
            temp_c = st.number_input(
                "Calcination Temp (°C)",
                min_value=0.0,
                max_value=1500.0,
                value=700.0,
                step=10.0,
                help="Thermal treatment temperature applied during calcination.",
            )
            time_h = st.number_input(
                "Calcination Time (h)",
                min_value=0.1,
                max_value=48.0,
                value=2.0,
                step=0.1,
                help="Duration of calcination in hours.",
            )
            atmosphere = st.selectbox(
                "Calcination Atmosphere",
                ATMOSPHERE_OPTIONS,
                index=0,
                help="Gas or environment used during calcination.",
            )

        with col2:
            acid_type = st.selectbox(
                "Acid Type",
                ACID_TYPE_OPTIONS,
                index=0,
                help="Acid used during leaching or purification.",
            )
            acid_concentration = st.number_input(
                "Acid Concentration (M)",
                min_value=0.0,
                max_value=20.0,
                value=1.0,
                step=0.1,
                help="Acid molarity.",
            )
            leaching_duration = st.number_input(
                "Leaching Duration (min)",
                min_value=1.0,
                max_value=1440.0,
                value=60.0,
                step=5.0,
                help="Leaching time in minutes.",
            )

    severity = calculate_process_severity(temp_c, time_h)
    st.markdown(
        f"""
        <div class='warning-box'>
            <strong>Process summary:</strong> temperature × time = <strong>{severity:,.2f}</strong>.
            Use this as a quick way to compare treatment intensity across experiments.
        </div>
        """,
        unsafe_allow_html=True,
    )

    predict_clicked = st.button("Predict Silica Purity", use_container_width=True, type="primary")

    if predict_clicked:
        if model is None:
            st.error("Model file not found. Put 'best_simple_xgb.pkl' in the same folder as this app.")
            return

        input_df = build_single_input_df(
            temp_c=temp_c,
            time_h=time_h,
            atmosphere=atmosphere,
            acid_type=acid_type,
            acid_concentration=acid_concentration,
            leaching_duration=leaching_duration,
        )

        errors = validate_inputs(input_df.copy())
        if errors:
            for error in errors:
                st.error(error)
            return

        prediction = float(model.predict(input_df)[0])
        label, explanation = classify_prediction(prediction)

        c1, c2, c3 = st.columns([1.4, 1, 1])
        with c1:
            render_metric_card(
                "Predicted Final SiO₂ Purity",
                f"{prediction:.2f}%",
                label,
            )
        with c2:
            render_metric_card(
                "Acid Strategy",
                acid_type,
                f"{acid_concentration:.2f} M",
            )
        with c3:
            render_metric_card(
                "Calcination Window",
                f"{temp_c:.0f} °C",
                f"{time_h:.2f} h in {atmosphere}",
            )

        st.markdown(
            f"""
            <div class='insight-box'>
                <strong>Interpretation:</strong> {explanation}
            </div>
            """,
            unsafe_allow_html=True,
        )

        summary_df = input_df.copy()
        summary_df.insert(0, "Predicted Final SiO₂ Purity (wt%)", [round(prediction, 4)])
        st.markdown("#### Prediction Summary")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        csv_bytes = convert_df_to_csv(summary_df)
        st.download_button(
            "Download Prediction as CSV",
            data=csv_bytes,
            file_name="silica_purity_prediction.csv",
            mime="text/csv",
            use_container_width=True,
        )



def batch_prediction_view(model) -> None:
    st.markdown("### Batch Prediction Workspace")
    st.markdown(
        "<div class='small-note'>Upload a CSV file with the exact required columns to score multiple experiments at once.</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Download template / example file", expanded=True):
        st.write("Use this example structure when preparing a batch file.")
        st.dataframe(EXAMPLE_ROWS, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Example CSV",
            data=example_csv_bytes(),
            file_name="silica_purity_example_template.csv",
            mime="text/csv",
            use_container_width=False,
        )

    uploaded_file = st.file_uploader(
        "Upload input CSV",
        type=["csv"],
        accept_multiple_files=False,
        help="The CSV must contain the exact feature names used during training.",
    )

    if uploaded_file is None:
        return

    try:
        batch_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Unable to read the file. Details: {exc}")
        return

    st.markdown("#### Uploaded Preview")
    st.dataframe(batch_df.head(10), use_container_width=True, hide_index=True)

    errors = validate_inputs(batch_df.copy())
    if errors:
        for error in errors:
            st.error(error)
        return

    if model is None:
        st.error("Model file not found. Put 'best_simple_xgb.pkl' in the same folder as this app.")
        return

    score_clicked = st.button("Run Batch Prediction", use_container_width=True, type="primary")
    if not score_clicked:
        return

    preds = model.predict(batch_df[EXPECTED_COLUMNS]).astype(float)
    output_df = batch_df.copy()
    output_df.insert(0, "Predicted Final SiO₂ Purity (wt%)", np.round(preds, 4))

    mean_pred = float(np.mean(preds))
    min_pred = float(np.min(preds))
    max_pred = float(np.max(preds))

    a, b, c = st.columns(3)
    with a:
        render_metric_card("Average Predicted Purity", f"{mean_pred:.2f}%", "Mean across uploaded experiments")
    with b:
        render_metric_card("Lowest Predicted Purity", f"{min_pred:.2f}%", "Minimum within uploaded batch")
    with c:
        render_metric_card("Highest Predicted Purity", f"{max_pred:.2f}%", "Maximum within uploaded batch")

    st.markdown("#### Scored Results")
    st.dataframe(output_df, use_container_width=True, hide_index=True)

    st.markdown("#### Purity Distribution")
    hist_df = pd.DataFrame({"Predicted Final SiO₂ Purity (wt%)": preds})
    st.bar_chart(hist_df.value_counts().sort_index())

    st.download_button(
        "Download Batch Results",
        data=convert_df_to_csv(output_df),
        file_name="silica_purity_batch_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )



def render_footer() -> None:
    st.markdown(
        """
        <div class='footer-note'>
            Designed for simple, reliable silica purity estimation from process parameters.
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_css()
    mode = render_sidebar()
    render_hero()

    model = load_model(MODEL_PATH)
    render_model_status(model_loaded=model is not None)

    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    if mode == "Single prediction":
        single_prediction_view(model)
    else:
        batch_prediction_view(model)
    st.markdown("</div>", unsafe_allow_html=True)
    render_footer()


if __name__ == "__main__":
    main()
