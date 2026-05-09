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
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ============================================================
# UTILS
# ============================================================
def render_metric_card(label: str, value: str, note: str = "") -> None:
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


def get_process_config(process_type: str) -> dict:
    if process_type == "Acidity-based process":
        return {
            "path": ACIDITY_MODEL_PATH,
            "features": ACIDITY_FEATURES,
            "example": ACIDITY_EXAMPLE,
            "template_name": "acidity_silica_template.csv",
            "result_name": "acidity_silica_predictions.csv",
            "label": "Acidity",
        }
    return {
        "path": ALKALINITY_MODEL_PATH,
        "features": ALKALINITY_FEATURES,
        "example": ALKALINITY_EXAMPLE,
        "template_name": "alkalinity_silica_template.csv",
        "result_name": "alkalinity_silica_predictions.csv",
        "label": "Alkalinity",
    }


def sorted_targets(bundle: dict) -> List[str]:
    targets = list(bundle.get("models", {}).keys())
    ordered = [target for target in TARGET_DISPLAY_ORDER if target in targets]
    remaining = [target for target in targets if target not in ordered]
    return ordered + remaining


def display_target_name(target: str) -> str:
    if "Purity" in target:
        return "SiO₂ Purity"
    if "Yield" in target:
        return "Silica Yield"
    if "Particle" in target:
        return "Particle Size"
    return target


def display_unit(target: str) -> str:
    if "Purity" in target or "Yield" in target:
        return "%"
    if "Particle" in target:
        return "nm"
    return ""


def format_prediction(target: str, value: float) -> str:
    unit = display_unit(target)
    if unit:
        return f"{value:.2f} {unit}"
    return f"{value:.2f}"


def prediction_note(target: str, value: float) -> str:
    if "Purity" in target:
        if value >= 98:
            return "Excellent predicted purity"
        if value >= 92:
            return "Good predicted purity"
        if value >= 85:
            return "Moderate predicted purity"
        return "Lower predicted purity"

    if "Yield" in target:
        if value >= 80:
            return "High predicted recovery"
        if value >= 60:
            return "Moderate predicted recovery"
        return "Lower predicted recovery"

    if "Particle" in target:
        if value <= 50:
            return "Fine particle range"
        if value <= 150:
            return "Moderate particle range"
        return "Coarser particle range"

    return "Prediction generated"


def predict_all_targets(bundle: dict, input_df: pd.DataFrame) -> Dict[str, float]:
    predictions = {}
    models = bundle.get("models", {})

    for target in sorted_targets(bundle):
        model = models[target]
        pred = float(model.predict(input_df)[0])
        predictions[target] = pred

    return predictions


def validate_input_df(df: pd.DataFrame, required_features: List[str]) -> List[str]:
    errors: List[str] = []

    missing = [col for col in required_features if col not in df.columns]
    if missing:
        errors.append("Missing required column(s): " + ", ".join(missing))
        return errors

    numeric_features = [
        col for col in required_features
        if any(token in col for token in ["Temp", "Time", "Conc", "Duration"])
    ]

    for col in numeric_features:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.isna().any():
            errors.append(f"Column '{col}' contains invalid numeric values.")
        else:
            df[col] = converted

    non_negative_cols = [col for col in numeric_features if "Temp" not in col]
    for col in non_negative_cols:
        if col in df.columns and pd.to_numeric(df[col], errors="coerce").le(0).any():
            errors.append(f"Column '{col}' must be greater than 0.")

    temp_cols = [col for col in numeric_features if "Temp" in col]
    for col in temp_cols:
        if col in df.columns and pd.to_numeric(df[col], errors="coerce").lt(0).any():
            errors.append(f"Column '{col}' cannot be negative.")

    return errors


def render_hero() -> None:
    st.markdown(
        """
        <div class='hero'>
            <div class='hero-kicker'>AI-assisted silica process estimation</div>
            <div class='hero-title'>Silica Process Predictor</div>
            <div class='hero-subtitle'>
                Predict silica purity, silica yield, and particle size from process conditions.
                Choose an acidity-based or alkalinity-based process, enter your conditions, and get instant estimates.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> Tuple[str, str]:
    st.sidebar.markdown("## Controls")

    process_type = st.sidebar.radio(
        "Process type",
        options=["Acidity-based process", "Alkalinity-based process"],
        index=0,
    )

    mode = st.sidebar.radio(
        "Prediction mode",
        options=["Single prediction", "Batch prediction"],
        index=0,
    )

    config = get_process_config(process_type)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Required Inputs")
    for feature in config["features"]:
        st.sidebar.markdown(f"- {feature}")

    st.sidebar.markdown("---")
    st.sidebar.caption("Use single prediction for one experiment, or batch prediction for a CSV file.")

    return process_type, mode


def render_status(bundle: Optional[dict], process_type: str, mode: str) -> None:
    c1, c2, c3 = st.columns(3)

    with c1:
        render_metric_card(
            "Selected Process",
            "Acidity" if process_type == "Acidity-based process" else "Alkalinity",
            "Input fields update automatically",
        )

    with c2:
        render_metric_card(
            "Prediction Mode",
            "Single" if mode == "Single prediction" else "Batch",
            "Manual entry" if mode == "Single prediction" else "CSV upload",
        )

    with c3:
        available = bundle is not None and bool(bundle.get("models"))
        render_metric_card(
            "Model Status",
            "Ready" if available else "Missing",
            "Models loaded successfully" if available else "Model file was not found",
        )

    if bundle is None:
        st.markdown(
            """
            <div class='error-box'>
                <strong>Model file not found.</strong> Please place the correct model bundle in the same folder as this app.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_single_inputs(process_type: str) -> pd.DataFrame:
    st.markdown("### Enter Process Conditions")
    st.markdown(
        "<div class='small-note'>Fill in the process settings below to generate predictions.</div>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        calc_temp = st.number_input(
            "Calcination Temp (°C)",
            min_value=0.0,
            max_value=1500.0,
            value=700.0,
            step=10.0,
        )
        calc_time = st.number_input(
            "Calcination Time (h)",
            min_value=0.1,
            max_value=48.0,
            value=2.0,
            step=0.1,
        )

        if process_type == "Acidity-based process":
            atmosphere_label = "Calcination Atmosphere"
        else:
            atmosphere_label = "Atmosphere"

        atmosphere = st.selectbox(
            atmosphere_label,
            options=ATMOSPHERE_OPTIONS,
            index=0,
        )

    with col2:
        if process_type == "Acidity-based process":
            reagent_type = st.selectbox("Acid Type", options=ACID_TYPE_OPTIONS, index=0)
            concentration = st.number_input(
                "Acid Concentration (M)",
                min_value=0.0,
                max_value=20.0,
                value=1.0,
                step=0.1,
            )
            duration = st.number_input(
                "Leaching Duration (min)",
                min_value=1.0,
                max_value=1440.0,
                value=60.0,
                step=5.0,
            )

            return pd.DataFrame(
                [
                    {
                        "Calcination Temp (°C)": calc_temp,
                        "Calcination Time (h)": calc_time,
                        "Calcination Atmosphere": atmosphere,
                        "Acid Type": reagent_type,
                        "Acid Concentration (M)": concentration,
                        "Leaching Duration (min)": duration,
                    }
                ]
            )

        reagent_type = st.selectbox("Alkali Type", options=ALKALI_TYPE_OPTIONS, index=0)
        concentration = st.number_input(
            "Alkali Conc. (M)",
            min_value=0.0,
            max_value=20.0,
            value=2.0,
            step=0.1,
        )
        duration = st.number_input(
            "Leach Duration (min)",
            min_value=1.0,
            max_value=1440.0,
            value=120.0,
            step=5.0,
        )

        return pd.DataFrame(
            [
                {
                    "Calcination Temp (°C)": calc_temp,
                    "Calcination Time (h)": calc_time,
                    "Atmosphere": atmosphere,
                    "Alkali Type": reagent_type,
                    "Alkali Conc. (M)": concentration,
                    "Leach Duration (min)": duration,
                }
            ]
        )


def render_predictions(predictions: Dict[str, float]) -> None:
    st.markdown("### Prediction Results")

    ordered_items = list(predictions.items())
    cols = st.columns(len(ordered_items)) if ordered_items else []

    for col, (target, value) in zip(cols, ordered_items):
        with col:
            render_metric_card(
                display_target_name(target),
                format_prediction(target, value),
                prediction_note(target, value),
            )

    results_df = pd.DataFrame(
        [
            {
                display_target_name(target): format_prediction(target, value)
                for target, value in predictions.items()
            }
        ]
    )

    st.markdown("#### Summary")
    st.dataframe(results_df, use_container_width=True, hide_index=True)


def single_prediction_view(bundle: Optional[dict], process_type: str, config: dict) -> None:
    input_df = render_single_inputs(process_type)

    st.markdown(
        f"""
        <div class='status-box'>
            <strong>Process summary:</strong> calcination intensity = <strong>{input_df.iloc[0]['Calcination Temp (°C)'] * input_df.iloc[0]['Calcination Time (h)']:,.2f}</strong> °C·h.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Generate Predictions", use_container_width=True, type="primary"):
        if bundle is None:
            st.error(f"Could not find model file: {config['path'].name}")
            return

        errors = validate_input_df(input_df.copy(), config["features"])
        if errors:
            for error in errors:
                st.error(error)
            return

        try:
            predictions = predict_all_targets(bundle, input_df[config["features"]])
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        render_predictions(predictions)

        output_df = input_df.copy()
        for target, value in predictions.items():
            output_df[target] = round(value, 4)

        st.download_button(
            "Download Result CSV",
            data=df_to_csv_bytes(output_df),
            file_name=config["result_name"],
            mime="text/csv",
            use_container_width=True,
        )


def batch_prediction_view(bundle: Optional[dict], config: dict) -> None:
    st.markdown("### Batch Prediction")
    st.markdown(
        "<div class='small-note'>Upload a CSV file using the required column names. You can download the template below.</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Download CSV Template", expanded=True):
        st.dataframe(config["example"], use_container_width=True, hide_index=True)
        st.download_button(
            "Download Template",
            data=df_to_csv_bytes(config["example"]),
            file_name=config["template_name"],
            mime="text/csv",
        )

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is None:
        return

    try:
        input_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read uploaded file: {exc}")
        return

    st.markdown("#### Uploaded Data Preview")
    st.dataframe(input_df.head(10), use_container_width=True, hide_index=True)

    errors = validate_input_df(input_df.copy(), config["features"])
    if errors:
        for error in errors:
            st.error(error)
        return

    if bundle is None:
        st.error(f"Could not find model file: {config['path'].name}")
        return

    if st.button("Run Batch Prediction", use_container_width=True, type="primary"):
        output_df = input_df.copy()

        try:
            for target in sorted_targets(bundle):
                model = bundle["models"][target]
                output_df[target] = model.predict(input_df[config["features"]])
        except Exception as exc:
            st.error(f"Batch prediction failed: {exc}")
            return

        st.markdown("### Batch Results")

        numeric_targets = sorted_targets(bundle)
        cols = st.columns(len(numeric_targets)) if numeric_targets else []

        for col, target in zip(cols, numeric_targets):
            with col:
                avg_value = float(output_df[target].mean())
                render_metric_card(
                    f"Avg. {display_target_name(target)}",
                    format_prediction(target, avg_value),
                    "Batch average",
                )

        st.dataframe(output_df, use_container_width=True, hide_index=True)

        chart_targets = [target for target in numeric_targets if target in output_df.columns]
        if chart_targets:
            st.markdown("#### Prediction Trends")
            st.line_chart(output_df[chart_targets])

        st.download_button(
            "Download Predictions CSV",
            data=df_to_csv_bytes(output_df),
            file_name=config["result_name"],
            mime="text/csv",
            use_container_width=True,
        )


def render_footer() -> None:
    st.markdown(
        """
        <div class='footer-note'>
            Silica Process Predictor — fast estimates for process-driven decision support.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# MAIN APP
# ============================================================
def main() -> None:
    inject_css()
    process_type, mode = render_sidebar()
    config = get_process_config(process_type)

    render_hero()

    bundle = load_bundle(config["path"])
    render_status(bundle, process_type, mode)

    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    if mode == "Single prediction":
        single_prediction_view(bundle, process_type, config)
    else:
        batch_prediction_view(bundle, config)
    st.markdown("</div>", unsafe_allow_html=True)

    render_footer()


if __name__ == "__main__":
    main()
