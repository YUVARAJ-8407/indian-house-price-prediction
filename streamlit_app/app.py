"""Streamlit frontend for the Indian House Price Prediction System."""

import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

# Ensure project root is importable when launched via `streamlit run streamlit_app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    CITY_LOCATIONS,
    DATASET_SOURCE_DESCRIPTION,
    DEFAULT_API_URL,
    FEATURE_COLUMNS,
    FURNISHING_OPTIONS,
    MAX_AREA_SQFT,
    MAX_FLOOR,
    MAX_PROPERTY_AGE,
    MIN_AREA_SQFT,
    MIN_FLOOR,
    MIN_PROPERTY_AGE,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PARKING_OPTIONS,
    RAW_DATA_PATH,
    SUPPORTED_CITIES,
)

API_BASE_URL = os.getenv("HOUSE_PRICE_API_URL", DEFAULT_API_URL).rstrip("/")

st.set_page_config(
    page_title="Indian House Price Prediction",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Minimal real-estate-inspired styling (no emojis anywhere in the interface)
# Explicit light-surface and dark-text rules prevent invisible labels when Streamlit defaults to dark theme.
st.markdown(
    """
    <style>
        :root {
            --text-color: #1F2933;
            --background-color: #F7F8FA;
            --secondary-background-color: #FFFFFF;
        }
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background-color: #F7F8FA !important;
            color: #1F2933 !important;
        }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] strong {
            color: #1F2933;
        }
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] code {
            color: inherit !important;
        }
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label {
            color: #1E293B !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
        }
        [data-testid="stCaptionContainer"] p {
            color: #52606D !important;
        }
        [data-testid="stTooltipIcon"] svg {
            color: #52606D !important;
            fill: #52606D !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border-color: #DCE3EA !important;
            border-radius: 8px !important;
        }
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"] {
            background-color: #FFFFFF !important;
            color: #1F2933 !important;
            border-color: #CBD5E1 !important;
        }
        [data-baseweb="select"] span,
        [data-baseweb="select"] input,
        [data-baseweb="input"] input {
            color: #1F2933 !important;
            -webkit-text-fill-color: #1F2933 !important;
        }
        [data-baseweb="select"] svg {
            fill: #334155 !important;
        }
        [data-testid="stNumberInputStepDown"],
        [data-testid="stNumberInputStepUp"] {
            background-color: #F1F5F9 !important;
            color: #1E293B !important;
            border-color: #CBD5E1 !important;
        }
        [data-baseweb="popover"],
        [data-baseweb="menu"],
        [role="listbox"] {
            background-color: #FFFFFF !important;
            color: #1F2933 !important;
        }
        [role="option"] {
            background-color: #FFFFFF !important;
            color: #1F2933 !important;
        }
        [role="option"]:hover,
        [aria-selected="true"] {
            background-color: #E2E8F0 !important;
            color: #0F172A !important;
        }
        button[kind="primary"],
        [data-testid="stBaseButton-primary"] {
            background-color: #1E3A5F !important;
            color: #FFFFFF !important;
            border: 1px solid #1E3A5F !important;
            font-weight: 600 !important;
        }
        button[kind="primary"] *,
        [data-testid="stBaseButton-primary"] *,
        [data-testid="stBaseButton-primary"] p,
        [data-testid="stBaseButton-primary"] span {
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
        }
        button[kind="primary"]:hover,
        [data-testid="stBaseButton-primary"]:hover {
            background-color: #162C49 !important;
            border-color: #162C49 !important;
        }
        [data-testid="stMetricLabel"] p {
            color: #52606D !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetricValue"] div {
            color: #1E3A5F !important;
        }
        .main-header {
            padding: 1.25rem 1.5rem;
            background-color: #FFFFFF;
            border: 1px solid #DCE3EA;
            border-left: 5px solid #1E3A5F;
            border-radius: 6px;
            margin-bottom: 1.25rem;
        }
        .main-header h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2rem;
            font-weight: 700;
            color: #1E3A5F;
            letter-spacing: -0.02em;
        }
        .main-header p {
            margin: 0;
            font-size: 1rem;
            color: #52606D;
        }
        .section-heading {
            font-size: 1.2rem;
            font-weight: 600;
            color: #1E3A5F;
            border-bottom: 2px solid #DCE3EA;
            padding-bottom: 0.4rem;
            margin: 1.25rem 0 0.9rem 0;
        }
        .price-banner {
            background-color: #FFFFFF;
            border: 1px solid #C9D6E2;
            border-top: 4px solid #2E7D6B;
            border-radius: 6px;
            padding: 1.4rem 1.5rem;
            margin: 0.75rem 0 1rem 0;
        }
        .price-label {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #52606D;
            font-weight: 600;
            margin-bottom: 0.3rem;
        }
        .price-value {
            font-size: 2.3rem;
            font-weight: 700;
            color: #1E3A5F;
            margin-bottom: 0.5rem;
        }
        .disclaimer-box {
            background-color: #F0F4F8;
            border-left: 3px solid #4A7C9B;
            padding: 0.75rem 1rem;
            border-radius: 4px;
            font-size: 0.9rem;
            color: #3E4C59;
            margin-top: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_inr_display(amount: float) -> str:
    """Format INR currency with Indian comma grouping for display metrics."""
    rounded = int(round(float(amount)))
    sign = "-" if rounded < 0 else ""
    digits = str(abs(rounded))
    if len(digits) <= 3:
        return f"{sign}INR {digits}"
    last_three = digits[-3:]
    rest = digits[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return f"{sign}\u20b9{','.join(reversed(groups))},{last_three}"


@st.cache_data(ttl=120)
def fetch_dataset_for_insights() -> pd.DataFrame | None:
    """Load dataset for visual insights without embedding prediction logic."""
    if not RAW_DATA_PATH.exists():
        return None
    try:
        df = pd.read_csv(RAW_DATA_PATH)
        df = df.drop_duplicates().dropna(subset=["City", "Price", "Property_Area"])
        return df
    except Exception:
        return None


def _get_http_session() -> requests.Session:
    """Create an HTTP session that bypasses proxy env vars for local API calls."""
    session = requests.Session()
    if API_BASE_URL.startswith(("http://127.0.0.1", "http://localhost")):
        session.trust_env = False
    return session


@st.cache_resource
def ensure_cloud_backend_running() -> subprocess.Popen | None:
    """In single-container cloud hosts (Streamlit Cloud), prepare artifacts and start FastAPI."""
    is_cloud_env = Path("/mount/src").exists() or os.getenv("AUTO_START_BACKEND") == "1"
    is_local_api = API_BASE_URL.startswith(("http://127.0.0.1", "http://localhost"))
    if not (is_cloud_env and is_local_api):
        return None

    # Build dataset and trained model if excluded from git clone
    if not (RAW_DATA_PATH.exists() and MODEL_PATH.exists() and MODEL_METADATA_PATH.exists()):
        from src.train_model import train_and_evaluate_models

        train_and_evaluate_models()

    # Check if FastAPI is already up
    try:
        with _get_http_session() as session:
            if session.get(f"{API_BASE_URL}/health", timeout=1).status_code == 200:
                return None
    except requests.exceptions.RequestException:
        pass

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    for _ in range(40):
        try:
            with _get_http_session() as session:
                if session.get(f"{API_BASE_URL}/health", timeout=1).status_code == 200:
                    break
        except requests.exceptions.RequestException:
            time.sleep(0.5)

    return proc


def fetch_model_info() -> tuple[dict[str, Any] | None, str | None]:
    """Query FastAPI /model-info endpoint safely."""
    try:
        with _get_http_session() as session:
            response = session.get(f"{API_BASE_URL}/model-info", timeout=5)
        if response.status_code == 200:
            return response.json(), None
        if response.status_code == 503:
            return None, "The prediction model is not ready on the backend server. Please ensure the model has been trained."
        return None, "Unable to retrieve model metadata from the backend service."
    except requests.exceptions.ConnectionError:
        return None, (
            "Backend API is unreachable. Start FastAPI with "
            "`uvicorn api.main:app --reload` and refresh this page."
        )
    except requests.exceptions.Timeout:
        return None, "The backend server took too long to respond while loading model details."
    except requests.exceptions.RequestException:
        return None, "An unexpected communication error occurred while contacting the backend API."


def request_prediction(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Send property inputs to FastAPI /predict endpoint."""
    try:
        with _get_http_session() as session:
            response = session.post(f"{API_BASE_URL}/predict", json=payload, timeout=10)
        if response.status_code == 200:
            return response.json(), None
        if response.status_code == 422:
            data = response.json()
            details = data.get("detail", "Submitted property values failed validation.")
            if isinstance(details, list) and details:
                first_msg = details[0].get("msg", "Invalid input value.")
                return None, f"Input validation error: {first_msg}"
            return None, f"Input validation error: {details}"
        if response.status_code == 503:
            return None, "The ML model is currently unavailable on the API server. Train the model and restart the API."
        return None, "Prediction service returned an error. Please verify your inputs and try again."
    except requests.exceptions.ConnectionError:
        return None, (
            "Cannot connect to the prediction API server. Please ensure FastAPI is running at "
            f"{API_BASE_URL}."
        )
    except requests.exceptions.Timeout:
        return None, "The prediction request timed out. Please try again."
    except requests.exceptions.RequestException:
        return None, "Failed to communicate with the prediction service."


def render_header() -> None:
    """Render the page title and subtitle."""
    st.markdown(
        """
        <div class="main-header">
            <h1>Indian House Price Prediction</h1>
            <p>Estimate residential property prices across major Indian cities using Machine Learning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_property_inputs() -> tuple[dict[str, Any], bool]:
    """Render Section A: Property Details and return input payload + submit flag."""
    st.markdown('<div class="section-heading">Property Details</div>', unsafe_allow_html=True)
    st.caption(
        "Specify the location, size (in square feet), room configuration, age, floor level, "
        "furnishing, and parking availability below, then click Predict House Price."
    )

    with st.container(border=True):
        col1, col2 = st.columns(2, gap="large")

        with col1:
            city = st.selectbox(
                "City",
                options=SUPPORTED_CITIES,
                index=0,
                help="Select the metropolitan city where the property is located.",
            )
            locations = CITY_LOCATIONS.get(city, [])
            location = st.selectbox(
                "Location (Locality)",
                options=locations,
                index=0,
                help="Representative locality within the selected city.",
            )
            property_area = st.number_input(
                "Property Area (Square Feet)",
                min_value=float(MIN_AREA_SQFT),
                max_value=float(MAX_AREA_SQFT),
                value=1350.0,
                step=50.0,
                help="Total built-up or super built-up area in sq. ft. (200 to 20,000).",
            )
            bhk = st.selectbox(
                "BHK (Bedrooms)",
                options=[1, 2, 3, 4, 5, 6],
                index=2,
                help="Number of bedrooms, hall, and kitchen configuration (1 to 6 BHK).",
            )
            bathrooms = st.selectbox(
                "Bathrooms",
                options=[1, 2, 3, 4, 5, 6],
                index=1,
                help="Total number of bathrooms (1 to 6).",
            )

        with col2:
            balcony = st.selectbox(
                "Balconies",
                options=[0, 1, 2, 3, 4],
                index=2,
                help="Number of balconies attached to the unit (0 to 4).",
            )
            property_age = st.number_input(
                "Property Age (Years)",
                min_value=int(MIN_PROPERTY_AGE),
                max_value=int(MAX_PROPERTY_AGE),
                value=4,
                step=1,
                help="Age of the building in years (0 for newly constructed).",
            )
            floor = st.number_input(
                "Floor Number (0 = Ground)",
                min_value=int(MIN_FLOOR),
                max_value=int(MAX_FLOOR),
                value=5,
                step=1,
                help="Floor level of the apartment unit (0 for ground floor).",
            )
            furnishing_status = st.selectbox(
                "Furnishing Status",
                options=FURNISHING_OPTIONS,
                index=1,
                help="Select Unfurnished, Semi-Furnished, or Fully-Furnished.",
            )
            parking = st.selectbox(
                "Parking Availability",
                options=PARKING_OPTIONS,
                index=0,
                help="Select Yes if dedicated parking is included, or No otherwise.",
            )

        st.write("")
        predict_clicked = st.button(
            "Predict House Price",
            type="primary",
            use_container_width=True,
        )

    payload = {
        "City": city,
        "Location": location,
        "Property_Area": float(property_area),
        "BHK": int(bhk),
        "Bathrooms": int(bathrooms),
        "Balcony": int(balcony),
        "Property_Age": float(property_age),
        "Floor": int(floor),
        "Furnishing_Status": furnishing_status,
        "Parking": parking,
    }
    return payload, predict_clicked


def render_prediction_section(payload: dict[str, Any], predict_clicked: bool) -> None:
    """Render Section B: Prediction results."""
    st.markdown('<div class="section-heading">Estimated Valuation</div>', unsafe_allow_html=True)

    if predict_clicked:
        if payload["Property_Area"] <= 0:
            st.error("Property Area must be greater than zero.")
            return

        with st.spinner("Calculating estimated property price..."):
            result, error_msg = request_prediction(payload)

        if error_msg:
            st.error(error_msg)
            return

        if result:
            st.session_state["last_prediction"] = result
            st.session_state["last_payload"] = payload

    last_result = st.session_state.get("last_prediction")
    last_payload = st.session_state.get("last_payload")

    if not last_result or not last_payload:
        st.info("Enter property details above and click 'Predict House Price' to view an estimate.")
        return

    formatted_price = last_result.get("formatted_price", "")
    st.markdown(
        f"""
        <div class="price-banner">
            <div class="price-label">Estimated Property Price</div>
            <div class="price-value">{formatted_price}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("City & Location", f"{last_payload['City']} - {last_payload['Location']}")
    m2.metric("Property Area", f"{int(last_payload['Property_Area']):,} sq. ft.")
    m3.metric("Configuration", f"{last_payload['BHK']} BHK")

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Model Note:</strong> This prediction is a machine learning estimate derived from
            synthetic residential pricing patterns for educational and planning exploration. It is not
            an official real estate appraisal or market valuation.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_visual_insights(model_info: dict[str, Any] | None) -> None:
    """Render Section C: Matplotlib market and model performance visualizations."""
    st.markdown('<div class="section-heading">Visual Insights</div>', unsafe_allow_html=True)

    df = fetch_dataset_for_insights()
    if df is None or df.empty:
        st.warning("Dataset file is not available yet for visual insights.")
        return

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        fig1, ax1 = plt.subplots(figsize=(6.4, 4.2))
        city_avg = (df.groupby("City")["Price"].mean() / 1e5).sort_values(ascending=True)
        bars = ax1.barh(city_avg.index, city_avg.values, color="#1E3A5F", height=0.62)
        ax1.set_title("Average Property Price by City", fontsize=11, fontweight="bold", color="#1F2933")
        ax1.set_xlabel("Average Price (Lakhs INR)")
        ax1.grid(axis="x", linestyle="--", alpha=0.4)
        for bar in bars:
            w = bar.get_width()
            ax1.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f} L", va="center", fontsize=8.5)
        ax1.set_xlim(0, city_avg.max() * 1.18)
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col_right:
        fig2, ax2 = plt.subplots(figsize=(6.4, 4.2))
        prices_lakhs = df["Price"] / 1e5
        ax2.hist(prices_lakhs, bins=32, color="#2E7D6B", edgecolor="#FFFFFF", alpha=0.9)
        ax2.set_title("Distribution of Property Prices", fontsize=11, fontweight="bold", color="#1F2933")
        ax2.set_xlabel("Price (Lakhs INR)")
        ax2.set_ylabel("Number of Properties")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    if model_info and model_info.get("model_comparison"):
        comp_df = pd.DataFrame(model_info["model_comparison"])
        fig3, axes = plt.subplots(1, 2, figsize=(12, 4))

        models = comp_df["Model"].tolist()
        rmse_lakhs = (comp_df["Test_RMSE"] / 1e5).tolist()
        r2_scores = comp_df["Test_R2"].tolist()

        b1 = axes[0].bar(models, rmse_lakhs, color=["#1E3A5F", "#2E7D6B", "#C67D30"][: len(models)], width=0.5)
        axes[0].set_title("Model Test RMSE Comparison (Lower is Better)", fontsize=10.5, fontweight="bold")
        axes[0].set_ylabel("RMSE (Lakhs INR)")
        axes[0].tick_params(axis="x", rotation=10)
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)
        for bar in b1:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

        b2 = axes[1].bar(models, r2_scores, color=["#1E3A5F", "#2E7D6B", "#C67D30"][: len(models)], width=0.5)
        axes[1].set_title("Model Test R2 Score Comparison (Higher is Better)", fontsize=10.5, fontweight="bold")
        axes[1].set_ylabel("R2 Score")
        axes[1].set_ylim(0, 1.08)
        axes[1].tick_params(axis="x", rotation=10)
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)
        for bar in b2:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5)

        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)


def render_about_model(model_info: dict[str, Any] | None, info_error: str | None) -> None:
    """Render Section D: About the Model."""
    st.markdown('<div class="section-heading">About the Model</div>', unsafe_allow_html=True)

    if info_error or not model_info:
        st.warning(info_error or "Model metadata is currently unavailable.")
        return

    metrics = model_info.get("metrics", {})
    dataset_info = model_info.get("dataset_info", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Algorithm", model_info.get("best_model_name", "N/A"))
    c2.metric("Test R2 Score", f"{metrics.get('R2', 0):.4f}")
    c3.metric("Test MAE", format_inr_display(metrics.get("MAE", 0)))
    c4.metric("Test RMSE", format_inr_display(metrics.get("RMSE", 0)))

    st.write("")
    info_col1, info_col2 = st.columns(2, gap="large")

    with info_col1:
        st.markdown("**Dataset Overview**")
        st.write(f"- Total Raw Records: {dataset_info.get('raw_rows', 'N/A')}")
        st.write(f"- Cleaned Records: {dataset_info.get('cleaned_rows', 'N/A')}")
        st.write(f"- Training / Testing Split: {dataset_info.get('train_rows', 'N/A')} / {dataset_info.get('test_rows', 'N/A')}")
        dataset_type = "Synthetic Dataset" if dataset_info.get("is_synthetic", True) else "Real-World Dataset"
        st.write(f"- Dataset Type: {dataset_type}")
        st.write(f"- Source: {dataset_info.get('source_description', DATASET_SOURCE_DESCRIPTION)}")

    with info_col2:
        st.markdown("**Features Used for Prediction**")
        features = dataset_info.get("features", FEATURE_COLUMNS)
        st.write(", ".join(features))
        st.markdown("**Model Selection Criterion**")
        st.write(model_info.get("selection_criterion", "Highest Test R2 Score"))

    if model_info.get("model_comparison"):
        st.markdown("**Algorithm Benchmark Summary**")
        comp_df = pd.DataFrame(model_info["model_comparison"])
        display_cols = [
            col
            for col in ["Model", "CV_R2_Mean", "Test_MAE", "Test_RMSE", "Test_R2"]
            if col in comp_df.columns
        ]
        st.dataframe(comp_df[display_cols], use_container_width=True, hide_index=True)


def main() -> None:
    """Main Streamlit page layout."""
    ensure_cloud_backend_running()
    render_header()
    model_info, info_error = fetch_model_info()
    payload, predict_clicked = render_property_inputs()
    render_prediction_section(payload, predict_clicked)
    render_visual_insights(model_info)
    render_about_model(model_info, info_error)


if __name__ == "__main__":
    main()
