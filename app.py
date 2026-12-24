"""
AI-Powered Telecom Customer Churn Analytics Platform
=====================================================
Single-page executive BI dashboard. Everything — data loading,
cleaning, model training, KPIs, charts, insights, AI analyst, and
report export — lives in this one file.

Run:
    streamlit run app.py

Setup:
    1. pip install -r requirements.txt
    2. Place your CSV at data/telecom_churn.csv (already included)
    3. Copy .env.example to .env and add GEMINI_API_KEY (optional —
       only needed for the AI Business Analyst section)
"""

import os
import io
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import pandas.api.types as ptypes
import streamlit as st
import plotly.express as px

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from dotenv import load_dotenv

load_dotenv()

# ==================================================================
# PAGE CONFIG — must be the first Streamlit call
# ==================================================================

st.set_page_config(
    page_title="Telecom Churn Analytics",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==================================================================
# GLOBAL STYLING
# ==================================================================

st.markdown(
    """
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }

        h1, h2, h3, h4 {
            font-weight: 600;
            color: #1E293B;
        }

        .subtitle-text {
            color: #64748B;
            font-size: 0.95rem;
            margin-top: -0.5rem;
        }

        .meta-row {
            color: #94A3B8;
            font-size: 0.85rem;
            margin-top: 0.25rem;
        }

        .section-divider {
            margin-top: 2.5rem;
            margin-bottom: 1.5rem;
            border-top: 1px solid #E2E8F0;
        }

        .filter-result {
            color: #475569;
            font-size: 0.85rem;
            margin-top: 0.75rem;
        }

        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.9rem;
        }
        .kpi-label {
            color: #64748B;
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-value {
            color: #1E293B;
            font-size: 1.55rem;
            font-weight: 700;
            margin-top: 0.3rem;
        }

        .insight-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 3px solid #2563EB;
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            margin-bottom: 0.7rem;
            color: #334155;
            font-size: 0.92rem;
            line-height: 1.5;
        }

        .ai-answer {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.1rem 1.3rem;
            color: #1E293B;
            font-size: 0.95rem;
            line-height: 1.6;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==================================================================
# CONFIG
# ==================================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "telecom_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"

# Map raw column names -> standardized internal names.
# Edit this if your CSV's headers differ from the standard Telco schema.
COLUMN_MAP = {
    "customerID": "customer_id",
    "gender": "gender",
    "SeniorCitizen": "senior_citizen",
    "Partner": "partner",
    "Dependents": "dependents",
    "tenure": "tenure",
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "Contract": "contract",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "Churn": "churn",
}

REQUIRED_COLUMNS = [
    "customer_id", "gender", "senior_citizen", "tenure", "contract",
    "internet_service", "payment_method", "monthly_charges",
    "total_charges", "churn",
]

# Features used to train the Random Forest churn model
FEATURE_COLS = [
    "gender", "senior_citizen_flag", "partner", "dependents", "tenure",
    "phone_service", "multiple_lines", "internet_service", "online_security",
    "online_backup", "device_protection", "tech_support", "streaming_tv",
    "streaming_movies", "contract", "paperless_billing", "payment_method",
    "monthly_charges", "total_charges",
]

# Friendly display names for the feature importance chart
FEATURE_LABELS = {
    "gender": "Gender",
    "senior_citizen_flag": "Senior Citizen",
    "partner": "Has Partner",
    "dependents": "Has Dependents",
    "tenure": "Tenure",
    "phone_service": "Phone Service",
    "multiple_lines": "Multiple Lines",
    "internet_service": "Internet Service",
    "online_security": "Online Security",
    "online_backup": "Online Backup",
    "device_protection": "Device Protection",
    "tech_support": "Tech Support",
    "streaming_tv": "Streaming TV",
    "streaming_movies": "Streaming Movies",
    "contract": "Contract Type",
    "paperless_billing": "Paperless Billing",
    "payment_method": "Payment Method",
    "monthly_charges": "Monthly Charges",
    "total_charges": "Total Charges",
}

CHURN_RISK_THRESHOLD = 0.5

SYSTEM_PROMPT = """You are a Telecom Business Analyst.

Answer only using the provided dashboard metrics, business insights and filtered dataset statistics.
Never invent numbers.
If the requested information is unavailable, clearly state that it cannot be determined from the provided data.
Always explain findings in business language suitable for executives.
Support every conclusion using the supplied metrics.
Never answer unrelated general knowledge questions.
Keep answers concise, practical and actionable."""


class DataLoadError(Exception):
    """Raised when the dataset is missing or malformed."""


# ==================================================================
# FORMATTING HELPERS
# ==================================================================

def format_currency(value: float) -> str:
    if value is None or pd.isna(value):
        return "$0"
    abs_val = abs(value)
    if abs_val >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if abs_val >= 1_000:
        return f"${value / 1_000:.1f}K"
    return f"${value:,.0f}"


def format_percent(value: float, decimals: int = 1) -> str:
    if value is None or pd.isna(value):
        return "0%"
    return f"{value:.{decimals}f}%"


def format_number(value: float) -> str:
    if value is None or pd.isna(value):
        return "0"
    return f"{value:,.0f}"


def kpi_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ==================================================================
# DATA LOADING + CLEANING (cached)
# ==================================================================

@st.cache_data(show_spinner="Loading and cleaning dataset...")
def get_clean_data(path: str = str(DATA_PATH)) -> pd.DataFrame:
    """Full pipeline: load -> standardize -> clean -> fix types -> engineer features."""
    path_obj = Path(path)
    if not path_obj.exists():
        raise DataLoadError(
            f"Dataset not found at '{path_obj}'. Place your Telecom Customer "
            f"Churn CSV at this path."
        )
    try:
        df = pd.read_csv(path_obj)
    except Exception as exc:  # noqa: BLE001
        raise DataLoadError(f"Failed to read CSV: {exc}") from exc

    if df.empty:
        raise DataLoadError("The dataset file is empty.")

    # --- standardize columns ---
    df = df.rename(columns=COLUMN_MAP)
    df.columns = [
        c if c in COLUMN_MAP.values() else c.strip().replace(" ", "_")
        for c in df.columns
    ]

    # --- handle missing values ---
    if "total_charges" in df.columns:
        df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
        if "monthly_charges" in df.columns:
            df["total_charges"] = df["total_charges"].fillna(df["monthly_charges"])
        df["total_charges"] = df["total_charges"].fillna(df["total_charges"].median())

    if "monthly_charges" in df.columns:
        df["monthly_charges"] = pd.to_numeric(df["monthly_charges"], errors="coerce")
        df["monthly_charges"] = df["monthly_charges"].fillna(df["monthly_charges"].median())

    if "tenure" in df.columns:
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
        df["tenure"] = df["tenure"].fillna(0).astype(int)

    categorical_cols = df.select_dtypes(include="object").columns
    for col in categorical_cols:
        df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)
        df[col] = df[col].fillna("Unknown")

    if "churn" in df.columns:
        df = df[df["churn"].notna()]
        df = df[df["churn"].astype(str).str.strip() != ""]

    # --- fix data types ---
    if "senior_citizen" in df.columns:
        if ptypes.is_numeric_dtype(df["senior_citizen"]):
            df["senior_citizen_flag"] = df["senior_citizen"].astype(int)
            df["senior_citizen"] = df["senior_citizen"].map({0: "No", 1: "Yes"})
        else:
            df["senior_citizen_flag"] = (
                df["senior_citizen"].astype(str).str.strip().str.lower() == "yes"
            ).astype(int)

    if "churn" in df.columns:
        df["churn"] = df["churn"].astype(str).str.strip().str.title()
        df["churn_flag"] = (df["churn"] == "Yes").astype(int)

    for col in ("gender", "contract", "internet_service", "payment_method",
                "partner", "dependents", "phone_service", "paperless_billing",
                "multiple_lines", "online_security", "online_backup",
                "device_protection", "tech_support", "streaming_tv",
                "streaming_movies"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # --- calculated columns ---
    if "tenure" in df.columns:
        bins = [-1, 12, 24, 48, 60, np.inf]
        labels = ["0-12 mo", "13-24 mo", "25-48 mo", "49-60 mo", "60+ mo"]
        df["tenure_range"] = pd.cut(df["tenure"], bins=bins, labels=labels)

    if {"monthly_charges", "tenure"}.issubset(df.columns):
        df["avg_revenue_per_month"] = np.where(
            df["tenure"] > 0, df["total_charges"] / df["tenure"], df["monthly_charges"]
        )

    if {"contract", "internet_service"}.issubset(df.columns):
        df["segment"] = df["contract"].astype(str) + " | " + df["internet_service"].astype(str)

    # --- validate ---
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataLoadError(
            f"Dataset is missing required columns after mapping: {missing}. "
            f"Update COLUMN_MAP in app.py to match your file."
        )

    return df.reset_index(drop=True)


def dataset_last_refreshed(path: str = str(DATA_PATH)) -> str:
    path_obj = Path(path)
    if not path_obj.exists():
        return "N/A"
    ts = os.path.getmtime(path_obj)
    return pd.to_datetime(ts, unit="s").strftime("%d %b %Y, %I:%M %p")


# ==================================================================
# RANDOM FOREST CHURN MODEL (cached)
# ==================================================================

@st.cache_resource(show_spinner="Training churn prediction model...")
def train_model(df: pd.DataFrame):
    """Train a Random Forest on the FULL dataset (not the filtered view,
    so model quality doesn't degrade as filters narrow the data), save it
    with Joblib, and return the model + label encoders + feature importances."""
    X = df[FEATURE_COLS].copy()
    encoders = {}
    for col in X.columns:
        if not ptypes.is_numeric_dtype(X[col]):
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le

    y = df["churn_flag"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "encoders": encoders, "feature_cols": FEATURE_COLS},
        MODEL_PATH,
    )

    importances = pd.Series(
        model.feature_importances_, index=FEATURE_COLS
    ).sort_values(ascending=False)

    return model, encoders, importances, accuracy


def predict_churn_risk(df_subset: pd.DataFrame, model, encoders: dict) -> pd.DataFrame:
    """Score a (filtered) dataframe with the trained model, returning a copy
    with a churn_probability column added."""
    if df_subset.empty:
        out = df_subset.copy()
        out["churn_probability"] = pd.Series(dtype=float)
        return out

    X = df_subset[FEATURE_COLS].copy()
    for col, le in encoders.items():
        known = set(le.classes_)
        X[col] = X[col].astype(str).apply(lambda v: v if v in known else le.classes_[0])
        X[col] = le.transform(X[col])

    proba = model.predict_proba(X)[:, 1]
    out = df_subset.copy()
    out["churn_probability"] = proba
    return out


# ==================================================================
# BUSINESS INSIGHTS (rule-based, NO AI)
# ==================================================================

def generate_insights(df_f: pd.DataFrame) -> list[str]:
    """Compute 5 business insights purely from the filtered dataframe."""
    if df_f.empty:
        return []

    insights = []

    seg = (
        df_f.groupby("segment")
        .agg(customers=("churn_flag", "size"),
             churn_rate=("churn_flag", "mean"),
             revenue=("total_charges", "sum"))
        .reset_index()
    )
    seg["revenue_per_customer"] = seg["revenue"] / seg["customers"]
    seg["at_risk_revenue"] = seg["revenue"] * seg["churn_rate"]

    # 1. Highest churn segment
    top_churn = seg.sort_values("churn_rate", ascending=False).iloc[0]
    insights.append(
        f"**Highest churn segment:** \"{top_churn['segment']}\" customers churn at "
        f"{top_churn['churn_rate']*100:.1f}%, well above the overall average of "
        f"{df_f['churn_flag'].mean()*100:.1f}%, across {int(top_churn['customers']):,} customers."
    )

    # 2. Segment generating the highest revenue
    top_revenue = seg.sort_values("revenue", ascending=False).iloc[0]
    insights.append(
        f"**Highest revenue segment:** \"{top_revenue['segment']}\" generates "
        f"{format_currency(top_revenue['revenue'])} in total revenue from "
        f"{int(top_revenue['customers']):,} customers."
    )

    # 3. Largest source of revenue loss (by contract type)
    lost_by_contract = (
        df_f[df_f["churn_flag"] == 1].groupby("contract")["total_charges"].sum()
    )
    if not lost_by_contract.empty:
        top_loss_contract = lost_by_contract.idxmax()
        top_loss_amount = lost_by_contract.max()
        insights.append(
            f"**Largest source of revenue loss:** \"{top_loss_contract}\" contracts "
            f"account for {format_currency(top_loss_amount)} in lost revenue from churned customers."
        )
    else:
        insights.append("**Largest source of revenue loss:** No churned customers in the current selection.")

    # 4. Most valuable customer segment (revenue per customer)
    top_value = seg.sort_values("revenue_per_customer", ascending=False).iloc[0]
    insights.append(
        f"**Most valuable segment:** \"{top_value['segment']}\" customers average "
        f"{format_currency(top_value['revenue_per_customer'])} in lifetime revenue each — "
        f"the highest of any segment in the current view."
    )

    # 5. Primary retention opportunity (churn rate x revenue at risk)
    top_opportunity = seg.sort_values("at_risk_revenue", ascending=False).iloc[0]
    insights.append(
        f"**Primary retention opportunity:** \"{top_opportunity['segment']}\" puts "
        f"{format_currency(top_opportunity['at_risk_revenue'])} of revenue at risk "
        f"({int(top_opportunity['customers']):,} customers at {top_opportunity['churn_rate']*100:.1f}% churn) — "
        f"the single biggest retention target."
    )

    return insights


# ==================================================================
# AI BUSINESS ANALYST (Gemini)
# ==================================================================

def get_gemini_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:  # noqa: BLE001
        return None


def build_ai_context(kpis: dict, filters_summary: str, insights: list[str], seg_stats: pd.DataFrame) -> str:
    """Assemble ONLY aggregated dashboard context — never the raw dataset."""
    lines = ["DASHBOARD KPIs (current filter selection):"]
    for label, value in kpis.items():
        lines.append(f"- {label}: {value}")

    lines.append("\nACTIVE FILTERS:")
    lines.append(filters_summary)

    lines.append("\nBUSINESS INSIGHTS:")
    for i, ins in enumerate(insights, 1):
        clean = ins.replace("**", "")
        lines.append(f"{i}. {clean}")

    lines.append("\nSEGMENT-LEVEL STATISTICS (contract | internet service):")
    for _, row in seg_stats.sort_values("revenue", ascending=False).head(8).iterrows():
        lines.append(
            f"- {row['segment']}: {int(row['customers']):,} customers, "
            f"{row['churn_rate']*100:.1f}% churn, {format_currency(row['revenue'])} revenue"
        )

    return "\n".join(lines)


def ask_gemini(question: str, context_text: str):
    """Returns (answer_text, error_message). Exactly one will be None."""
    api_key = get_gemini_api_key()
    if not api_key:
        return None, "Gemini API key not configured. Add GEMINI_API_KEY to your .env file to enable the AI analyst."

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-flash-latest")

        response = client.models.generate_content(
            model=model_name,
            contents=f"{context_text}\n\nExecutive question: {question}",
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3,
            ),
        )
        return response.text, None
    except Exception as exc:  # noqa: BLE001
        return None, f"AI request failed: {exc}"


# ==================================================================
# PDF EXPORT
# ==================================================================

def generate_pdf_report(kpis: dict, insights: list[str], filters_summary: str) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=18, spaceAfter=4)
    meta_style = ParagraphStyle("Meta", parent=styles["Normal"], textColor=colors.grey, fontSize=9)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], spaceBefore=14, spaceAfter=6)
    body = styles["Normal"]

    elements = [
        Paragraph("Telecom Customer Churn — Executive Report", title_style),
        Paragraph(f"Generated on {datetime.now().strftime('%d %b %Y, %I:%M %p')}", meta_style),
        Spacer(1, 12),
        Paragraph("Applied Filters", h2),
        Paragraph(filters_summary, body),
        Paragraph("Key Performance Indicators", h2),
    ]

    kpi_data = [["Metric", "Value"]] + [[k, v] for k, v in kpis.items()]
    table = Table(kpi_data, colWidths=[3 * inch, 2.5 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(table)

    elements.append(Paragraph("Business Insights", h2))
    for i, ins in enumerate(insights, 1):
        clean = ins.replace("**", "")
        elements.append(Paragraph(f"{i}. {clean}", body))
        elements.append(Spacer(1, 4))

    doc.build(elements)
    buf.seek(0)
    return buf.read()


# ==================================================================
# SECTION 1 — Header
# ==================================================================

try:
    df = get_clean_data()
    load_error = None
except DataLoadError as e:
    df = pd.DataFrame()
    load_error = str(e)

st.markdown("## Telecom Customer Churn Analytics")
st.markdown(
    '<div class="subtitle-text">Executive insights into customer retention, revenue risk, and churn drivers</div>',
    unsafe_allow_html=True,
)

if load_error:
    st.warning(f"⚠️ {load_error}\n\nAdd your dataset at `data/telecom_churn.csv` to activate the dashboard.")
else:
    st.markdown(
        f'<div class="meta-row">{len(df):,} customer records &nbsp;•&nbsp; '
        f'Last refreshed: {dataset_last_refreshed()}</div>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ==================================================================
# SECTION 2 — Global Filters
# ==================================================================

df_filtered = df.copy()
filters_summary = "No data loaded."

if not df.empty:
    st.markdown("#### Filters")

    f1, f2, f3, f4, f5, f6 = st.columns(6)

    with f1:
        gender_opts = sorted(df["gender"].unique().tolist())
        sel_gender = st.multiselect("Gender", gender_opts, default=gender_opts)

    with f2:
        contract_opts = sorted(df["contract"].unique().tolist())
        sel_contract = st.multiselect("Contract Type", contract_opts, default=contract_opts)

    with f3:
        internet_opts = sorted(df["internet_service"].unique().tolist())
        sel_internet = st.multiselect("Internet Service", internet_opts, default=internet_opts)

    with f4:
        payment_opts = sorted(df["payment_method"].unique().tolist())
        sel_payment = st.multiselect("Payment Method", payment_opts, default=payment_opts)

    with f5:
        senior_opts = ["All", "Yes", "No"]
        sel_senior = st.selectbox("Senior Citizen", senior_opts, index=0)

    with f6:
        tenure_min = int(df["tenure"].min())
        tenure_max = int(df["tenure"].max())
        sel_tenure = st.slider(
            "Tenure Range (months)",
            min_value=tenure_min,
            max_value=tenure_max,
            value=(tenure_min, tenure_max),
        )

    df_filtered = df[
        df["gender"].isin(sel_gender)
        & df["contract"].isin(sel_contract)
        & df["internet_service"].isin(sel_internet)
        & df["payment_method"].isin(sel_payment)
        & df["tenure"].between(sel_tenure[0], sel_tenure[1])
    ]
    if sel_senior != "All":
        df_filtered = df_filtered[df_filtered["senior_citizen"] == sel_senior]

    filters_summary = (
        f"Gender: {', '.join(sel_gender) if len(sel_gender) < len(gender_opts) else 'All'} | "
        f"Contract: {', '.join(sel_contract) if len(sel_contract) < len(contract_opts) else 'All'} | "
        f"Internet Service: {', '.join(sel_internet) if len(sel_internet) < len(internet_opts) else 'All'} | "
        f"Payment Method: {', '.join(sel_payment) if len(sel_payment) < len(payment_opts) else 'All'} | "
        f"Senior Citizen: {sel_senior} | "
        f"Tenure: {sel_tenure[0]}-{sel_tenure[1]} months"
    )

    st.markdown(
        f'<div class="filter-result">Showing <strong>{len(df_filtered):,}</strong> '
        f'of {len(df):,} customers</div>',
        unsafe_allow_html=True,
    )

    if df_filtered.empty:
        st.info("No customers match the current filter selection. Adjust filters above.")

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ==================================================================
# Train model (once, on full data) + score the filtered view
# ==================================================================

model = encoders = importances = None
model_accuracy = None
df_scored = df_filtered.copy()

if not df.empty:
    model, encoders, importances, model_accuracy = train_model(df)
    if not df_filtered.empty:
        df_scored = predict_churn_risk(df_filtered, model, encoders)

# ==================================================================
# SECTION 3 — KPI Cards
# ==================================================================

st.markdown("#### Key Performance Indicators")

kpi_values = {}

if not df_filtered.empty:
    total_customers = len(df_filtered)
    churn_rate = df_filtered["churn_flag"].mean() * 100
    total_revenue = df_filtered["total_charges"].sum()
    revenue_lost = df_filtered.loc[df_filtered["churn_flag"] == 1, "total_charges"].sum()
    avg_monthly = df_filtered["monthly_charges"].mean()
    avg_tenure = df_filtered["tenure"].mean()
    high_risk = int((df_scored["churn_probability"] >= CHURN_RISK_THRESHOLD).sum()) if "churn_probability" in df_scored.columns else 0
    retention_rate = 100 - churn_rate

    kpi_values = {
        "Total Customers": format_number(total_customers),
        "Churn Rate": format_percent(churn_rate),
        "Total Revenue": format_currency(total_revenue),
        "Revenue Lost": format_currency(revenue_lost),
        "Avg Monthly Charges": format_currency(avg_monthly),
        "Avg Customer Tenure": f"{avg_tenure:.1f} mo",
        "High Risk Customers": format_number(high_risk),
        "Retention Rate": format_percent(retention_rate),
    }

    kpi_items = list(kpi_values.items())
    row1 = st.columns(4)
    for i in range(4):
        with row1[i]:
            kpi_card(*kpi_items[i])
    row2 = st.columns(4)
    for i in range(4):
        with row2[i]:
            kpi_card(*kpi_items[i + 4])
else:
    st.caption("No customers match the current filters — adjust filters above to see KPIs.")

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ==================================================================
# SECTION 4 — Charts
# ==================================================================

st.markdown("#### Business Analytics")

CHART_COLORS = ["#2563EB", "#0EA5E9", "#F97316", "#DC2626", "#16A34A", "#7C3AED", "#64748B"]

if df_filtered.empty:
    st.caption("No data available for the current filter selection.")
else:
    c1, c2 = st.columns(2)

    with c1:
        churn_by_contract = (
            df_filtered.groupby("contract")["churn_flag"].mean().reset_index()
        )
        churn_by_contract["Churn Rate (%)"] = churn_by_contract["churn_flag"] * 100
        fig1 = px.bar(
            churn_by_contract, x="contract", y="Churn Rate (%)",
            title="Churn Rate by Contract Type",
            labels={"contract": "Contract Type"},
            color_discrete_sequence=[CHART_COLORS[0]],
        )
        fig1.update_layout(
            plot_bgcolor="white", paper_bgcolor="white",
            font_color="#1E293B", title_font_size=14, height=340,
            margin=dict(t=50, l=10, r=10, b=10),
        )
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        rev_by_internet = (
            df_filtered.groupby("internet_service")["total_charges"].sum()
            .reset_index().sort_values("total_charges")
        )
        fig2 = px.bar(
            rev_by_internet, x="total_charges", y="internet_service", orientation="h",
            title="Revenue by Internet Service",
            labels={"total_charges": "Revenue ($)", "internet_service": "Internet Service"},
            color_discrete_sequence=[CHART_COLORS[1]],
        )
        fig2.update_layout(
            plot_bgcolor="white", paper_bgcolor="white",
            font_color="#1E293B", title_font_size=14, height=340,
            margin=dict(t=50, l=10, r=10, b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        fig3 = px.scatter(
            df_filtered, x="tenure", y="monthly_charges", color="churn",
            title="Monthly Charges vs Tenure",
            labels={"tenure": "Tenure (months)", "monthly_charges": "Monthly Charges ($)", "churn": "Churned"},
            color_discrete_map={"Yes": "#DC2626", "No": "#2563EB"},
            opacity=0.55,
        )
        fig3.update_layout(
            plot_bgcolor="white", paper_bgcolor="white",
            font_color="#1E293B", title_font_size=14, height=340,
            margin=dict(t=50, l=10, r=10, b=10),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        pay_dist = df_filtered["payment_method"].value_counts().reset_index()
        pay_dist.columns = ["payment_method", "count"]
        fig4 = px.pie(
            pay_dist, names="payment_method", values="count", hole=0.55,
            title="Customer Distribution by Payment Method",
            color_discrete_sequence=CHART_COLORS,
        )
        fig4.update_layout(
            paper_bgcolor="white", font_color="#1E293B",
            title_font_size=14, height=340,
            margin=dict(t=50, l=10, r=10, b=10),
        )
        st.plotly_chart(fig4, use_container_width=True)

    c5, c6 = st.columns(2)

    with c5:
        fig5 = px.treemap(
            df_filtered, path=["contract", "internet_service"], values="total_charges",
            title="Revenue Contribution by Customer Segment",
            color_discrete_sequence=CHART_COLORS,
        )
        fig5.update_layout(
            paper_bgcolor="white", font_color="#1E293B",
            title_font_size=14, height=340,
            margin=dict(t=50, l=10, r=10, b=10),
        )
        st.plotly_chart(fig5, use_container_width=True)

    with c6:
        if importances is not None:
            top10 = importances.head(10).sort_values()
            labels = [FEATURE_LABELS.get(f, f) for f in top10.index]
            fig6 = px.bar(
                x=top10.values, y=labels, orientation="h",
                title="Top 10 Features Influencing Churn (Random Forest)",
                labels={"x": "Importance", "y": ""},
                color_discrete_sequence=[CHART_COLORS[3]],
            )
            fig6.update_layout(
                plot_bgcolor="white", paper_bgcolor="white",
                font_color="#1E293B", title_font_size=14, height=340,
                margin=dict(t=50, l=10, r=10, b=10),
            )
            st.plotly_chart(fig6, use_container_width=True)
        else:
            st.caption("Model not available.")

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ==================================================================
# SECTION 5 — Business Insights (rule-based, NO AI)
# ==================================================================

st.markdown("#### Business Insights")

insights = generate_insights(df_filtered)

if not insights:
    st.caption("No customers match the current filters — adjust filters above to see insights.")
else:
    for ins in insights:
        st.markdown(f'<div class="insight-card">{ins}</div>', unsafe_allow_html=True)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ==================================================================
# SECTION 6 — AI Business Analyst (Gemini)
# ==================================================================

st.markdown("#### AI Business Analyst")
st.caption("Ask a question about the filtered data. The AI sees only dashboard KPIs, "
           "filters, insights and aggregated segment statistics — never the raw dataset.")

if df_filtered.empty:
    st.info("Adjust filters to include at least one customer to use the AI analyst.")
else:
    question = st.text_input(
        "Your question",
        placeholder="e.g. Why is churn highest in this segment? Give three business recommendations.",
        label_visibility="collapsed",
    )
    ask_clicked = st.button("Ask AI")

    if ask_clicked:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            seg_stats = (
                df_filtered.groupby("segment")
                .agg(customers=("churn_flag", "size"),
                     churn_rate=("churn_flag", "mean"),
                     revenue=("total_charges", "sum"))
                .reset_index()
            )
            context_text = build_ai_context(kpi_values, filters_summary, insights, seg_stats)
            with st.spinner("Analyzing..."):
                answer, error = ask_gemini(question, context_text)
            if error:
                st.warning(error)
            else:
                st.markdown(f'<div class="ai-answer">{answer}</div>', unsafe_allow_html=True)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ==================================================================
# SECTION 7 — Downloads
# ==================================================================

st.markdown("#### Downloads")

if df_filtered.empty:
    st.caption("No data available to export for the current filter selection.")
else:
    d1, d2 = st.columns(2)

    with d1:
        csv_bytes = df_filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Dataset (CSV)",
            data=csv_bytes,
            file_name="filtered_customers.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with d2:
        pdf_bytes = generate_pdf_report(kpi_values, insights, filters_summary)
        st.download_button(
            "Download Executive PDF Report",
            data=pdf_bytes,
            file_name="churn_executive_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
