import streamlit as st
import pandas as pd
import joblib
import holidays
from datetime import datetime, timedelta

MODEL_DIR = "models"

STAFF_MAP = {
    "Revenue": 4, "Police": 5, "Land Records": 3, "Municipality": 6,
    "Transport": 8, "Electricity": 12, "Water Supply": 10,
    "Education": 15, "Health": 14, "Public Works": 7,
}
FESTIVAL_MONTHS = {10, 11, 1, 3}   # must match preprocess.py

st.set_page_config(page_title="RTI Delay Prediction", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container { padding: 4rem 2rem 2rem 2rem; }
section[data-testid="stSidebar"] { width: 320px !important; background: #f8fafc; }
.pred-box  { padding: 18px; border-radius: 10px; margin-top: 15px; font-size: 22px; font-weight: 600; }
.delayed   { background: #fee2e2; color: #991b1b; }
.on-time   { background: #dcfce7; color: #166534; }
[data-testid="metric-container"] { background: #f9fafb; border: 1px solid #e5e7eb; padding: 15px; border-radius: 10px; }
.stButton>button { width: 100%; height: 45px; border-radius: 10px; font-size: 16px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

st.title("RTI Delay Prediction Dashboard")


@st.cache_resource
def load_assets():
    model    = joblib.load(f"{MODEL_DIR}/model.pkl")
    encoders = joblib.load(f"{MODEL_DIR}/encoders.pkl")
    maps     = joblib.load(f"{MODEL_DIR}/maps.pkl")
    df       = pd.read_csv("rti_dataset.csv")
    return model, encoders, maps, df

model, encoders, maps, df = load_assets()

# ── sidebar inputs ────────────────────────────────────────────────────────────
st.sidebar.title("Prediction Input")
department     = st.sidebar.selectbox("Department",     encoders["department"].classes_)
case_type      = st.sidebar.selectbox("Case Type",      encoders["case_type"].classes_)
filing_date    = st.sidebar.date_input("Filing Date",   datetime.today())
priority_level = "Medium"

# ── build feature vector ──────────────────────────────────────────────────────
month, weekday = filing_date.month, filing_date.weekday()
india_holidays = holidays.India()

dept_enc     = encoders["department"].transform([department])[0]
case_enc     = encoders["case_type"].transform([case_type])[0]
priority_enc = encoders["priority_level"].transform([priority_level])[0]
gr           = maps["global"]

input_data = [[
    dept_enc, case_enc, priority_enc,
    STAFF_MAP.get(department, 8),
    month, weekday,
    (month - 1) // 3 + 1,                                                  # filing_quarter
    int(weekday >= 5),                                                       # is_weekend
    int(filing_date in india_holidays),                                      # is_holiday
    int(any((filing_date + timedelta(days=i)) in india_holidays             # is_near_holiday
            for i in range(-3, 4))),
    int(month in FESTIVAL_MONTHS),                                           # festival_season
    int(month in [3, 6, 9, 12] and filing_date.day >= 25),                  # quarter_end
    maps["dept"].get(dept_enc, gr),
    maps["case"].get(case_enc, gr),
    maps["dept_case"].get((dept_enc, case_enc), gr),
]]

# ── predict ───────────────────────────────────────────────────────────────────
if st.sidebar.button("Predict"):
    result     = encoders["status"].inverse_transform(model.predict(input_data))[0]
    confidence = round(max(model.predict_proba(input_data)[0]) * 100, 2)
    css        = "delayed" if result == "Delayed" else "on-time"
    st.markdown(f'<div class="pred-box {css}">Prediction: {result} ({confidence}%)</div>',
                unsafe_allow_html=True)

# ── dashboard ─────────────────────────────────────────────────────────────────
st.subheader("Dataset Metrics")
c1, c2, c3 = st.columns(3)
c1.metric("Total Records", len(df))
c2.metric("Departments",   df["department"].nunique())
c3.metric("Model",         "XGBoost")

st.subheader("Delay Status Distribution")
counts = df["Delay_Status"].value_counts().rename_axis("Status").reset_index(name="Count")
st.bar_chart(counts.set_index("Status"))

st.subheader("Dataset Preview")
st.dataframe(df.head(20), use_container_width=True)