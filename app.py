from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import streamlit as st

from predict import batch_predict, predict_transaction
from preprocessing import clean_data, data_quality_report, load_dataset
from report import generate_prediction_report
from utils import METRICS_FILE, PIPELINE_FILE, TRAIN_FILE, load_json
from visualization import amount_distribution, category_fraud, correlation_heatmap, fraud_distribution, gender_distribution, merchant_analysis, monthly_trend, state_fraud


st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="CC", layout="wide")

st.markdown("""
<style>
.stApp { background: #0f172a; color: #e5e7eb; }
[data-testid="stSidebar"] { background: #111827; color: #e5e7eb; }
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] input {
  color: #e5e7eb !important;
}
.metric-card { border: 1px solid rgba(148, 163, 184, .22); background: #111827; padding: 18px; border-radius: 8px; }
.status-good { color: #34d399; font-weight: 700; }
.status-risk { color: #f87171; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_training_data() -> pd.DataFrame | None:
    if not TRAIN_FILE.exists():
        return None
    return clean_data(load_dataset(TRAIN_FILE))


def show_metric(label: str, value: str) -> None:
    st.markdown(f"<div class='metric-card'><b>{label}</b><br><h2>{value}</h2></div>", unsafe_allow_html=True)


def dashboard(df: pd.DataFrame | None) -> None:
    st.title("Credit Card Fraud Detection")
    st.caption("Machine learning fraud monitoring dashboard with model comparison, batch scoring, and explainability hooks.")
    if df is None:
        st.warning("Place fraudTrain.csv and fraudTest.csv inside the data folder, then run training.")
        return
    report = data_quality_report(df)
    frauds = report.target_distribution.get("1", 0)
    rate = (frauds / report.rows * 100) if report.rows else 0
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        show_metric("Rows", f"{report.rows:,}")
    with c2:
        show_metric("Columns", f"{report.columns:,}")
    with c3:
        show_metric("Fraud Cases", f"{frauds:,}")
    with c4:
        show_metric("Fraud Rate", f"{rate:.3f}%")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(fraud_distribution(df), use_container_width=True)
    with right:
        st.plotly_chart(amount_distribution(df), use_container_width=True)


def analytics(df: pd.DataFrame | None) -> None:
    st.header("Analytics")
    if df is None:
        st.info("Dataset not found yet.")
        return
    tabs = st.tabs(["Categories", "States", "Merchants", "Gender", "Trend", "Correlation"])
    with tabs[0]:
        st.plotly_chart(category_fraud(df), use_container_width=True)
    with tabs[1]:
        st.plotly_chart(state_fraud(df), use_container_width=True)
    with tabs[2]:
        st.plotly_chart(merchant_analysis(df), use_container_width=True)
    with tabs[3]:
        st.plotly_chart(gender_distribution(df), use_container_width=True)
    with tabs[4]:
        st.plotly_chart(monthly_trend(df), use_container_width=True)
    with tabs[5]:
        st.plotly_chart(correlation_heatmap(df), use_container_width=True)


def prediction_page() -> None:
    st.header("Predict Transaction")
    with st.form("single_prediction"):
        c1, c2, c3 = st.columns(3)
        with c1:
            amount = st.number_input("Amount", min_value=0.0, value=99.99, step=10.0)
            gender = st.selectbox("Gender", ["M", "F"])
            category = st.text_input("Category", "misc_net")
            merchant = st.text_input("Merchant", "fraud_Rippin, Kub and Mann")
        with c2:
            city = st.text_input("City", "Moravian Falls")
            state = st.text_input("State", "NC")
            zip_code = st.number_input("ZIP", min_value=0, value=28654)
            city_pop = st.number_input("City Population", min_value=0, value=10000)
        with c3:
            birth_date = st.date_input("Date of Birth", value=date(1990, 1, 1))
            trans_date = st.date_input("Transaction Date", value=date.today())
            trans_time = st.time_input("Transaction Time", value=datetime.now().time())
            job = st.text_input("Job", "Engineer")
            cc_num = st.text_input("Credit Card Number", "1234567812345678")
        submitted = st.form_submit_button("Predict")
    if submitted:
        payload = {
            "amt": amount,
            "gender": gender,
            "merchant": merchant,
            "category": category,
            "city": city,
            "state": state,
            "zip": int(zip_code),
            "dob": birth_date.isoformat(),
            "trans_date_trans_time": f"{trans_date.isoformat()} {trans_time:%H:%M:%S}",
            "city_pop": int(city_pop),
            "job": job,
            "cc_num": cc_num,
        }
        try:
            result = predict_transaction(payload)
            status_class = "status-risk" if result["is_fraud"] else "status-good"
            st.markdown(f"<h2 class='{status_class}'>{result['prediction']}</h2>", unsafe_allow_html=True)
            st.json(result)
            pdf_path = generate_prediction_report(result, payload)
            with open(pdf_path, "rb") as file:
                st.download_button("Download PDF Report", file, file_name=pdf_path.name, mime="application/pdf")
        except FileNotFoundError as exc:
            st.error(str(exc))


def batch_page() -> None:
    st.header("Batch Prediction")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded and st.button("Run Batch Prediction"):
        source = pd.read_csv(uploaded)
        temp_path = "reports/uploaded_batch.csv"
        output_path = "reports/batch_predictions.csv"
        source.to_csv(temp_path, index=False)
        try:
            result = batch_predict(temp_path, output_path)
            st.dataframe(result.head(100), use_container_width=True)
            st.download_button("Download Predictions", result.to_csv(index=False).encode("utf-8"), "batch_predictions.csv", "text/csv")
        except FileNotFoundError as exc:
            st.error(str(exc))


def model_comparison() -> None:
    st.header("Model Comparison")
    metrics = load_json(METRICS_FILE, default={})
    if not metrics:
        st.info("Train models first to generate model_metrics.json.")
        return
    st.success(f"Best model: {metrics.get('best_model')}")
    st.write(metrics.get("selection_reason"))
    st.dataframe(pd.DataFrame(metrics.get("comparison", [])), use_container_width=True)


def explain_prediction() -> None:
    st.header("Explain Prediction")
    st.info("SHAP and LIME are included in requirements. After training, use the saved pipeline with sampled records for feature importance, waterfall, and local explanation views.")
    st.success("A trained pipeline is available.") if PIPELINE_FILE.exists() else st.warning("No trained pipeline found yet.")


def about() -> None:
    st.header("About")
    st.write("This system trains supervised fraud classifiers, handles imbalance with SMOTE and class weights, compares algorithms, saves the best model, and exposes predictions through Streamlit and REST APIs.")


def main() -> None:
    df = load_training_data()
    page = st.sidebar.radio("Navigation", ["Dashboard", "Analytics", "Predict Transaction", "Batch Prediction", "Model Comparison", "Explain Prediction", "About"])
    if page == "Dashboard":
        dashboard(df)
    elif page == "Analytics":
        analytics(df)
    elif page == "Predict Transaction":
        prediction_page()
    elif page == "Batch Prediction":
        batch_page()
    elif page == "Model Comparison":
        model_comparison()
    elif page == "Explain Prediction":
        explain_prediction()
    else:
        about()


if __name__ == "__main__":
    main()
