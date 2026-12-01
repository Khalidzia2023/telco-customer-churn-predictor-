import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "churn_model.joblib"
DATA_PATH = BASE_DIR / "telco_churn.csv"
METADATA_PATH = BASE_DIR / "model_metadata.json"

st.markdown(
    """
    <style>
        .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
        .hero {
            padding: 1.5rem 1.7rem;
            border-radius: 18px;
            background: linear-gradient(110deg, #25145f 0%, #5634b8 100%);
            color: white;
            margin-bottom: 1.2rem;
        }
        .hero h1 {color: white; margin-bottom: .35rem; font-size: 2.15rem;}
        .hero p {color: #eee9ff; margin-bottom: 0;}
        .risk-card {
            border: 1px solid rgba(128,128,128,.25);
            border-radius: 16px;
            padding: 1.2rem;
            margin: .5rem 0 1rem 0;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(128,128,128,.20);
            padding: 12px 14px;
            border-radius: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Load the trained pipeline and dataset
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "churn_model.joblib is missing. Place it in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "telco_churn.csv is missing. Place it in the same folder as app.py."
        )
    data = pd.read_csv(DATA_PATH)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)
    return data


@st.cache_data
def load_metadata():
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


try:
    model = load_model()
    data = load_dataset()
    metadata = load_metadata()
except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.info(
        "Required files beside app.py: churn_model.joblib and telco_churn.csv. "
        "model_metadata.json is optional."
    )
    st.stop()


# ---------------------------------------------------------
# Header and project context
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>📡 Telco Churn Predictor</h1>
        <p>Identify customers at risk of leaving and explore practical retention actions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write(
    "Enter a customer's service and account details. The trained machine-learning "
    "pipeline estimates the probability that this customer will churn."
)

with st.sidebar:
    st.title("About this project")
    st.write(
        "Built for the PSEB Artificial Intelligence Bootcamp Business ML Activity."
    )
    st.caption("Model: " + str(metadata.get("selected_model", "Trained classification pipeline")))
    st.caption("Prediction target: Churn (Yes / No)")
    st.divider()
    st.subheader("How to read the risk")
    st.write("**Low:** below 30% estimated churn probability")
    st.write("**Medium:** 30% to below 60%")
    st.write("**High:** 60% or above")
    st.caption(
        "These are illustrative presentation bands, not independently optimized "
        "business decision thresholds."
    )


# ---------------------------------------------------------
# Customer input form
# ---------------------------------------------------------
st.subheader("Customer information")
st.caption("Complete the fields below, then select Predict churn risk.")

with st.form("customer_details_form"):
    st.markdown("#### Customer profile")
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior citizen?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    with c2:
        partner = st.selectbox("Has a partner?", ["Yes", "No"])
        dependents = st.selectbox("Has dependents?", ["Yes", "No"])
    with c3:
        tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)

    st.divider()
    st.markdown("#### Services")
    s1, s2, s3 = st.columns(3)
    with s1:
        phone_service = st.selectbox("Phone service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    with s2:
        online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
    with s3:
        tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])

    st.divider()
    st.markdown("#### Contract and billing")
    b1, b2, b3 = st.columns(3)
    with b1:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
    with b2:
        payment_method = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input(
            "Monthly charges ($)", min_value=0.0, max_value=200.0,
            value=70.0, step=1.0
        )
    with b3:
        total_charges = st.number_input(
            "Total charges ($)", min_value=0.0, max_value=10000.0,
            value=840.0, step=10.0
        )
        st.caption("Enter the customer's accumulated charges.")

    submitted = st.form_submit_button(
        "Predict churn risk", type="primary", use_container_width=True
    )


# ---------------------------------------------------------
# Prediction and interpretation
# ---------------------------------------------------------
if submitted:
    customer = pd.DataFrame(
        [{
            "gender": gender,
            "SeniorCitizen": int(senior_citizen),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
        }]
    )

    try:
        churn_probability = float(model.predict_proba(customer)[0][1])
        prediction = int(model.predict(customer)[0])
    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.stop()

    probability_pct = churn_probability * 100

    if probability_pct >= 60:
        risk_level = "High"
        risk_color = "#dc2626"
        risk_message = "This customer has a high estimated likelihood of churning."
    elif probability_pct >= 30:
        risk_level = "Medium"
        risk_color = "#d97706"
        risk_message = "This customer may need additional attention."
    else:
        risk_level = "Low"
        risk_color = "#16a34a"
        risk_message = "This customer has a relatively low estimated churn risk."

    st.divider()
    st.subheader("Prediction result")

    result_col, probability_col = st.columns([1, 1])
    with result_col:
        st.markdown(
            f"""
            <div class="risk-card">
                <div style="font-size: .9rem; opacity: .75;">Estimated churn risk</div>
                <div style="font-size: 2.2rem; font-weight: 750; color: {risk_color};">
                    {risk_level}
                </div>
                <div>{risk_message}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.metric("Model prediction", "Likely to churn" if prediction == 1 else "Likely to stay")
    with probability_col:
        st.metric("Estimated churn probability", f"{probability_pct:.1f}%")
        st.progress(churn_probability)
        st.caption("Probability estimated by the trained model, not a guarantee.")

    st.subheader("Suggested retention actions")
    if risk_level == "High":
        actions = [
            "Contact the customer proactively to understand their concerns.",
            "Review whether the current plan and monthly bill provide clear value.",
            "Offer a relevant support or plan review; avoid blanket discounts.",
        ]
    elif risk_level == "Medium":
        actions = [
            "Send a short satisfaction check-in and make support easy to reach.",
            "Explain plan benefits and available contract options clearly.",
            "Monitor usage, billing questions and support interactions.",
        ]
    else:
        actions = [
            "Maintain a positive service experience and reliable support.",
            "Share relevant plan benefits without unnecessary promotional contact.",
            "Continue monitoring the account for changes in service or billing behaviour.",
        ]

    for action in actions:
        st.markdown(f"- {action}")

    st.caption(
        "Use model scores to prioritize human review. Validate retention actions with "
        "controlled experiments and business cost analysis."
    )


# ---------------------------------------------------------
# Dataset overview
# ---------------------------------------------------------
st.divider()
st.subheader("Dataset overview")
m1, m2, m3 = st.columns(3)
m1.metric("Customers in dataset", f"{len(data):,}")
if "Churn" in data.columns:
    churn_rate = (data["Churn"].astype(str).str.strip() == "Yes").mean() * 100
    m2.metric("Historical churn rate", f"{churn_rate:.1f}%")
m3.metric("Dataset features", f"{len(metadata.get('feature_columns', [])) or 19}")

if "Contract" in data.columns and "Churn" in data.columns:
    contract_rates = (
        data.assign(ChurnFlag=(data["Churn"].astype(str).str.strip() == "Yes"))
        .groupby("Contract", observed=False)["ChurnFlag"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )
    st.write("Historical churn rate by contract type")
    st.bar_chart(contract_rates)

with st.expander("View model evaluation details"):
    if metadata.get("test_metrics"):
        metrics_df = pd.DataFrame.from_dict(
            metadata["test_metrics"], orient="index", columns=["Test score"]
        )
        st.dataframe(metrics_df.style.format("{:.3f}"), use_container_width=True)
        st.caption(
            "These metrics come from the notebook's held-out test set. "
            "They describe the evaluated model, not the accuracy of an individual prediction."
        )
    else:
        st.info("Model evaluation metadata was not found. The app can still make predictions.")

st.caption("Customer Churn Predictor | PSEB AI Bootcamp Portfolio Project")
