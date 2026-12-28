from pathlib import Path

import pandas as pd
import streamlit as st

from app.utils import FEATURE_COLUMNS, model, transformer

APP_ROOT = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = APP_ROOT / "test_data" / "all_customers.csv"

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide",
)

INTERNET_ADDON_COLS = [
    ("OnlineSecurity", "Online Security"),
    ("OnlineBackup", "Online Backup"),
    ("DeviceProtection", "Device Protection"),
    ("TechSupport", "Tech Support"),
    ("StreamingTV", "Streaming TV"),
    ("StreamingMovies", "Streaming Movies"),
]


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure TotalCharges is numeric and derive tenure_years/spend_per_month if absent."""
    result = df.copy()
    result["TotalCharges"] = pd.to_numeric(result["TotalCharges"], errors="coerce")
    result["tenure"] = pd.to_numeric(result["tenure"], errors="coerce")
    result["MonthlyCharges"] = pd.to_numeric(result["MonthlyCharges"], errors="coerce")

    if "tenure_years" not in result.columns:
        result["tenure_years"] = result["tenure"] / 12.0

    if "spend_per_month" not in result.columns:
        result["spend_per_month"] = result["TotalCharges"].div(
            result["tenure"].where(result["tenure"] > 0)
        ).fillna(result["MonthlyCharges"])

    return result


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Score a DataFrame of customers using the loaded transformer and model."""
    prepared = compute_derived_features(df)
    missing_cols = [col for col in FEATURE_COLUMNS if col not in prepared.columns]
    if missing_cols:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing_cols)
        )

    feature_frame = prepared[FEATURE_COLUMNS].copy()
    transformed = transformer.transform(feature_frame)
    probabilities = model.predict_proba(transformed)[:, 1]

    scored = df.copy()
    scored["churn_probability"] = probabilities.round(6)
    scored["churn_prediction"] = ["Yes" if p >= 0.5 else "No" for p in probabilities]
    return scored


def risk_tier(probability: float) -> str:
    if probability >= 0.7:
        return "High"
    if probability >= 0.4:
        return "Medium"
    return "Low"


def build_single_customer_tab() -> None:
    st.subheader("Predict Churn for a Single Customer")
    st.caption(
        "Pre-loaded with values from `test_data/sample_input.json`. "
        "Adjust any field below to update the prediction."
    )

    col_account, col_services, col_billing = st.columns(3, gap="large")

    with col_account:
        st.markdown("#### Demographics & Account")
        gender = st.selectbox("Gender", ["Female", "Male"], index=0)
        senior_label = st.selectbox("Senior Citizen", ["No", "Yes"], index=0)
        partner = st.selectbox("Partner", ["Yes", "No"], index=0)
        dependents = st.selectbox("Dependents", ["No", "Yes"], index=0)
        tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=1)
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"],
            index=0,
        )
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"], index=0)
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            index=0,
        )

    with col_services:
        st.markdown("#### Phone & Internet Services")
        phone_service = st.selectbox("Phone Service", ["No", "Yes"], index=0)
        if phone_service == "No":
            multiple_lines = "No phone service"
            st.selectbox(
                "Multiple Lines",
                ["No phone service"],
                index=0,
                disabled=True,
            )
        else:
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes"], index=0)

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"],
            index=0,
        )

        addon_values: dict[str, str] = {}
        default_addons = {"OnlineBackup": "Yes"}
        for col_name, label in INTERNET_ADDON_COLS:
            if internet_service == "No":
                addon_values[col_name] = "No internet service"
                st.selectbox(
                    label,
                    ["No internet service"],
                    index=0,
                    disabled=True,
                    key=f"disabled_{col_name}",
                )
            else:
                options = ["No", "Yes"]
                default_idx = 1 if default_addons.get(col_name) == "Yes" else 0
                addon_values[col_name] = st.selectbox(
                    label,
                    options,
                    index=default_idx,
                    key=col_name,
                )

    with col_billing:
        st.markdown("#### Billing & Charges")
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=500.0,
            value=29.85,
            step=0.5,
            format="%.2f",
        )
        auto_total = st.checkbox(
            "Auto-calculate Total Charges (Monthly × Tenure)",
            value=True,
        )
        if auto_total:
            total_charges = round(monthly_charges * tenure, 2)
            st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=20000.0,
                value=total_charges,
                step=1.0,
                format="%.2f",
                disabled=True,
            )
        else:
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=20000.0,
                value=29.85,
                step=1.0,
                format="%.2f",
            )

        tenure_years = tenure / 12.0
        spend_per_month = total_charges / tenure if tenure > 0 else monthly_charges

        st.markdown("#### Derived Features")
        st.metric("Tenure (years)", f"{tenure_years:.2f}")
        st.metric("Spend per Month ($)", f"{spend_per_month:.2f}")

    customer = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_label == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": addon_values["OnlineSecurity"],
        "OnlineBackup": addon_values["OnlineBackup"],
        "DeviceProtection": addon_values["DeviceProtection"],
        "TechSupport": addon_values["TechSupport"],
        "StreamingTV": addon_values["StreamingTV"],
        "StreamingMovies": addon_values["StreamingMovies"],
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "tenure_years": tenure_years,
        "spend_per_month": spend_per_month,
    }

    st.divider()
    st.markdown("### Prediction Result")

    try:
        scored_df = score_dataframe(pd.DataFrame([customer]))
        probability = float(scored_df.loc[0, "churn_probability"])
        prediction = str(scored_df.loc[0, "churn_prediction"])
        tier = risk_tier(probability)

        m1, m2, m3 = st.columns(3)
        m1.metric("Churn Prediction", prediction)
        m2.metric("Churn Probability", f"{probability * 100:.2f}%")
        m3.metric("Risk Tier", tier)

        st.progress(probability, text=f"Predicted probability of churn: {probability:.4f}")

        if prediction == "Yes":
            st.warning(
                "This customer is predicted to **churn** (probability ≥ 0.50). "
                "Consider retention outreach such as contract incentives or support check-ins."
            )
        else:
            st.success(
                "This customer is predicted to **stay** (probability < 0.50)."
            )

        with st.expander("View API-compatible JSON payload & response"):
            st.json(
                {
                    "request": {"customer": customer},
                    "response": {
                        "churn_probability": round(probability, 6),
                        "churn_prediction": prediction,
                    },
                }
            )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")


def build_batch_tab() -> None:
    st.subheader("Batch Customer Scoring")
    st.caption(
        "Upload a CSV file containing customer feature columns. "
        "`tenure_years` and `spend_per_month` are computed automatically if omitted."
    )

    uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"])
    use_sample = False
    if uploaded_file is None and SAMPLE_CSV_PATH.exists():
        use_sample = st.checkbox(
            "Use bundled sample dataset (`test_data/all_customers.csv`)",
            value=True,
        )

    df_input = None
    if uploaded_file is not None:
        df_input = pd.read_csv(uploaded_file)
    elif use_sample:
        df_input = pd.read_csv(SAMPLE_CSV_PATH)

    if df_input is None:
        st.info("Upload a CSV file or select the bundled sample dataset to run batch scoring.")
        return

    df_input = df_input.drop(columns=["Unnamed: 0"], errors="ignore")

    with st.expander(f"Preview input data ({len(df_input)} rows)"):
        st.dataframe(df_input.head(20), use_container_width=True)

    try:
        scored = score_dataframe(df_input)
    except Exception as exc:
        st.error(f"Could not score CSV: {exc}")
        return

    total_customers = len(scored)
    churn_count = int((scored["churn_prediction"] == "Yes").sum())
    churn_rate = (churn_count / total_customers * 100.0) if total_customers else 0.0
    avg_prob = float(scored["churn_probability"].mean()) if total_customers else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers Scored", f"{total_customers:,}")
    k2.metric("Predicted Churners", f"{churn_count:,}")
    k3.metric("Predicted Churn Rate", f"{churn_rate:.1f}%")
    k4.metric("Avg Churn Probability", f"{avg_prob:.4f}")

    tiers = scored["churn_probability"].apply(risk_tier).value_counts().reindex(
        ["Low", "Medium", "High"], fill_value=0
    )
    st.markdown("#### Risk Tier Breakdown")
    st.bar_chart(tiers)

    st.markdown("#### Scored Customers")
    st.dataframe(scored, use_container_width=True)

    csv_bytes = scored.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Scored CSV",
        data=csv_bytes,
        file_name="scored_customers.csv",
        mime="text/csv",
        type="primary",
    )


def main() -> None:
    with st.sidebar:
        st.header("About")
        st.write(
            "Interactive dashboard for the Customer Churn Prediction "
            "Logistic Regression model (`app/model.pkl` + `app/transformer.pkl`)."
        )
        st.markdown(
            f"- **Features:** {len(FEATURE_COLUMNS)} raw inputs\n"
            "- **Model:** Logistic Regression\n"
            "- **Decision threshold:** 0.50\n"
            "- **Flask API:** `app/main.py` (still available)"
        )

    st.title("Customer Churn Prediction")
    st.write(
        "Score individual customers or upload a CSV batch to estimate churn "
        "probability using the trained scikit-learn pipeline."
    )

    tab_single, tab_batch = st.tabs(["Single Customer", "Batch CSV Scoring"])
    with tab_single:
        build_single_customer_tab()
    with tab_batch:
        build_batch_tab()


if __name__ == "__main__":
    main()
