"""
Customer Subscription Prediction — Streamlit App
=================================================
Pages:
  1. Predict      — single customer prediction with probability gauge
  2. Batch Predict — upload a CSV of customers, download predictions
  3. Data Insights — key EDA charts (context for the model)
  4. Model Performance — metrics, confusion matrix, ROC, feature importance

Run:  streamlit run app.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(BASE_DIR, "artifacts")
# Works both locally (CSV in parent folder) and on Streamlit Cloud (CSV copied here)
DATA_PATH = os.path.join(BASE_DIR, "..", "customer_shopping_behavior.csv")
if not os.path.exists(DATA_PATH):
    DATA_PATH = os.path.join(BASE_DIR, "customer_shopping_behavior.csv")

st.set_page_config(page_title="Subscription Predictor", page_icon="🛍️", layout="wide")

# ------------------------------------------------------------------
# Cached loading
# ------------------------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(os.path.join(ARTIFACTS, "model.pkl"))


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    # Same rename as in training so column names match everywhere
    df = df.rename(columns={"purchase_amount_(usd)": "purchase_amount"})
    return df


@st.cache_data
def load_metrics():
    with open(os.path.join(ARTIFACTS, "metrics.json")) as f:
        return json.load(f)


with open(os.path.join(ARTIFACTS, "training_columns.json")) as f:
    COLS = json.load(f)
FEATURE_COLUMNS = COLS["feature_columns"]

model = load_model()
raw_df = load_data()
metrics = load_metrics()

# ------------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------------
page = st.sidebar.radio(
    "Navigate", ["🔮 Predict", "📦 Batch Predict", "📊 Data Insights", "📈 Model Performance"]
)
st.sidebar.markdown("---")
st.sidebar.info(
    f"**Model:** {metrics['best_model']}\n\n"
    f"**Test ROC-AUC:** {metrics['test_roc_auc']:.3f}\n\n"
    f"**Test Accuracy:** {metrics['test_accuracy']:.1%}"
)
st.sidebar.markdown(
    "<div style='text-align:center; padding:10px; border-radius:8px; "
    "background-color:rgba(99,110,250,0.12);'>"
    "👨‍💻 Developed by <b style='color:#636EFA; font-size:1.05em;'>Prabhath</b></div>",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Option lists from raw data (so the app always matches training data)
# ------------------------------------------------------------------
CATEGORIES = sorted(raw_df["category"].unique())
GENDERS = sorted(raw_df["gender"].unique())
SIZES = sorted(raw_df["size"].unique())
SEASONS = sorted(raw_df["season"].unique())
SHIPPING = sorted(raw_df["shipping_type"].unique())
PAYMENTS = sorted(raw_df["payment_method"].unique())
FREQUENCIES = sorted(raw_df["frequency_of_purchases"].unique())
DISCOUNTS = sorted(raw_df["discount_applied"].unique())

FREQ_TO_DAYS = {
    "Fortnightly": 14, "Bi-Weekly": 14, "Weekly": 7, "Monthly": 30,
    "Quarterly": 90, "Every 3 Months": 90, "Annually": 365,
}


def make_input_row(user_inputs: dict) -> pd.DataFrame:
    """Build a one-row DataFrame with exactly the training feature columns."""
    row = {}
    for col in FEATURE_COLUMNS:
        if col in user_inputs:
            row[col] = user_inputs[col]
        elif col == "purchase_frequency_days":
            row[col] = FREQ_TO_DAYS[user_inputs["frequency_of_purchases"]]
        else:
            row[col] = np.nan
    return pd.DataFrame([row])


# ==================================================================
# Page 1 — Single prediction
# ==================================================================
if page == "🔮 Predict":
    st.title("🛍️ Customer Subscription Prediction")
    st.markdown(
        "Enter a customer's profile to predict the probability that they are a "
        "**subscribed member** — useful for targeting loyalty campaigns."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.slider("Age", 18, 70, 35)
        gender = st.selectbox("Gender", GENDERS)
        category = st.selectbox("Category", CATEGORIES)
    with col2:
        purchase_amount = st.slider("Purchase Amount (USD)", 20, 100, 60)
        previous_purchases = st.slider("Previous Purchases", 1, 50, 25)
        review_rating = st.slider("Review Rating", 2.5, 5.0, 3.8, step=0.1)
    with col3:
        subscription = st.selectbox("Has Subscription?", ["Yes", "No"])
        discount = st.selectbox("Discount Applied", DISCOUNTS)
        season = st.selectbox("Season", SEASONS)

    col4, col5, col6 = st.columns(3)
    with col4:
        size = st.selectbox("Size", SIZES)
        shipping = st.selectbox("Shipping Type", SHIPPING)
    with col5:
        payment = st.selectbox("Payment Method", PAYMENTS)
        frequency = st.selectbox("Purchase Frequency", FREQUENCIES)

    inputs = {
        "age": age, "gender": gender, "category": category,
        "purchase_amount": purchase_amount, "previous_purchases": previous_purchases,
        "review_rating": review_rating, "subscription_status": subscription,
        "discount_applied": discount, "season": season, "size": size,
        "shipping_type": shipping, "payment_method": payment,
        "frequency_of_purchases": frequency,
    }

    if st.button("🎯 Predict Subscription Probability", type="primary", use_container_width=True):
        X_input = make_input_row(inputs)
        proba = model.predict_proba(X_input)[0, 1]

        st.markdown("### Result")
        c1, c2 = st.columns([2, 3])
        with c1:
            label = "✅ Likely Subscribed" if proba >= 0.5 else "❌ Unlikely to be Subscribed"
            st.metric("Prediction", label)
            st.metric("Probability", f"{proba:.1%}")
        with c2:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=proba * 100,
                    number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#636EFA"},
                        "steps": [
                            {"range": [0, 50], "color": "#FFD5D5"},
                            {"range": [50, 100], "color": "#D5F5D5"},
                        ],
                        "threshold": {"line": {"color": "red", "width": 3}, "value": 50},
                    },
                    title={"text": "Subscription Probability"},
                )
            )
            fig.update_layout(height=280, margin={"t": 40, "b": 0})
            st.plotly_chart(fig, use_container_width=True)

        if proba < 0.5:
            st.info(
                "💡 **Business action:** this customer shows low membership probability — "
                "a targeted discount or loyalty-program offer could improve retention."
            )
        else:
            st.success(
                "💡 **Business action:** high membership likelihood — good candidate for "
                "premium upsell or early access campaigns."
            )

# ==================================================================
# Page 2 — Batch prediction
# ==================================================================
elif page == "📦 Batch Predict":
    st.title("📦 Batch Prediction")
    st.markdown("Upload a CSV with the same columns as the training data, and get a predicted probability for every customer.")

    template_cols = ["age", "gender", "item_purchased", "category", "purchase_amount",
                     "location", "size", "color", "season", "review_rating",
                     "shipping_type", "discount_applied", "previous_purchases",
                     "payment_method", "frequency_of_purchases"]
    st.download_button(
        "⬇️ Download CSV template",
        pd.DataFrame(columns=template_cols).to_csv(index=False).encode(),
        "template.csv", "text/csv",
    )

    uploaded = st.file_uploader("Upload customer CSV", type="csv")
    if uploaded is not None:
        data = pd.read_csv(uploaded)
        data.columns = data.columns.str.lower().str.replace(" ", "_")
        try:
            missing = [c for c in FEATURE_COLUMNS if c not in data.columns]
            # purchase_frequency_days can be derived
            if "purchase_frequency_days" not in data.columns and "frequency_of_purchases" in data.columns:
                data["purchase_frequency_days"] = data["frequency_of_purchases"].map(FREQ_TO_DAYS)
            missing = [c for c in FEATURE_COLUMNS if c not in data.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                probs = model.predict_proba(data[FEATURE_COLUMNS])[:, 1]
                out = data.copy()
                out["subscription_probability"] = probs.round(4)
                out["prediction"] = np.where(probs >= 0.5, "Subscribed", "Not Subscribed")
                st.success(f"Predicted for {len(out)} customers — "
                           f"{(out['prediction'] == 'Subscribed').sum()} likely subscribed.")
                st.dataframe(out.head(50))
                st.download_button(
                    "⬇️ Download full predictions",
                    out.to_csv(index=False).encode(),
                    "predictions.csv", "text/csv",
                )
                fig = px.histogram(out, x="subscription_probability", nbins=20,
                                   title="Distribution of Predicted Probabilities")
                st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.error(f"Could not process file: {exc}")

# ==================================================================
# Page 3 — Data insights (supporting EDA)
# ==================================================================
elif page == "📊 Data Insights":
    st.title("📊 Data Insights")
    st.markdown("Key patterns in the customer data that motivate the model.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{len(raw_df):,}")
    c2.metric("Subscribed", f"{(raw_df['subscription_status'] == 'Yes').mean():.1%}")
    c3.metric("Avg Purchase", f"${raw_df['purchase_amount'].mean():.0f}")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(raw_df, x="age", color="subscription_status", barmode="overlay",
                           title="Age Distribution by Subscription Status", nbins=25)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        sub_rate = (
            raw_df.assign(is_subscribed=(raw_df["subscription_status"] == "Yes").astype(int))
            .groupby("category")["is_subscribed"]
            .mean()
            .reset_index()
        )
        fig = px.bar(sub_rate, x="category", y="is_subscribed",
                     title="Subscription Rate by Category", labels={"is_subscribed": "Rate"})
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig = px.box(raw_df, x="subscription_status", y="purchase_amount",
                     title="Purchase Amount vs Subscription")
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        fig = px.histogram(raw_df, x="previous_purchases", color="subscription_status",
                           barmode="overlay", title="Previous Purchases by Subscription Status", nbins=20)
        st.plotly_chart(fig, use_container_width=True)

# ==================================================================
# Page 4 — Model performance
# ==================================================================
else:
    st.title("📈 Model Performance")
    st.markdown("Evaluation on a held-out 20% test set, plus how the model was selected.")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{metrics['test_accuracy']:.1%}")
    c2.metric("Precision", f"{metrics['test_precision']:.1%}")
    c3.metric("Recall", f"{metrics['test_recall']:.1%}")
    c4.metric("F1 Score", f"{metrics['test_f1']:.1%}")
    c5.metric("ROC-AUC", f"{metrics['test_roc_auc']:.3f}")

    st.markdown(f"**Selected model:** {metrics['best_model']} — tuned with grid search "
                f"(best params: `{', '.join(f'{k}={v}' for k, v in metrics['best_params'].items())}`)")

    st.subheader("Model comparison (5-fold cross-validation)")
    comp = pd.DataFrame(metrics["cv_results_all"]).T.round(4).reset_index().rename(columns={"index": "Model"})
    fig_comp = px.bar(comp, x="Model", y="cv_roc_auc_mean", error_y="cv_roc_auc_std",
                      title="Cross-Validated ROC-AUC by Model",
                      labels={"cv_roc_auc_mean": "ROC-AUC (mean)"}, color="Model")
    fig_comp.update_layout(showlegend=False, yaxis_range=[0.8, 0.95])
    st.plotly_chart(fig_comp, use_container_width=True)
    st.dataframe(comp, use_container_width=True, hide_index=True)

    cm_path = os.path.join(ARTIFACTS, "confusion_matrix.png")
    roc_path = os.path.join(ARTIFACTS, "roc_curve.png")
    fi_path = os.path.join(ARTIFACTS, "feature_importance.png")

    colA, colB = st.columns(2)
    if os.path.exists(cm_path):
        colA.image(cm_path, use_container_width=True)
    if os.path.exists(roc_path):
        colB.image(roc_path, use_container_width=True)

    # Feature importance — prefer the clean CSV data, rendered as an interactive chart
    fi_csv = os.path.join(ARTIFACTS, "feature_importance.csv")
    if os.path.exists(fi_csv):
        st.subheader("What drives the prediction")
        fi_df = pd.read_csv(fi_csv)
        fi_df["feature"] = fi_df["feature"].str.replace("^(num|cat)__", "", regex=True)
        fi_df["importance"] = fi_df["importance"].round(4)
        fig_fi = px.bar(fi_df, x="importance", y="feature", orientation="h",
                        title=f"Top Feature Importances — {metrics['best_model']}",
                        labels={"feature": "Feature", "importance": "Importance"})
        fig_fi.update_layout(yaxis={"categoryorder": "total ascending"}, height=500)
        st.plotly_chart(fig_fi, use_container_width=True)
        with st.expander("See as table"):
            st.dataframe(fi_df, use_container_width=True, hide_index=True)
    elif os.path.exists(fi_path):
        st.subheader("What drives the prediction")
        st.image(fi_path, use_container_width=True)

    with st.expander("📋 Full configuration & metrics"):
        st.json(metrics)
