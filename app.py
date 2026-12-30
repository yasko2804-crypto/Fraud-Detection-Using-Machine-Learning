import json
import os
import pandas as pd
import joblib
import streamlit as st
from charts import fraud_gauge, balance_flow_chart, sensitivity_curve, log_and_plot_history

TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

st.set_page_config(page_title="Fraud Detection", layout="centered")


@st.cache_resource
def load_artifact():
    return joblib.load("models/fraud_model.joblib")


def make_features(df):
    out = pd.DataFrame(index=df.index)
    out["amount"] = df["amount"]
    out["oldbalanceOrg"] = df["oldbalanceOrg"]
    out["newbalanceOrig"] = df["newbalanceOrig"]
    out["oldbalanceDest"] = df["oldbalanceDest"]
    out["newbalanceDest"] = df["newbalanceDest"]
    out["errorBalanceOrig"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    out["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    out["origEmptied"] = ((df["newbalanceOrig"] == 0) & (df["oldbalanceOrg"] > 0)).astype(int)
    # >>> PASTE THE REMAINING LINES OF YOUR ORIGINAL make_features HERE
    # >>> (everything after origEmptied, including the "type" encoding and `return out`)
    return out


# ---- model + threshold ----
artifact = load_artifact()
if isinstance(artifact, dict):
    model = artifact.get("model") or artifact.get("pipeline")
    THRESHOLD = float(artifact.get("threshold", 0.07))
else:
    model = artifact
    THRESHOLD = 0.07


def predict(inputs):
    X = pd.DataFrame([inputs])

    # Get the exact columns used during model training
    X = X.reindex(columns=model.feature_names_in_, fill_value=0)

    return float(model.predict_proba(X)[0, 1])


# ---- UI ----
st.title("Fraud Detection")
tab_check, tab_perf = st.tabs(["Check transaction", "Model performance"])

with tab_check:
    tx_type = st.selectbox("Transaction type", TYPES)
    amount = st.number_input("Amount", min_value=0.0, value=181.04, format="%.2f")
    sender_before = st.number_input("Sender balance before", min_value=0.0, value=181.00, format="%.2f")
    sender_after = st.number_input("Sender balance after", min_value=0.0, value=0.07, format="%.2f")
    receiver = st.text_input("Receiver name (starts with M for merchant)", value="C553264065")
    recv_before = st.number_input("Receiver balance before", min_value=0.0, value=0.13, format="%.2f")
    recv_after = st.number_input("Receiver balance after", min_value=0.0, value=0.0, format="%.2f")

    if st.button("Check transaction"):
        inputs = dict(
            type=tx_type, amount=amount,
            oldbalanceOrg=sender_before, newbalanceOrig=sender_after,
            nameDest=receiver,
            oldbalanceDest=recv_before, newbalanceDest=recv_after,
        )
        prob = predict(inputs)

        if prob >= THRESHOLD:
            st.error(f"Flagged: fraud probability {prob:.1%}")
        else:
            st.success(f"Approved: fraud probability {prob:.1%}")

        t1, t2, t3, t4 = st.tabs(["Gauge", "Balances", "What-if", "History"])
        with t1:
            st.plotly_chart(fraud_gauge(prob, THRESHOLD), use_container_width=True)
        with t2:
            st.plotly_chart(
                balance_flow_chart(sender_before, sender_after, recv_before, recv_after, amount),
                use_container_width=True)
        with t3:
            st.plotly_chart(
                sensitivity_curve(predict, inputs, max_amount=max(amount * 5, 100)),
                use_container_width=True)
        with t4:
            fig, hist = log_and_plot_history(
                {"type": tx_type, "amount": amount, "fraud_prob": prob * 100})
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(hist)

with tab_perf:
    if not os.path.exists("results/metrics.json"):
        st.info("results/metrics.json not found.")
    else:
        import plotly.express as px

        metrics = json.load(open("results/metrics.json"))

        # Dataset summary cards
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{metrics.get('n_rows', 0):,}")
        c2.metric("Fraud cases", f"{metrics.get('n_fraud', 0):,}")
        c3.metric("Fraud rate", f"{metrics.get('fraud_rate', 0):.2%}")

        # Cross-validation comparison
        cv = pd.DataFrame(metrics.get("cv_table", []))
        if not cv.empty:
            st.subheader("Model comparison (cross-validation)")
            st.dataframe(cv.set_index("Model").style.format("{:.4f}"),
                         use_container_width=True)

            metric_choice = st.multiselect(
                "Metrics to plot",
                ["precision", "recall", "f1", "roc_auc", "pr_auc"],
                default=["precision", "recall", "f1"])
            if metric_choice:
                long = cv.melt(id_vars="Model", value_vars=metric_choice,
                               var_name="Metric", value_name="Score")
                fig = px.bar(long, x="Model", y="Score", color="Metric",
                             barmode="group", text_auto=".3f")
                fig.update_yaxes(range=[max(0.9, long["Score"].min() - 0.01), 1.0])
                fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig, use_container_width=True)

        with st.expander("Raw metrics JSON"):
            st.json(metrics)
