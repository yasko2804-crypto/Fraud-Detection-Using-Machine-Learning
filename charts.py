import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st


def fraud_gauge(prob: float, threshold: float = 0.5):
    """Gauge showing fraud probability (prob in 0-1)."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "valueformat": ".2f"},
        title={"text": "Fraud probability"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#e74c3c" if prob >= threshold else "#2ecc71"},
            "steps": [
                {"range": [0, threshold * 100 * 0.5], "color": "#1e3a2a"},
                {"range": [threshold * 100 * 0.5, threshold * 100], "color": "#4a4020"},
                {"range": [threshold * 100, 100], "color": "#4a2020"},
            ],
            "threshold": {"line": {"color": "white", "width": 3},
                          "thickness": 0.8, "value": threshold * 100},
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=60, b=10))
    return fig


def balance_flow_chart(sender_before, sender_after, recv_before, recv_after, amount):
    """Grouped bars: balances before/after for sender and receiver,
    plus a check of whether the numbers add up."""
    df = pd.DataFrame({
        "Account": ["Sender", "Sender", "Receiver", "Receiver"],
        "When": ["Before", "After", "Before", "After"],
        "Balance": [sender_before, sender_after, recv_before, recv_after],
    })
    fig = px.bar(df, x="Account", y="Balance", color="When", barmode="group",
                 text_auto=".2f", color_discrete_map={"Before": "#5dade2", "After": "#f5b041"})
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                      title=f"Balances around a transaction of {amount:,.2f}")
    return fig


def sensitivity_curve(predict_fn, base_inputs: dict, max_amount: float, points: int = 40):
    """Fraud probability as the amount varies.

    predict_fn(inputs: dict) -> float probability (0-1).
    base_inputs is the dict of the current form values; 'amount' gets swept.
    """
    amounts = np.linspace(1, max_amount, points)
    probs = [predict_fn({**base_inputs, "amount": a}) * 100 for a in amounts]
    fig = px.line(x=amounts, y=probs, labels={"x": "Amount", "y": "Fraud probability (%)"})
    fig.add_vline(x=base_inputs["amount"], line_dash="dash", line_color="white",
                  annotation_text="current")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                      title="What-if: fraud probability vs amount")
    return fig


def log_and_plot_history(record: dict):
    """Append a checked transaction to session history and plot it."""
    if "history" not in st.session_state:
        st.session_state.history = []
    st.session_state.history.append(record)
    df = pd.DataFrame(st.session_state.history)
    fig = px.scatter(df, x="amount", y="fraud_prob", color="type", size_max=14,
                     hover_data=df.columns, labels={"fraud_prob": "Fraud probability (%)"},
                     title="Transactions checked this session")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
    return fig, df
