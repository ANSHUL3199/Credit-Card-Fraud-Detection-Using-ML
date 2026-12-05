import json
import os
import subprocess
import sys
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

# Auto-train artifact if missing (useful on first cloud deploy)
if not os.path.exists("fraud_model.joblib") or not os.path.exists("model_metrics.json"):
    with st.spinner("Initializing ML models for first run..."):
        subprocess.run([sys.executable, "train_model.py"], check=True)


@st.cache_resource
def load_artifacts():
    artifact = joblib.load("fraud_model.joblib")
    with open("model_metrics.json", "r") as f:
        meta = json.load(f)
    return artifact, meta


artifact, meta = load_artifacts()
scaler = artifact["scaler"]
models = artifact["models"]
feature_cols = artifact["feature_cols"]

st.title("🛡️ Credit Card Fraud Detection System")
st.caption("Real-time transaction risk scoring and multi-model evaluation dashboard")

# Sidebar model selector
with st.sidebar:
    st.header("⚙️ Model Configuration")
    model_names = list(models.keys())
    default_idx = model_names.index("Support Vector Machine") if "Support Vector Machine" in model_names else 0
    selected_model_name = st.selectbox(
        "Active Classifier",
        model_names,
        index=default_idx,
    )
    threshold = st.slider(
        "Fraud Probability Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Transactions with fraud probability above this threshold are flagged.",
    )
    st.divider()
    st.metric("Training Dataset Size", f"{meta['dataset_rows']:,} txns")
    st.metric("Fraudulent Cases", f"{meta['fraud_count']:,}")

active_model = models[selected_model_name]

tab1, tab2, tab3 = st.tabs(
    ["🔍 Single Transaction Check", "📂 Batch CSV Scoring", "📊 Model Comparison"]
)


def apply_preset(sample_dict):
    st.session_state.tx_inputs = sample_dict.copy()
    st.session_state["input_Time"] = float(sample_dict["Time"])
    st.session_state["input_Amount"] = float(sample_dict["Amount"])
    for idx in range(1, 29):
        k = f"V{idx}"
        st.session_state[f"input_{k}"] = float(sample_dict[k])


# --- TAB 1: SINGLE TRANSACTION ---
with tab1:
    st.subheader("Inspect an Individual Transaction")
    col_btn1, col_btn2, _ = st.columns([1, 1, 3])

    if "tx_inputs" not in st.session_state:
        apply_preset(meta["legit_sample"])

    if col_btn1.button("✅ Load Legitimate Sample", use_container_width=True):
        apply_preset(meta["legit_sample"])

    if col_btn2.button("🚨 Load Fraudulent Sample", use_container_width=True):
        apply_preset(meta["fraud_sample"])

    c1, c2 = st.columns(2)
    time_val = c1.number_input(
        "Time (seconds elapsed since first transaction)",
        step=10.0,
        key="input_Time",
    )
    amount_val = c2.number_input(
        "Transaction Amount ($)",
        min_value=0.0,
        step=5.0,
        key="input_Amount",
    )

    with st.expander("PCA Transformed Features (V1 – V28)", expanded=False):
        v_cols = st.columns(4)
        v_values = {}
        for idx in range(1, 29):
            key = f"V{idx}"
            v_values[key] = v_cols[(idx - 1) % 4].number_input(
                key,
                format="%.4f",
                key=f"input_{key}",
            )

    if st.button("Analyze Transaction", type="primary"):
        row_data = {"Time": time_val, **v_values, "Amount": amount_val}
        input_df = pd.DataFrame([row_data])[feature_cols]
        scaled_input = scaler.transform(input_df)
        fraud_prob = float(active_model.predict_proba(scaled_input)[0][1])
        is_fraud = fraud_prob >= threshold

        st.divider()
        res_col1, res_col2 = st.columns([2, 1])
        with res_col1:
            if is_fraud:
                st.error(f"### 🚨 FRAUDULENT TRANSACTION DETECTED ({selected_model_name})")
                st.write(
                    f"Risk probability is **{fraud_prob * 100:.2f}%**, exceeding your **{threshold * 100:.0f}%** alert threshold."
                )
            else:
                st.success(f"### ✅ LEGITIMATE TRANSACTION ({selected_model_name})")
                st.write(
                    f"Risk probability is **{fraud_prob * 100:.2f}%**, safely below your **{threshold * 100:.0f}%** alert threshold."
                )
        with res_col2:
            st.metric("Fraud Risk Score", f"{fraud_prob * 100:.2f}%")

# --- TAB 2: BATCH CSV SCORING ---
with tab2:
    st.subheader("Score a Batch of Transactions via CSV")
    st.write(
        "Upload a CSV containing `Time`, `V1`–`V28`, and `Amount` columns—or download the included sample file to test."
    )

    if os.path.exists("sample_transactions.csv"):
        with open("sample_transactions.csv", "rb") as f:
            st.download_button(
                "⬇️ Download sample_transactions.csv (50 rows)",
                data=f,
                file_name="sample_transactions.csv",
                mime="text/csv",
            )

    uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        missing = [c for c in feature_cols if c not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
        else:
            X_batch = scaler.transform(batch_df[feature_cols])
            probs = active_model.predict_proba(X_batch)[:, 1]
            preds = (probs >= threshold).astype(int)

            result_df = batch_df.copy()
            result_df["Fraud_Probability_%"] = (probs * 100).round(2)
            result_df["Prediction"] = ["Fraud" if p == 1 else "Legitimate" for p in preds]

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Transactions", len(result_df))
            m2.metric("Flagged as Fraud", int(preds.sum()))
            m3.metric("Fraud Rate", f"{(preds.mean() * 100):.2f}%")

            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                "📥 Download Scored Results CSV",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="fraud_predictions.csv",
                mime="text/csv",
            )

# --- TAB 3: MODEL COMPARISON ---
with tab3:
    st.subheader("Classifier Benchmark Comparison")
    comp_df = pd.DataFrame(meta["comparison"]).T.drop(columns=["confusion_matrix"])
    comp_df.index.name = "Algorithm"
    st.dataframe(comp_df, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        fig_bar = px.bar(
            comp_df.reset_index(),
            x="Algorithm",
            y=["Accuracy", "Precision", "Recall", "F1", "Roc_auc"]
            if "Accuracy" in comp_df.columns
            else ["accuracy", "precision", "recall", "f1", "roc_auc"],
            barmode="group",
            title="Performance Metrics Across Classifiers (%)",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_right:
        cm = meta["comparison"][selected_model_name]["confusion_matrix"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted Legit", "Predicted Fraud"],
                y=["Actual Legit", "Actual Fraud"],
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
            )
        )
        fig_cm.update_layout(title=f"Confusion Matrix — {selected_model_name}")
        st.plotly_chart(fig_cm, use_container_width=True)