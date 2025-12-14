from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.pipeline import TrainConfig, build_pipeline

st.set_page_config(page_title="Churn Predictor (Classic ML)", layout="wide")

st.title("📉 Customer Churn Predictor (Classic ML)")
st.caption("Supervised ML (Logistic Regression / Random Forest) with clean preprocessing + exportable predictions.")

with st.sidebar:
    st.header("Upload")
    up = st.file_uploader("CSV file", type=["csv"])

    st.header("Train")
    target = st.text_input("Target column (0/1)", value="churn")
    model = st.selectbox("Model", options=["rf", "lr"], index=0)
    test_size = st.slider("Validation split", min_value=0.1, max_value=0.4, value=0.2, step=0.05)

    st.header("Predict")
    use_saved = st.checkbox("Use saved model from ./artifacts/model.joblib", value=False)

if up is None:
    st.info("Upload a churn CSV to begin. Try `data/sample_churn.csv`.")
    st.stop()

df = pd.read_csv(up)
st.subheader("Data preview")
st.dataframe(df.head(25), use_container_width=True)

if target not in df.columns:
    st.error(f"Target column '{target}' not found. Columns: {list(df.columns)}")
    st.stop()

df = df.dropna(subset=[target])
X = df.drop(columns=[target])
y = df[target].astype(int)

if use_saved and Path("artifacts/model.joblib").exists():
    pipe = joblib.load("artifacts/model.joblib")
    st.success("Loaded saved model: artifacts/model.joblib")
    metrics = None
    if Path("artifacts/metrics.json").exists():
        metrics = json.loads(Path("artifacts/metrics.json").read_text(encoding="utf-8"))
else:
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=float(test_size), random_state=42, stratify=y
    )
    pipe = build_pipeline(df, target, TrainConfig(model=model))
    pipe.fit(X_train, y_train)

    proba_val = pipe.predict_proba(X_val)[:, 1]
    pred_val = (proba_val >= 0.5).astype(int)

    metrics = {
        "model": model,
        "rows": int(len(df)),
        "val_rows": int(len(y_val)),
        "accuracy": float(accuracy_score(y_val, pred_val)),
        "precision": float(precision_score(y_val, pred_val, zero_division=0)),
        "recall": float(recall_score(y_val, pred_val, zero_division=0)),
        "f1": float(f1_score(y_val, pred_val, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_val, proba_val)),
    }

st.subheader("Model metrics")
if metrics is None:
    st.warning("No metrics available (loaded model without metrics file).")
else:
    st.json(metrics)

st.subheader("Predict churn probabilities")
proba = pipe.predict_proba(X)[:, 1]
pred = (proba >= 0.5).astype(int)

out = X.copy()
out["churn_probability"] = proba
out["churn_pred"] = pred

c1, c2 = st.columns(2)
with c1:
    fig = px.histogram(out, x="churn_probability", nbins=30, title="Churn probability distribution")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    fig2 = px.box(out, y="churn_probability", x="churn_pred", title="Probabilities by predicted class")
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Top at-risk customers")
st.dataframe(out.sort_values("churn_probability", ascending=False).head(50), use_container_width=True)

st.subheader("Download predictions")
st.download_button(
    "Download predictions.csv",
    data=out.to_csv(index=False).encode("utf-8"),
    file_name="predictions.csv",
    mime="text/csv",
)

st.subheader("Save model artifacts")
if st.button("Save model to ./artifacts/model.joblib"):
    Path("artifacts").mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, "artifacts/model.joblib")
    if metrics is not None:
        Path("artifacts/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    st.success("Saved artifacts/model.joblib (and metrics.json if available)")
