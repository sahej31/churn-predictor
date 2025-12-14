# Customer Churn Prediction (Classic ML) — Logistic Regression + RandomForest

A resume-ready **supervised ML** project that predicts customer churn using classic ML algorithms:
- **Logistic Regression** (baseline, interpretable)
- **Random Forest** (nonlinear, strong baseline)

Includes:
- clean preprocessing (numeric scaling + categorical one-hot) via `ColumnTransformer`
- train/val split + metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- model export (`joblib`)
- **Streamlit app** to upload CSV and get predictions

## Run the app
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Quick start with sample data
This repo includes synthetic churn-like data:
- `data/sample_churn.csv`

Target column: `churn` (0/1)

## Train from CLI
```bash
python -m src.train --csv data/sample_churn.csv --target churn --model rf
```
Models: `lr` (logistic regression) or `rf` (random forest)

## Predict from CLI
```bash
python -m src.predict --csv data/sample_churn.csv --model artifacts/model.joblib --out artifacts/predictions.csv
```

## Outputs
- `artifacts/model.joblib` (full pipeline: preprocessing + model)
- `artifacts/metrics.json`
- `artifacts/predictions.csv`

## Resume bullets (copy-paste)
- Built a **supervised ML churn predictor** using **Logistic Regression** and **Random Forest**, with end-to-end preprocessing (scaling + one-hot encoding) in a reproducible sklearn pipeline.
- Evaluated models using **ROC-AUC/F1** and shipped a **Streamlit** app for CSV upload, probability scoring, and exportable churn predictions.
- Added model interpretability via **feature importance / coefficients** to explain drivers of churn to non-technical stakeholders.
