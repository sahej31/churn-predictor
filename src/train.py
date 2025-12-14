from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.pipeline import TrainConfig, build_pipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--model", choices=["lr", "rf"], default="rf")
    ap.add_argument("--out_model", default="artifacts/model.joblib")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df.dropna(subset=[args.target])

    X = df.drop(columns=[args.target])
    y = df[args.target].astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    cfg = TrainConfig(model=args.model, random_state=args.random_state)
    pipe = build_pipeline(df, args.target, cfg)
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_val)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "model": args.model,
        "rows": int(len(df)),
        "val_rows": int(len(y_val)),
        "accuracy": float(accuracy_score(y_val, pred)),
        "precision": float(precision_score(y_val, pred, zero_division=0)),
        "recall": float(recall_score(y_val, pred, zero_division=0)),
        "f1": float(f1_score(y_val, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_val, proba)),
    }

    Path(args.out_model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.out_model)

    Path("artifacts").mkdir(parents=True, exist_ok=True)
    Path("artifacts/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved model -> {args.out_model}")
    print("Saved metrics -> artifacts/metrics.json")
    print(metrics)


if __name__ == "__main__":
    main()
