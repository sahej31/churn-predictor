from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="artifacts/predictions.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    pipe = joblib.load(args.model)

    proba = pipe.predict_proba(df)[:, 1]
    pred = (proba >= 0.5).astype(int)

    out = df.copy()
    out["churn_probability"] = proba
    out["churn_pred"] = pred

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Saved predictions -> {args.out}")


if __name__ == "__main__":
    main()
