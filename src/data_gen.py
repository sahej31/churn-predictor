from __future__ import annotations

import argparse
import numpy as np
import pandas as pd


def generate_churn_data(n: int = 2500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(0, 72, size=n)
    monthly_charges = rng.normal(70, 25, size=n).clip(10, 200)
    total_charges = (monthly_charges * (tenure_months + 1) * rng.normal(1.0, 0.15, size=n)).clip(10, 20000)

    contract = rng.choice(["month-to-month", "one-year", "two-year"], size=n, p=[0.6, 0.25, 0.15])
    internet = rng.choice(["dsl", "fiber", "none"], size=n, p=[0.35, 0.5, 0.15])
    payment = rng.choice(["credit-card", "bank-transfer", "upi", "cash"], size=n, p=[0.35, 0.25, 0.25, 0.15])
    support_calls = rng.poisson(1.2, size=n).clip(0, 10)

    # churn probability: more churn for month-to-month, higher charges, low tenure, more support calls
    logit = (
        1.6 * (contract == "month-to-month").astype(float)
        + 0.9 * (internet == "fiber").astype(float)
        + 0.12 * (support_calls)
        + 0.015 * (monthly_charges - 70)
        - 0.03 * tenure_months
        - 0.00005 * (total_charges - 3000)
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges.round(2),
            "total_charges": total_charges.round(2),
            "support_calls": support_calls,
            "contract": contract,
            "internet": internet,
            "payment_method": payment,
            "churn": churn,
        }
    )
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sample_churn.csv")
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    df = generate_churn_data(n=args.n, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote -> {args.out}")


if __name__ == "__main__":
    main()
