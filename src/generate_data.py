from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "loans.csv"
SEED = 20261204


def main() -> None:
    rng = np.random.default_rng(SEED)
    n = 12000

    # application dates over 18 months for OOT split
    start = pd.Timestamp("2024-01-01")
    app_date = start + pd.to_timedelta(rng.integers(0, 540, size=n), unit="D")

    age = np.clip(rng.normal(37, 10, n), 21, 65).round().astype(int)
    monthly_income = np.clip(rng.lognormal(mean=12.2, sigma=0.45, size=n), 60_000, 2_500_000)
    loan_amount = np.clip(rng.lognormal(mean=12.8, sigma=0.55, size=n), 50_000, 6_000_000)
    loan_term = rng.choice([6, 12, 18, 24, 36], size=n, p=[0.1, 0.35, 0.15, 0.25, 0.15])
    employment_type = rng.choice(["Salaried", "Self-employed", "Contract"], size=n, p=[0.55, 0.3, 0.15])
    home_status = rng.choice(["Rent", "Own", "Family"], size=n, p=[0.5, 0.2, 0.3])
    purpose = rng.choice(["Business", "Education", "Medical", "Personal", "Asset"], size=n, p=[0.35, 0.1, 0.1, 0.3, 0.15])
    bureau_score = np.clip(rng.normal(620, 70, n), 300, 850).round().astype(int)
    delinq_12m = rng.poisson(0.35, n)
    credit_utilization = np.clip(rng.beta(2.2, 3.0, n) * 100, 1, 100)
    existing_debt = np.clip(rng.lognormal(mean=11.2, sigma=0.9, size=n), 0, 4_000_000)
    dti = np.clip((existing_debt / (monthly_income * 12)) * 100 + rng.normal(0, 5, n), 1, 120)

    # default probability (logistic)
    logit = (
        -2.2
        + 0.9 * (employment_type == "Self-employed")
        + 0.6 * (employment_type == "Contract")
        + 0.35 * (home_status == "Rent")
        + 0.25 * (purpose == "Business")
        + 0.15 * (purpose == "Personal")
        - 0.006 * (bureau_score - 620)
        + 0.25 * delinq_12m
        + 0.012 * (credit_utilization - 40)
        + 0.01 * (dti - 35)
        + 0.00000018 * (loan_amount - 500_000)
        - 0.0000012 * (monthly_income - 200_000)
        + 0.01 * (loan_term - 12)
        - 0.01 * (age - 37)
    )
    prob = 1 / (1 + np.exp(-logit))
    default = rng.binomial(1, prob)

    # mild drift in later months (for PSI demo): more self-employed + higher utilization
    late = app_date >= (start + pd.Timedelta(days=360))
    drift_mask = late & (rng.random(n) < 0.25)
    employment_type = np.where(drift_mask, rng.choice(["Self-employed", "Contract"], size=n), employment_type)
    credit_utilization = np.where(late, np.clip(credit_utilization + rng.normal(4, 3, n), 1, 100), credit_utilization)
    monthly_income = np.where(late, np.clip(monthly_income * rng.normal(0.98, 0.03, n), 60_000, 2_500_000), monthly_income)

    df = pd.DataFrame({
        "loan_id": [f"LN-{i:06d}" for i in range(1, n + 1)],
        "application_date": app_date.date.astype(str),
        "age": age,
        "monthly_income": monthly_income.round(2),
        "employment_type": employment_type,
        "home_status": home_status,
        "loan_purpose": purpose,
        "loan_amount": loan_amount.round(2),
        "loan_term_months": loan_term,
        "bureau_score": bureau_score,
        "delinq_12m": delinq_12m,
        "credit_utilization_pct": credit_utilization.round(2),
        "debt_to_income_pct": dti.round(2),
        "default": default,
    }).sort_values("application_date").reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT} rows={len(df)} default_rate={df['default'].mean():.3f}")
    print(df['application_date'].min(), df['application_date'].max())


if __name__ == "__main__":
    main()
