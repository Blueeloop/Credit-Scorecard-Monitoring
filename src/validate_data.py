from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "loans.csv"

REQUIRED = [
    "loan_id", "application_date", "age", "monthly_income", "employment_type",
    "home_status", "loan_purpose", "loan_amount", "loan_term_months", "bureau_score",
    "delinq_12m", "credit_utilization_pct", "debt_to_income_pct", "default",
]


def main() -> int:
    df = pd.read_csv(DATA, parse_dates=["application_date"])
    errors = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        errors.append(f"missing columns: {missing}")
    if df.empty:
        errors.append("dataset is empty")
    if df[ID_COL := "loan_id"].duplicated().any():
        errors.append("duplicate loan_id values")
    if df["default"].dropna().isin([0, 1]).all() is False:
        errors.append("default must be 0/1")
    if (df["monthly_income"] <= 0).any():
        errors.append("monthly_income must be > 0")
    if (df["loan_amount"] <= 0).any():
        errors.append("loan_amount must be > 0")
    if df["bureau_score"].between(300, 900).all() is False:
        errors.append("bureau_score outside expected range")
    if df["credit_utilization_pct"].between(0, 150).all() is False:
        errors.append("credit_utilization_pct outside expected range")

    if errors:
        for e in errors:
            print(f"ERROR: {e}")
        return 1

    print(f"OK rows={len(df)} cols={len(df.columns)} default_rate={df['default'].mean():.4f}")
    print(f"date_range={df['application_date'].min().date()}..{df['application_date'].max().date()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
