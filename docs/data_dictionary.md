# Data Dictionary

## Input: `data/loans.csv`

| Column | Type | Description |
|---|---|---|
| loan_id | string | Loan/application identifier |
| application_date | date | Application date (used for OOT split) |
| age | int | Applicant age |
| monthly_income | float | Monthly income |
| employment_type | string | Salaried / Self-employed / Contract |
| home_status | string | Rent / Own / Family |
| loan_purpose | string | Business / Education / Medical / Personal / Asset |
| loan_amount | float | Requested loan amount |
| loan_term_months | int | Loan term |
| bureau_score | int | Bureau/credit score (300-850) |
| delinq_12m | int | Delinquencies in last 12 months |
| credit_utilization_pct | float | Credit utilization (%) |
| debt_to_income_pct | float | Debt-to-income ratio (%) |
| default | int | Target: 1 = default/bad, 0 = good |

## Key outputs

- `outputs/woe_bins.csv` — WOE/IV bin table per feature
- `outputs/scorecard_points.csv` — points per bin (scaled scorecard)
- `outputs/performance.csv` — AUC/Gini/KS by sample
- `outputs/cutoff_strategy.csv` — approval/bad-rate trade-off by cutoff
- `outputs/psi_report.csv` — PSI per feature/score
