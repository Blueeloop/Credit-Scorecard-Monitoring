# Model Card — Credit Scorecard

## Model
- Logistic regression scorecard trained on WOE-transformed features.
- Output: probability of default (PD) and scaled credit score (300–850; higher = lower risk).

## Intended use
- Demonstrate an interpretable, regulatory-style scorecard workflow: binning/WOE/IV, scaling, cutoff selection, OOT validation, and PSI monitoring.
- Not for real lending decisions.

## Data
- Synthetic loan-level dataset (`data/loans.csv`, seed 20261204) with application dates.
- Target: `default` (1 = bad/default, 0 = good).

## Training / validation
- Time-based split: development + validation (pre-2025-01-01) and out-of-time holdout (2025-01-01 onward).
- Features: age, income, loan amount/term, bureau score, delinquencies, utilization, DTI, employment/home/purpose.

## Performance (this run)
- AUC: dev 0.686, valid 0.679, OOT 0.656
- KS: dev 0.269, valid 0.283, OOT 0.246
- Recommended cutoff 580 (validation bad rate among approved <= 12%).

## Monitoring
- Score PSI (OOT vs dev): 0.0442 (green). See `reports/monitoring_plan.md`.

## Limitations / risks
- Synthetic data; performance is illustrative only.
- No reject inference, calibration review, or vintage stability analysis.
- Binning/monotonicity is heuristic; real deployment needs governance, challenger models, and fairness/compliance review.
