# Credit scorecard summary

- Dev/Valid/OOT sizes: 6456/1614/3930
- AUC (dev/valid/oot): 0.6857/0.6793/0.656
- KS (dev/valid/oot): 0.2691/0.2833/0.2463
- Recommended cutoff: 580 (higher = lower risk)
- Score PSI (OOT vs dev): 0.0442 ({'feature': 'model_score', 'psi': 0.0442, 'status': 'green'})

## Top IV features
- employment_type: IV=0.1362
- bureau_score: IV=0.1169
- home_status: IV=0.0560
- credit_utilization_pct: IV=0.0376
- loan_purpose: IV=0.0203
- monthly_income: IV=0.0199
