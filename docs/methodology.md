# Methodology

## 1. Sample split
- **Development**: 80% of pre-2025-01-01 applications (time-ordered)
- **Validation**: 20% holdout from pre-2025-01-01
- **Out-of-time (OOT)**: applications on/after 2025-01-01

## 2. WOE binning & IV
- Numeric features: quantile bins (up to 5), then iterative adjacent-bin merging until WOE is monotonic (or bins exhausted).
- Categorical features: one bin per category.
- WOE = ln(%good / %bad) with 0.5 smoothing; IV = sum((%good-%bad)*WOE).
- IV used for screening/interpretation (not an automatic drop rule in this demo).

## 3. Scorecard model
- Logistic regression on WOE-transformed features.
- Points per bin: `points = -(WOE_i * beta_i + alpha/n) * factor`.
- Scaling: PDO=20, base odds=50:1 (good:bad) at 600 points; factor=PDO/ln(2), offset=600-factor*ln(50). Score clipped to 300–850.

## 4. Cutoff
- Evaluated cutoffs (580–680) on validation and OOT.
- Recommended cutoff: highest approval rate with validation approved bad rate <= 12% (policy-dependent).

## 5. Monitoring (PSI)
- PSI compares OOT distribution to development baseline (10 score quantile bins).
- Thresholds (rule-of-thumb): <0.1 stable (green), 0.1–0.25 investigate (amber), >=0.25 material shift (red).
- Both score PSI and feature PSI reported.
