# Credit Scorecard & Monitoring

Build a regulatory-style credit scorecard with a defensible cutoff and a monitoring plan.

## Business Question

Can we build an interpretable scorecard that ranks default risk, set a defensible approval cutoff, and monitor stability over time?

## Approach

- **WOE binning + Information Value (IV)** for feature screening and monotonic binning
- **Logistic regression** scorecard scaled to **300–850** (PDO 20, 50:1 odds at 600)
- **Out-of-time (OOT) validation** (applications from 2025-01-01 onward)
- **Cutoff strategy** (approval/bad-rate trade-off)
- **Population Stability Index (PSI)** for score and feature drift monitoring

## Key Results (synthetic demo dataset)

- 12,000 loan applications (2024-01-01 to 2025-06-23), default rate 18.1%
- Split: development 6,456 / validation 1,614 / out-of-time 3,930

| Sample | AUC | Gini | KS | Avg score |
|---|---:|---:|---:|---:|
| Development | 0.686 | 0.372 | 0.269 | 534.2 |
| Validation | 0.679 | 0.359 | 0.283 | 533.7 |
| Out-of-time | 0.656 | 0.312 | 0.246 | 530.0 |

- **Recommended cutoff:** 580 (higher = lower risk). Validation at 580: 77.1% approval, 12.0% bad rate among approved (vs 16.98% base). OOT at 580: 73.4% approval, 11.5% bad rate among approved.
- **Score PSI (OOT vs dev):** 0.0442 (green / stable). Largest feature drift: `credit_utilization_pct` PSI 0.060 (green).

Top IV features: `bureau_score` (0.191), `credit_utilization_pct` (0.102), `employment_type` (0.082), `home_status` (0.027).

## Visuals

### Score distribution (dev vs out-of-time)
![Score distribution](figures/score_distribution.png)

### ROC curve
![ROC curve](figures/roc_curve.png)

### Population Stability Index
![PSI](figures/psi.png)

### WOE examples
![WOE bureau score](figures/woe_bureau_score.png)
![WOE credit utilization](figures/woe_credit_utilization_pct.png)

## Method

1. **Binning/WOE**: quantile bins (numeric) and category bins (categorical), adjacent-bin merging to enforce monotonic WOE where possible; IV computed per feature.
2. **Model**: logistic regression on WOE-transformed features.
3. **Scaling**: score = offset + factor * ln(odds_good); base score 600 at 50:1 good/bad odds, PDO 20 (points 300–850).
4. **Validation**: time-based development/validation split + out-of-time holdout (>= 2025-01-01).
5. **Cutoff**: evaluated approval/bad-rate trade-off; selected highest-approval cutoff with validation approved bad rate <= 12% (confirm with risk appetite).
6. **Monitoring**: PSI for score and raw features (green <0.1, amber 0.1–0.25, red >=0.25).

Details: `docs/methodology.md`, `reports/monitoring_plan.md`.

## Data

Demo uses **synthetic loan-level data** (`data/loans.csv`, seed `20261204`) with application dates for OOT testing. Replace with real loan data using the same schema to rerun.

```bash
py -3 -m pip install -r requirements.txt
py -3 src/generate_data.py      # optional: regenerate synthetic demo data
py -3 src/build_scorecard.py    # WOE/IV, model, scorecard, cutoff, PSI
```

Schema: `docs/data_dictionary.md`.

## Project Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── data/loans.csv
├── src/
│   ├── generate_data.py
│   └── build_scorecard.py
├── outputs/
│   ├── woe_bins.csv
│   ├── information_value.csv
│   ├── scorecard_points.csv
│   ├── performance.csv
│   ├── cutoff_strategy.csv
│   ├── psi_report.csv
│   ├── psi_score_detail.csv
│   ├── scored_samples.csv
│   ├── metrics_summary.json
│   └── evaluation_summary.md
├── figures/
├── reports/monitoring_plan.md
└── docs/
    ├── data_dictionary.md
    └── methodology.md
```

## Limitations & Next Steps

- Synthetic data; not a lending decision or regulatory submission.
- Single train/OOT split; production scorecards require vintage analysis, reject inference, and governance.
- Monotonic binning is heuristic; manual bin review and constraints may be needed.
- Next steps: calibration checks, stability by vintage, challenger model, and policy-level cutoff simulation (expected loss / margin).
