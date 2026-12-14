# Monitoring Plan

## What to monitor
| Metric | Purpose | Threshold / trigger |
|---|---|---|
| Score PSI (monthly/quarterly) | Population shift vs development baseline | <0.1 green; 0.1–0.25 amber; >=0.25 red |
| Feature PSI (key drivers) | Identify source of drift | Same PSI thresholds; investigate top contributors |
| Approval rate | Policy/cutoff impact | +/- 5pp vs expected |
| Bad rate among approved (vintage) | Credit performance | Exceeds expected by material margin |
| KS / Gini (when labels mature) | Discrimination stability | Material drop vs validation/OOT |

## Cadence
- **Weekly:** volumes, approval rate, score distribution.
- **Monthly:** score PSI + key feature PSI; delinquency early-warning.
- **Quarterly:** full stability review, cutoff review, challenger comparison.
- **On trigger (amber/red PSI or bad-rate spike):** root-cause analysis, segment drill-down, consider recalibration/rebuild.

## Escalation actions
- **Green:** continue monitoring.
- **Amber:** investigate driver features/segments; increase monitoring frequency; no immediate model change.
- **Red:** hold/limit exposure if warranted; convene model risk review; recalibrate or rebuild with recent data.

## Current run (demo)
- Score PSI (OOT vs dev): 0.0442 (green).
- Highest feature PSI: credit_utilization_pct 0.060 (green). No amber/red flags in this synthetic run.
