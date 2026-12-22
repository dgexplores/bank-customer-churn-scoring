# Executive summary — Customer Churn Risk Lab

This portfolio demonstration uses 10,000 historical customer records (20.37% observed churn) to explore classification and model evaluation. It does not make or automate actual banking decisions.

## Evaluation

| Measure | Result |
|---|---:|
| Candidate estimators | 4 |
| Training-only stratified CV ROC-AUC | 0.8612 |
| Held-out ROC-AUC | 0.8677 |
| Decision threshold (training OOF F1) | 0.6744 |
| Held-out precision | 0.6568 |
| Held-out recall | 0.5971 |
| Held-out F1 | 0.6255 |

Gradient Boosting was selected using training folds, then evaluated with a threshold set from out-of-fold training predictions. The held-out split is historical, not an independent external dataset. Model outputs are not calibrated probabilities.

## What the dashboard demonstrates

- Individual inference on fictional profiles and a descriptive view of portfolio scores.
- Observed segment differences (not causal findings).
- Feature importance and partial dependence, with limits clearly identified.
- Model-score changes under hypothetical input variations, not guaranteed effects of interventions.

A real deployment would require independent data, calibration, subgroup and fairness evaluation, privacy review, monitoring, and domain oversight. These results do not establish savings, ROI, or effect of campaigns.
