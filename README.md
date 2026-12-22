# Customer Churn Risk Lab

[Live Streamlit dashboard](https://bank-churn-dashboard-2btj.onrender.com) · [Source pipeline](churn_project/train_pipeline.py) · [Evaluation artifacts](churn_project/outputs/metrics/)

End-to-end machine learning portfolio project: historical bank customer records, reproducible feature engineering, classifier comparison, threshold tuning, and interactive model inference. This is an educational prototype, not a production banking or decision system.

## Interview walkthrough (2 minutes)

1. Open the live dashboard (the free Render instance can take a minute to wake). Select **Score Customer Risk Profile** with the default fictional profile.
2. Open **Portfolio Risk Distribution** to explore scores for the 10,000 historical rows and observed segment rates.
3. Open **Model Explanations** for feature importance and partial dependence; explain why these are associations, not causal findings.
4. Open **What-If Scenario Simulator** and vary activity and product count. Explain the score change without assuming an intervention produces that outcome.
5. Expand **Model methodology and validation**: four estimators compared by training-only 5-fold stratified ROC-AUC. Gradient Boosting was selected (mean CV ROC-AUC 0.861). The classification threshold (0.6744) was selected using out-of-fold training predictions. Held-out ROC-AUC 0.868, F1 0.625, recall 0.597, precision 0.657 at the tuned threshold. The historical split has been used in previous iterations; it is not a new external validation set.

## Reproduce

Python 3.12 is recommended. The model is committed and the web app loads it without retraining or downloading a model in a request.

```sh
cd churn_project
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m unittest -v test_portfolio.py
streamlit run app.py
```

To regenerate artifacts, run `python train_pipeline.py` and then the tests. The default dependency set compares Logistic Regression, Decision Tree, Random Forest and Gradient Boosting. XGBoost and SHAP are optional training extras; the checked-in run did not use either. Optional SHAP is displayed only if regenerated for the selected model.

## Architecture

- `data/European_Bank.csv`: 10,000 historical sample rows (20.37% churn).
- `churn_utils.py`: canonical columns and reusable scikit-learn feature transformer.
- `train_pipeline.py`: stratified train/holdout split, fold-local preprocessing, CV selection, out-of-fold threshold selection, evaluation and asset generation.
- `app.py`: interactive Streamlit UI for scoring, portfolio exploration, model explanation and scenarios.
- `test_portfolio.py`: verifies artifact consistency, selected model and threshold metadata, reproducible held-out metrics, and inference over all 10,000 rows.

The model uses class weighting; its scores are not calibrated probabilities. Portfolio charts include both training and held-out rows and are descriptive. No causal, financial, fairness, live-customer, or production-readiness claim is made. Use fictional profiles for demos only. Production use would need independent validation, calibration, fairness checks, monitoring, privacy controls and domain review.
