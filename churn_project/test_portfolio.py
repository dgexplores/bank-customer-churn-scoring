"""Regression checks using the committed, trusted demo artifacts."""
import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from churn_utils import clean_and_normalize_columns, DROP_COLS, TARGET_COL

BASE = Path(__file__).resolve().parent

class ChurnArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(BASE / "outputs/models/best_model.pkl")
        cls.insights = json.loads((BASE / "outputs/metrics/insights.json").read_text())
        cls.threshold = json.loads((BASE / "outputs/models/threshold.json").read_text())
        cls.comparison = pd.read_csv(BASE / "outputs/metrics/model_comparison.csv")
        cls.df = clean_and_normalize_columns(pd.read_csv(BASE / "data/European_Bank.csv"))
        cls.x = cls.df.drop(columns=[TARGET_COL] + DROP_COLS, errors="ignore")
        cls.y = cls.df[TARGET_COL]

    def test_portfolio_scores(self):
        p = self.model.predict_proba(self.x)
        self.assertEqual(p.shape, (10000, 2))
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        np.testing.assert_allclose(p.sum(axis=1), 1)

    def test_selection_and_threshold(self):
        self.assertEqual(self.comparison.loc[self.comparison.CV_ROC_AUC.idxmax(), "Model"], self.insights["best_model"])
        self.assertEqual(self.comparison.Test_ROC_AUC.notna().sum(), 1)
        self.assertEqual(self.threshold["selection"], "out-of-fold training F1")
        self.assertAlmostEqual(self.threshold["threshold"], self.insights["tuned_threshold"])
        self.assertTrue(0 <= self.threshold["threshold"] <= 1)
    
    def test_holdout_metrics_reproduce(self):
        _, x, _, y = train_test_split(self.x, self.y, test_size=.2, random_state=42, stratify=self.y)
        p = self.model.predict_proba(x)[:, 1]
        self.assertAlmostEqual(roc_auc_score(y, p), self.insights["metrics"]["roc_auc"])
        self.assertAlmostEqual(f1_score(y, p >= self.threshold["threshold"]), self.insights["metrics"]["f1_tuned"])

    def test_fictional_single_profile(self):
        data = pd.DataFrame([dict(CreditScore=650, Geography="France", Gender="Female",
             Age=38, Tenure=5, Balance=50000, NumOfProducts=1, HasCrCard=1,
             IsActiveMember=1, EstimatedSalary=100000)])
        score = self.model.predict_proba(data)[0, 1]
        self.assertTrue(0 <= score <= 1)
        self.assertAlmostEqual(score, self.model.predict_proba(data)[0, 1])

    def test_asset_consistency(self):
        self.assertEqual(self.insights["n_customers"], len(self.df))
        self.assertEqual(self.insights["classifiers_evaluated"], len(self.comparison))
        self.assertTrue((BASE / "outputs/figures/pdp_top_features.png").is_file())
        self.assertEqual(bool(self.insights["shap_generated"]), (BASE / "outputs/figures/shap_summary.png").is_file())

if __name__ == "__main__":
    unittest.main()
