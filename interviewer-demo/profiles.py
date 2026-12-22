"""Run from repository root to score fictional accounts using the trusted project artifact."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

project = Path(__file__).resolve().parents[1] / "churn_project"
sys.path.insert(0, str(project))
model = joblib.load(project / "outputs/models/best_model.pkl")
rows = []
for age in range(20, 81):
    for products in [1, 2, 3]:
        for active in [0, 1]:
            rows.append(dict(CreditScore=650, Geography="Germany", Gender="Female",
                             Age=age, Tenure=4, Balance=105000, NumOfProducts=products,
                             HasCrCard=1, IsActiveMember=active, EstimatedSalary=90000))
scores = model.predict_proba(pd.DataFrame(rows))[:, 1]
lookup = {f"{r['Age']}-{r['NumOfProducts']}-{r['IsActiveMember']}": round(float(score), 6)
          for r, score in zip(rows, scores)}
Path(__file__).with_name("scores.json").write_text(json.dumps(lookup, indent=2))

