"""Loading the trained model + scoring + explanations (TreeSHAP via XGBoost)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from .features import engineer, LABELS

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


class CreditModel:
    def __init__(self):
        art = joblib.load(MODELS / "credit_model.joblib")
        self.booster: xgb.Booster = xgb.Booster()
        self.booster.load_model(str(MODELS / "xgb_model.json"))
        self.feature_names = art["feature_names"]
        self.grade_rate_median = art["grade_rate_median"]
        self.calib_a, self.calib_b = art["calib"]
        self.threshold = art["threshold"]
        self.band_edges = art["band_edges"]          # [low<, moderate<, high<]
        self.metrics = json.loads((MODELS / "metrics.json").read_text())

    # ---- scoring -------------------------------------------------------
    def _matrix(self, raw: pd.DataFrame) -> pd.DataFrame:
        return engineer(raw, self.grade_rate_median)[self.feature_names]

    def _margin(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(xgb.DMatrix(X), output_margin=True)

    def _pd(self, margin: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.calib_a * margin + self.calib_b)))

    def predict_pd(self, raw: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of default."""
        return self._pd(self._margin(self._matrix(raw)))

    # ---- decision policy ----------------------------------------------
    def decision(self, p: float):
        lo, mid, hi = self.band_edges
        if p < lo:
            return "Approve", "Low risk"
        if p < mid:
            return "Approve with conditions", "Moderate risk"
        if p < hi:
            return "Manual review", "High risk"
        return "Decline", "Very high risk"

    # ---- explanation ---------------------------------------------------
    def explain(self, raw: pd.DataFrame, top=8):
        """TreeSHAP contributions for ONE applicant (log-odds scale)."""
        X = self._matrix(raw)
        contrib = self.booster.predict(xgb.DMatrix(X), pred_contribs=True)[0]
        base, vals = contrib[-1], contrib[:-1]
        rows = []
        for name, v, x in zip(self.feature_names, vals, X.iloc[0].values):
            rows.append({"feature": name, "label": LABELS.get(name, name),
                         "shap": float(v), "value": float(x)})
        df = pd.DataFrame(rows)
        # drop one-hot "0" rows (e.g. "Home: Own" when applicant is a renter) – they add noise
        df = df[~(df.feature.str.startswith(("home_", "intent_")) & (df.value == 0))]
        df = df.reindex(df.shap.abs().sort_values(ascending=False).index).head(top)
        return df.reset_index(drop=True), float(base)

    def global_importance(self):
        return self.metrics["importance"]
