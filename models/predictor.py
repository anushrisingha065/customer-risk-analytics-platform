"""
predictor.py

Inference pipeline for InsightIQ.
"""

from __future__ import annotations

import pandas as pd

from .pygam_model import PyGAMModel


# ==========================================================
# RISK LEVEL
# ==========================================================

def score_to_level(score: float):

    if score <= 25:
        return "Low"

    elif score <= 50:
        return "Medium"

    elif score <= 75:
        return "High"

    else:
        return "Critical"


# ==========================================================
# PREDICTOR
# ==========================================================

class Predictor:

    def __init__(
        self,
        model: PyGAMModel,
    ):

        self.model = model

    # ======================================================
    # PREDICT DATAFRAME
    # ======================================================

    def predict(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:

        scores = self.model.predict(
            dataframe
        )

        results = dataframe.copy()

        results["risk_score"] = scores

        results["risk_level"] = [

            score_to_level(score)

            for score in scores

        ]

        return results

    # ======================================================
    # SINGLE PREDICTION
    # ======================================================

    def predict_single(
        self,
        sample: pd.DataFrame,
    ):

        risk_score = float(
            self.model.predict(sample)[0]
        )

        confidence = float(
            self.model.predict_proba(sample)[0]
        )

        return {

            "risk_score": round(risk_score, 2),

            "risk_level": score_to_level(risk_score),

            "confidence": round(confidence, 3),

        }