"""
pygam_model.py

Glass-box regression model using PyGAM.
Predicts Business Risk Score (0-100).
"""

from __future__ import annotations

import joblib
import numpy as np

from pygam import LinearGAM, s, f

from .base import BaseModel


# ==========================================================
# PYGAM MODEL
# ==========================================================

class PyGAMModel(BaseModel):

    def __init__(
        self,
        continuous_features: list[str],
        categorical_features: list[str],
    ):

        self.continuous_features = continuous_features
        self.categorical_features = categorical_features

        self.feature_names = (
            continuous_features +
            categorical_features
        )

        self.model = None

    # ======================================================
    # BUILD MODEL
    # ======================================================

    def _build_model(self):

        terms = []

        # Continuous Features
        for i in range(len(self.continuous_features)):
            terms.append(s(i))

        # Categorical Features
        offset = len(self.continuous_features)

        for i in range(len(self.categorical_features)):
            terms.append(f(offset + i))

        gam_terms = terms[0]

        for term in terms[1:]:
            gam_terms += term

        self.model = LinearGAM(gam_terms)

    # ======================================================
    # FIT
    # ======================================================

    def fit(self, X, y):

        if self.model is None:
            self._build_model()

        self.model.fit(X, y)

    # ======================================================
    # PREDICT RISK SCORE
    # ======================================================

    def predict(self, X):

        predictions = self.model.predict(X)

        predictions = np.clip(
            predictions,
            0,
            100,
        )

        return np.round(predictions, 2)

    # ======================================================
    # REGRESSION "CONFIDENCE"
    # ======================================================

    def predict_proba(self, X):
        """
        PyGAM regression has no probabilities.

        Returning normalized confidence scores
        only for compatibility with the pipeline.
        """

        scores = self.predict(X)

        return scores / 100.0

    # ======================================================
    # PARTIAL DEPENDENCE
    # ======================================================

    def partial_dependence(
        self,
        feature_index: int,
    ):

        return self.model.partial_dependence(
            feature_index
        )

    # ======================================================
    # SAVE
    # ======================================================

    def save(
        self,
        path: str,
    ):

        joblib.dump(
            self.model,
            path,
        )

    # ======================================================
    # LOAD
    # ======================================================

    @classmethod
    def load(
        cls,
        path: str,
    ):

        model = cls([], [])

        model.model = joblib.load(path)

        return model