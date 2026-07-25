"""
base.py

Abstract base class for all InsightIQ models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


# ==========================================================
# BASE MODEL
# ==========================================================

class BaseModel(ABC):
    """
    Base interface for all predictive models.
    """

    @abstractmethod
    def fit(self, X, y):
        """
        Train the model.
        """
        pass

    @abstractmethod
    def predict(self, X):
        """
        Predict class labels.
        """
        pass

    @abstractmethod
    def predict_proba(self, X):
        """
        Predict probabilities.
        """
        pass

    @abstractmethod
    def save(self, path: str):
        """
        Save model.
        """
        pass

    @classmethod
    @abstractmethod
    def load(cls, path: str):
        """
        Load model.
        """
        pass