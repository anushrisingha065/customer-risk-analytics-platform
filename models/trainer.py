"""
trainer.py

Training pipeline for InsightIQ models.
"""

from __future__ import annotations

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from .pygam_model import PyGAMModel


# ==========================================================
# TRAINER
# ==========================================================

class Trainer:

    def __init__(
        self,
        dataframe: pd.DataFrame,
        target_column: str,
        continuous_features: list[str],
        categorical_features: list[str],
        test_size: float = 0.2,
        random_state: int = 42,
    ):

        self.dataframe = dataframe

        self.target_column = target_column

        self.continuous_features = continuous_features

        self.categorical_features = categorical_features

        self.feature_columns = (
            continuous_features +
            categorical_features
        )

        self.test_size = test_size

        self.random_state = random_state

        self.model = PyGAMModel(
            continuous_features,
            categorical_features,
        )

    # ======================================================
    # TRAIN
    # ======================================================

    def train(self):

        X = self.dataframe[
            self.feature_columns
        ]

        y = self.dataframe[
            self.target_column
        ]

        (
            X_train,
            X_test,
            y_train,
            y_test,
        ) = train_test_split(

            X,

            y,

            test_size=self.test_size,

            random_state=self.random_state,

        )

        print()
        print("=" * 60)
        print("Training PyGAM...")
        print("=" * 60)

        self.model.fit(
            X_train,
            y_train,
        )

        predictions = self.model.predict(
            X_test
        )

        mae = mean_absolute_error(
            y_test,
            predictions,
        )

        mse = mean_squared_error(
            y_test,
            predictions,
        )

        rmse = mse ** 0.5

        r2 = r2_score(
            y_test,
            predictions,
        )

        print()
        print("=" * 60)
        print("Regression Metrics")
        print("=" * 60)
        print(f"MAE  : {mae:.4f}")
        print(f"MSE  : {mse:.4f}")
        print(f"RMSE : {rmse:.4f}")
        print(f"R²   : {r2:.4f}")
        print("=" * 60)

        return {

            "model": self.model,

            "mae": mae,

            "mse": mse,

            "rmse": rmse,

            "r2": r2,

            "X_test": X_test,

            "y_test": y_test,

            "predictions": predictions,

        }

    # ======================================================
    # SAVE
    # ======================================================

    def save_model(
        self,
        path: str,
    ):

        self.model.save(path)