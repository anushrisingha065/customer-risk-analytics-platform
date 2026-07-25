"""
pipeline.py

Complete InsightIQ inference pipeline.

Flow:

Customer Feedback
        │
        ▼
Qwen LLM
        │
        ▼
Structured Annotation
        │
        ▼
Feature Encoder
        │
        ▼
PyGAM Predictor
        │
        ▼
Risk Engine
        │
        ▼
Final Report
"""

from __future__ import annotations

import pandas as pd

from .llm import BusinessLLM
from .feature_encoder import encode_features
from .predictor import Predictor
from .pygam_model import PyGAMModel
from .risk_engine import score_to_level


class InsightIQPipeline:

    def __init__(
        self,
        pygam_model_path: str,
    ):

        print("=" * 70)
        print("Initializing InsightIQ...")
        print("=" * 70)

        # Load LLM
        self.llm = BusinessLLM()

        # Load PyGAM
        pygam_model = PyGAMModel.load(
            pygam_model_path
        )

        self.predictor = Predictor(
            pygam_model
        )

        print("✓ InsightIQ Ready")

    # ======================================================
    # ANALYZE
    # ======================================================

    def analyze(
        self,
        customer_feedback: str,
    ):

        print("\nAnalyzing customer feedback...")

        # -----------------------------
        # Step 1 : LLM
        # -----------------------------
        annotation = self.llm.analyze(
            customer_feedback
        )

        # -----------------------------
        # Step 2 : Feature Encoding
        # -----------------------------
        encoded = encode_features(
            annotation
        )

        feature_df = pd.DataFrame(
            [encoded]
        )

        # -----------------------------
        # Step 3 : Risk Prediction
        # -----------------------------
        prediction = self.predictor.predict_single(
            feature_df
        )

        risk_score = prediction["risk_score"]

        risk_level = score_to_level(
            risk_score
        )

        # -----------------------------
        # Final Response
        # -----------------------------
        result = {

            "executive_summary":
                annotation["executive_summary"],

            "recommended_action":
                annotation["recommended_action"],

            "features":
                annotation["features"],

            "risk_score":
                round(risk_score, 2),

            "risk_level":
                risk_level,

        }

        return result