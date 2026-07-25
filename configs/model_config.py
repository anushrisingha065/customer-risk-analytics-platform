"""
model_config.py

Configuration for ML models.
"""

from __future__ import annotations


# ==========================================================
# TARGET
# ==========================================================

TARGET_COLUMN = "Churn"


# ==========================================================
# CONTINUOUS FEATURES
# ==========================================================

CONTINUOUS_FEATURES = [

    "Account_Age_Days",

    "Daily_Usage_Mins",

    "EngagementScore",

    "UsagePerDay",

    # ---------- Qwen ----------

    "qwen_sentiment_score",

    "qwen_frustration_score",

    "qwen_satisfaction_score",

    "qwen_trust_score",

    "qwen_urgency_score",

    "qwen_business_impact_score",

    "qwen_churn_risk_signal",

]


# ==========================================================
# CATEGORICAL FEATURES
# ==========================================================

CATEGORICAL_FEATURES = [

    "LongTermCustomer",

    "HeavyUser",

    "Login_Frequency_Rarely",

    "Login_Frequency_Weekly",

]