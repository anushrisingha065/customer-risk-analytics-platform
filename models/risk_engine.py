"""
risk_engine.py

Business Risk Engine for InsightIQ.
Computes a deterministic risk score from
the structured business features.
"""

from __future__ import annotations


# ==========================================================
# SCORE MAPPINGS
# ==========================================================

SENTIMENT_SCORE = {
    "positive": 0,
    "neutral": 5,
    "negative": 20,
}

EMOTION_SCORE = {
    "joy": 0,
    "satisfaction": 0,
    "neutral": 5,
    "confusion": 10,
    "disappointment": 15,
    "frustration": 20,
    "anger": 25,
}

INTENT_SCORE = {
    "positive_feedback": 0,
    "general_feedback": 5,
    "information_request": 10,
    "feature_request": 15,
    "complaint": 20,
    "billing_query": 15,
    "technical_support": 25,
    "subscription_change": 25,
    "cancellation": 35,
}

COMPLAINT_SCORE = {
    "other": 0,
    "ui_ux": 5,
    "feature_missing": 10,
    "pricing": 10,
    "performance": 20,
    "login": 15,
    "billing": 15,
    "technical": 25,
    "customer_support": 20,
    "subscription": 25,
}

URGENCY_SCORE = {
    "low": 0,
    "medium": 10,
    "high": 20,
    "critical": 30,
}

BUSINESS_IMPACT_SCORE = {
    "low": 0,
    "medium": 15,
    "high": 30,
}

CUSTOMER_SATISFACTION_SCORE = {
    "satisfied": 0,
    "neutral": 10,
    "unsatisfied": 25,
}


# ==========================================================
# SCORE -> LEVEL
# ==========================================================

def score_to_level(score):

    if score < 25:
        return "Low"

    elif score < 50:
        return "Medium"

    elif score < 75:
        return "High"

    else:
        return "Critical"


# ==========================================================
# COMPUTE RISK
# ==========================================================

def compute_risk(annotation):

    features = annotation["features"]

    score = 0

    score += SENTIMENT_SCORE.get(
        features["sentiment"].lower(),
        0,
    )

    score += EMOTION_SCORE.get(
        features["emotion"].lower(),
        0,
    )

    score += INTENT_SCORE.get(
        features["intent"].lower(),
        0,
    )

    score += COMPLAINT_SCORE.get(
        features["complaint_category"].lower(),
        0,
    )

    score += URGENCY_SCORE.get(
        features["urgency"].lower(),
        0,
    )

    score += BUSINESS_IMPACT_SCORE.get(
        features["business_impact"].lower(),
        0,
    )

    score += CUSTOMER_SATISFACTION_SCORE.get(
        features["customer_satisfaction"].lower(),
        0,
    )

    # Keep score between 0 and 100
    score = min(score, 100)

    return {

        "risk_score": score,

        "risk_level": score_to_level(score),

    }


# ==========================================================
# COLOR
# ==========================================================

def score_to_color(score):

    if score < 25:
        return "#2ECC71"

    elif score < 50:
        return "#F1C40F"

    elif score < 75:
        return "#E67E22"

    return "#E74C3C"


# ==========================================================
# REPORT
# ==========================================================

def build_risk_report(score):

    return {

        "risk_score": round(score, 2),

        "risk_level": score_to_level(score),

        "color": score_to_color(score),

    }