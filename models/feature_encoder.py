"""
feature_encoder.py

Encodes structured Qwen features into numerical features
for the PyGAM model.
"""

from __future__ import annotations


# ==========================================================
# LABEL ENCODINGS
# ==========================================================

SENTIMENT = {

    "positive": 0,
    "neutral": 1,
    "negative": 2,

}

EMOTION = {

    "joy": 0,
    "satisfaction": 1,
    "neutral": 2,
    "confusion": 3,
    "disappointment": 4,
    "frustration": 5,
    "anger": 6,

}

INTENT = {

    "positive_feedback": 0,
    "general_feedback": 1,
    "information_request": 2,
    "feature_request": 3,
    "complaint": 4,
    "billing_query": 5,
    "technical_support": 6,
    "subscription_change": 7,
    "cancellation": 8,

}

COMPLAINT_CATEGORY = {

    "other": 0,
    "ui_ux": 1,
    "feature_missing": 2,
    "pricing": 3,
    "performance": 4,
    "login": 5,
    "billing": 6,
    "technical": 7,
    "customer_support": 8,
    "subscription": 9,

}

URGENCY = {

    "low": 0,
    "medium": 1,
    "high": 2,
    "critical": 3,

}

BUSINESS_IMPACT = {

    "low": 0,
    "medium": 1,
    "high": 2,

}

CUSTOMER_SATISFACTION = {

    "satisfied": 0,
    "neutral": 1,
    "unsatisfied": 2,

}


# ==========================================================
# ENCODE
# ==========================================================

def encode_features(annotation: dict):

    features = annotation["features"]

    return {

        "sentiment":
            SENTIMENT[features["sentiment"]],

        "emotion":
            EMOTION[features["emotion"]],

        "intent":
            INTENT[features["intent"]],

        "complaint_category":
            COMPLAINT_CATEGORY[
                features["complaint_category"]
            ],

        "urgency":
            URGENCY[
                features["urgency"]
            ],

        "business_impact":
            BUSINESS_IMPACT[
                features["business_impact"]
            ],

        "customer_satisfaction":
            CUSTOMER_SATISFACTION[
                features["customer_satisfaction"]
            ],

    }