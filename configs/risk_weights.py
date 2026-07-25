"""
Business risk scoring weights for InsightIQ.
"""

# ==========================================================
# SENTIMENT
# ==========================================================

SENTIMENT_WEIGHTS = {

    "positive": 0,
    "neutral": 5,
    "negative": 15,

}

# ==========================================================
# EMOTION
# ==========================================================

EMOTION_WEIGHTS = {

    "joy": 0,
    "satisfaction": 0,
    "neutral": 2,
    "confusion": 6,
    "disappointment": 10,
    "frustration": 15,
    "anger": 20,

}

# ==========================================================
# INTENT
# ==========================================================

INTENT_WEIGHTS = {

    "positive_feedback": 0,
    "general_feedback": 3,
    "information_request": 5,
    "feature_request": 8,
    "complaint": 15,
    "billing_query": 18,
    "technical_support": 22,
    "subscription_change": 25,
    "cancellation": 35,

}

# ==========================================================
# CATEGORY
# ==========================================================

CATEGORY_WEIGHTS = {

    "other": 0,
    "ui_ux": 3,
    "feature_missing": 5,
    "pricing": 8,
    "performance": 10,
    "login": 12,
    "billing": 15,
    "technical": 18,
    "customer_support": 20,
    "subscription": 22,

}

# ==========================================================
# URGENCY
# ==========================================================

URGENCY_WEIGHTS = {

    "low": 0,
    "medium": 10,
    "high": 20,
    "critical": 30,

}

# ==========================================================
# BUSINESS IMPACT
# ==========================================================

BUSINESS_IMPACT_WEIGHTS = {

    "low": 0,
    "medium": 10,
    "high": 20,

}

# ==========================================================
# CUSTOMER SATISFACTION
# ==========================================================

CUSTOMER_SATISFACTION_WEIGHTS = {

    "satisfied": 0,
    "neutral": 5,
    "unsatisfied": 15,

}