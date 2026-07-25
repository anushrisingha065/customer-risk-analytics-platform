"""
utils.py

Helper functions for InsightIQ.
"""

from __future__ import annotations


# ==========================================================
# RISK COLOR
# ==========================================================

def risk_color(level: str):

    level = level.lower()

    if level == "low":
        return "#22C55E"

    elif level == "medium":
        return "#EAB308"

    elif level == "high":
        return "#F97316"

    return "#DC2626"


# ==========================================================
# RISK ICON
# ==========================================================

def risk_icon(level: str):

    level = level.lower()

    if level == "low":
        return "🟢"

    elif level == "medium":
        return "🟡"

    elif level == "high":
        return "🟠"

    return "🔴"


# ==========================================================
# FEATURE ICONS
# ==========================================================

FEATURE_ICONS = {

    "Sentiment": "😊",

    "Emotion": "❤️",

    "Intent": "🎯",

    "Complaint": "🛠️",

    "Urgency": "⚡",

    "Business Impact": "📈",

    "Customer Satisfaction": "⭐",

}


# ==========================================================
# FEATURE COLORS
# ==========================================================

FEATURE_COLORS = {

    "Sentiment": "#EF4444",

    "Emotion": "#F97316",

    "Intent": "#2563EB",

    "Complaint": "#8B5CF6",

    "Urgency": "#DC2626",

    "Business Impact": "#EA580C",

    "Customer Satisfaction": "#16A34A",

}