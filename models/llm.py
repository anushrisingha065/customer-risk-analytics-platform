"""
llm.py

Mock Business Intelligence LLM for demo.

Replace with Qwen/Gemini after the hackathon.
"""

from __future__ import annotations


class BusinessLLM:

    def __init__(self):

        print()
        print("=" * 70)
        print("Loading Demo LLM...")
        print("=" * 70)
        print("✓ Demo LLM Ready")

    # ======================================================
    # ANALYZE
    # ======================================================

    def analyze(
        self,
        customer_text: str,
    ):

        text = customer_text.lower()

        # --------------------------------------------------
        # TECHNICAL
        # --------------------------------------------------

        if any(word in text for word in [
            "crash",
            "error",
            "bug",
            "invoice",
            "upload",
            "broken",
        ]):

            return {

                "executive_summary":

                "Customer is experiencing repeated technical issues and is frustrated. There is a significant risk of churn if the issue is not resolved promptly.",

                "recommended_action":

                "Escalate the issue immediately, assign a technical support engineer, and proactively update the customer until the issue is resolved.",

                "features": {

                    "sentiment": "negative",

                    "emotion": "frustration",

                    "intent": "complaint",

                    "complaint_category": "technical",

                    "urgency": "high",

                    "business_impact": "high",

                    "customer_satisfaction": "unsatisfied",

                }

            }

        # --------------------------------------------------
        # BILLING
        # --------------------------------------------------

        elif any(word in text for word in [

            "payment",

            "refund",

            "billing",

            "charged",

            "subscription",

            "invoice payment",

        ]):

            return {

                "executive_summary":

                "Customer has raised a billing-related concern and requires clarification or resolution.",

                "recommended_action":

                "Review the customer's billing history, verify payment status, and provide a clear explanation or refund if necessary.",

                "features": {

                    "sentiment": "neutral",

                    "emotion": "confusion",

                    "intent": "billing_query",

                    "complaint_category": "billing",

                    "urgency": "medium",

                    "business_impact": "medium",

                    "customer_satisfaction": "neutral",

                }

            }

        # --------------------------------------------------
        # CANCELLATION
        # --------------------------------------------------

        elif any(word in text for word in [

            "cancel",

            "leaving",

            "switching",

            "unsubscribe",

        ]):

            return {

                "executive_summary":

                "Customer has expressed an intention to cancel their subscription, indicating a high churn risk.",

                "recommended_action":

                "Immediately initiate a retention workflow, assign a customer success representative, and offer appropriate incentives if applicable.",

                "features": {

                    "sentiment": "negative",

                    "emotion": "disappointment",

                    "intent": "cancellation",

                    "complaint_category": "subscription",

                    "urgency": "high",

                    "business_impact": "high",

                    "customer_satisfaction": "unsatisfied",

                }

            }

        # --------------------------------------------------
        # FEATURE REQUEST
        # --------------------------------------------------

        elif any(word in text for word in [

            "feature",

            "add",

            "wish",

            "would like",

            "request",

        ]):

            return {

                "executive_summary":

                "Customer has requested additional functionality that could improve product adoption.",

                "recommended_action":

                "Forward the request to the product team for evaluation and keep the customer informed about roadmap updates.",

                "features": {

                    "sentiment": "neutral",

                    "emotion": "neutral",

                    "intent": "feature_request",

                    "complaint_category": "feature_missing",

                    "urgency": "low",

                    "business_impact": "medium",

                    "customer_satisfaction": "neutral",

                }

            }

        # --------------------------------------------------
        # POSITIVE
        # --------------------------------------------------

        elif any(word in text for word in [

            "love",

            "great",

            "awesome",

            "excellent",

            "amazing",

            "thank",

        ]):

            return {

                "executive_summary":

                "Customer has shared positive feedback and is satisfied with the product.",

                "recommended_action":

                "Thank the customer and encourage testimonials, reviews, or referrals.",

                "features": {

                    "sentiment": "positive",

                    "emotion": "joy",

                    "intent": "positive_feedback",

                    "complaint_category": "other",

                    "urgency": "low",

                    "business_impact": "low",

                    "customer_satisfaction": "satisfied",

                }

            }

        # --------------------------------------------------
        # DEFAULT
        # --------------------------------------------------

        return {

            "executive_summary":

            "Customer has shared general feedback that requires further review.",

            "recommended_action":

            "Review the feedback and determine whether follow-up is required.",

            "features": {

                "sentiment": "neutral",

                "emotion": "neutral",

                "intent": "general_feedback",

                "complaint_category": "other",

                "urgency": "low",

                "business_impact": "low",

                "customer_satisfaction": "neutral",

            }

        }