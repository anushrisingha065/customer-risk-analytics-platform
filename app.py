import streamlit as st

from styles import load_css

from components import (
    risk_gauge,
    summary_card,
    recommendation_card,
    signal_badge,
)

from models.pipeline import InsightIQPipeline


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(

    page_title="InsightIQ",

    page_icon="📊",

    layout="wide",

)

load_css()


# ==========================================================
# LOAD PIPELINE
# ==========================================================

@st.cache_resource
def load_pipeline():

    return InsightIQPipeline(

        pygam_model_path="models/business_risk_gam.pkl",

    )


pipeline = load_pipeline()


# ==========================================================
# HEADER
# ==========================================================

st.title("📊 InsightIQ")

st.caption(

    "AI-Powered Business Intelligence for Customer Feedback"

)

st.divider()


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.header("InsightIQ")

    st.write(

        """
Analyze customer feedback using:

• LLM-based Business Intelligence

• Explainable Risk Prediction (PyGAM)

• AI-generated Executive Summary

• Recommended Business Actions

        """

    )

    st.divider()

    st.metric(

        "LLM",

        "Qwen 2.5",

    )

    st.metric(

        "Risk Engine",

        "PyGAM",

    )


# ==========================================================
# INPUT
# ==========================================================

st.subheader("Customer Feedback")

feedback = st.text_area(

    "",

    placeholder="Paste customer feedback here...",

    height=220,

)

analyze = st.button(

    "🔍 Analyze Feedback",

    use_container_width=True,

)


# ==========================================================
# ANALYSIS
# ==========================================================

if analyze:

    if feedback.strip() == "":

        st.warning(

            "Please enter customer feedback."

        )

        st.stop()

    with st.spinner(

        "Analyzing customer feedback..."

    ):

        try:

            result = pipeline.analyze(

                feedback

            )

        except Exception as e:

            st.error(

                f"Pipeline Error:\n\n{e}"

            )

            st.stop()

    risk_score = result["risk_score"]

    risk_level = result["risk_level"]

    executive_summary = result["executive_summary"]

    recommendation = result["recommended_action"]

    features = result["features"]

    st.divider()

    # ======================================================
    # TOP ROW
    # ======================================================

    left, right = st.columns(

        [1, 2]

    )

    with left:

        risk_gauge(

            risk_score,

            risk_level,

        )

    with right:

        summary_card(

            executive_summary,

        )

    st.divider()

    # ======================================================
    # RECOMMENDED ACTION
    # ======================================================

    recommendation_card(

        recommendation,

    )

    st.divider()

    # ======================================================
    # BUSINESS SIGNALS
    # ======================================================

    st.subheader(

        "📈 Business Signals"

    )

    c1, c2, c3 = st.columns(3)

    with c1:

        signal_badge(

            "Sentiment",

            features["sentiment"],

            "#E74C3C",

        )

        signal_badge(

            "Emotion",

            features["emotion"],

            "#E67E22",

        )

        signal_badge(

            "Urgency",

            features["urgency"],

            "#F39C12",

        )

    with c2:

        signal_badge(

            "Intent",

            features["intent"],

            "#3498DB",

        )

        signal_badge(

            "Complaint",

            features["complaint_category"],

            "#8E44AD",

        )

    with c3:

        signal_badge(

            "Business Impact",

            features["business_impact"],

            "#C0392B",

        )

        signal_badge(

            "Customer Satisfaction",

            features["customer_satisfaction"],

            "#16A085",

        )

    st.divider()

    st.success(

        "Analysis Completed Successfully ✅"

    )