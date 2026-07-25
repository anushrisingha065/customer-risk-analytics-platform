import streamlit as st
import plotly.graph_objects as go


# ==========================================================
# RISK GAUGE
# ==========================================================

def risk_gauge(score: float, level: str):

    score = max(0, min(100, score))

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,

            number={
                "suffix": "/100",
                "font": {"size": 42},
            },

            title={
                "text": f"<b>{level} Risk</b>",
                "font": {"size": 22},
            },

            gauge={

                "axis": {
                    "range": [0, 100],
                },

                "bar": {
                    "color": "#2563EB",
                },

                "steps": [

                    {
                        "range": [0, 25],
                        "color": "#BBF7D0",
                    },

                    {
                        "range": [25, 50],
                        "color": "#FEF08A",
                    },

                    {
                        "range": [50, 75],
                        "color": "#FDBA74",
                    },

                    {
                        "range": [75, 100],
                        "color": "#FCA5A5",
                    },

                ],

            },

        )
    )

    fig.update_layout(

        height=320,

        margin=dict(
            l=20,
            r=20,
            t=40,
            b=20,
        ),

    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ==========================================================
# EXECUTIVE SUMMARY
# ==========================================================

def summary_card(summary: str):

    st.subheader("📄 Executive Summary")

    with st.container(border=True):

        st.write(summary)


# ==========================================================
# RECOMMENDED ACTION
# ==========================================================

def recommendation_card(recommendation: str):

    st.subheader("💡 Recommended Action")

    with st.container(border=True):

        st.success(recommendation)


# ==========================================================
# SIGNAL BADGE
# ==========================================================

def signal_badge(

    title: str,

    value: str,

    color: str,

):

    with st.container(border=True):

        st.markdown(f"**{title}**")

        st.write(value)