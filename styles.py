import streamlit as st


def load_css():

    st.markdown(
        """
<style>

/* ==========================================================
   GLOBAL
========================================================== */

html,
body,
[class*="css"]{

    font-family: "Inter", sans-serif;

}

.main{

    background-color:#F8FAFC;

}

.block-container{

    padding-top:1.5rem;

    padding-bottom:2rem;

    max-width:1350px;

}

/* ==========================================================
   HEADINGS
========================================================== */

h1{

    color:#0F172A;

    font-weight:700;

}

h2{

    color:#1E293B;

}

h3{

    color:#334155;

}

/* ==========================================================
   BUTTON
========================================================== */

.stButton>button{

    width:100%;

    height:55px;

    border-radius:14px;

    border:none;

    background:#2563EB;

    color:white;

    font-size:18px;

    font-weight:600;

    transition:.3s;

}

.stButton>button:hover{

    background:#1D4ED8;

}

/* ==========================================================
   TEXT AREA
========================================================== */

textarea{

    border-radius:14px !important;

    font-size:16px !important;

}

/* ==========================================================
   SIDEBAR
========================================================== */

section[data-testid="stSidebar"]{

    background:#111827;

}

section[data-testid="stSidebar"] *{

    color:white;

}

/* ==========================================================
   METRICS
========================================================== */

div[data-testid="stMetric"]{

    background:white;

    padding:20px;

    border-radius:16px;

    box-shadow:0px 3px 12px rgba(0,0,0,.08);

}

/* ==========================================================
   INFO BOX
========================================================== */

div[data-testid="stAlert"]{

    border-radius:14px;

}

/* ==========================================================
   HORIZONTAL RULE
========================================================== */

hr{

    margin-top:30px;

    margin-bottom:30px;

}

/* ==========================================================
   SCROLLBAR
========================================================== */

::-webkit-scrollbar{

    width:10px;

}

::-webkit-scrollbar-thumb{

    background:#CBD5E1;

    border-radius:10px;

}

</style>
        """,
        unsafe_allow_html=True,
    )