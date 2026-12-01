import streamlit as st


def apply_theme():

    st.markdown("""
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    [data-testid="stMetric"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 18px;
    }

    [data-testid="stMetricValue"] {
        font-weight: 700;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 9px;
        font-weight: 500;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #334155;
    }

    [data-testid="stDataFrame"] {
        border-radius: 10px;
    }

    .insightiq-header {
        padding: 24px;
        background: linear-gradient(
            120deg, #172554, #1E293B
        );
        border: 1px solid #334155;
        border-radius: 16px;
        margin-bottom: 24px;
    }

    .insightiq-header h1 {
        color: #F8FAFC;
        font-size: 36px;
        margin: 0;
        padding: 0;
    }

    .insightiq-header p {
        color: #CBD5E1;
        font-size: 15px;
        margin-top: 8px;
    }

    </style>
    """, unsafe_allow_html=True)


def render_header():

    st.markdown("""
    <div class="insightiq-header">
        <h1>InsightIQ</h1>
        <p>
            Intelligent Data Cleaning, Analytics,
            Machine Learning &amp; Hybrid AI Platform
        </p>
    </div>
    """, unsafe_allow_html=True)