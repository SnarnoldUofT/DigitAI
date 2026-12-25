
import streamlit as st


def apply_styles():
    st.markdown("""
    <style>

    .block-container {
        max-width: 1500px;
        padding-top: 3rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        letter-spacing: -0.8px;
        font-weight: 650;
    }

    [data-testid="stMetric"] {
        background: #151D2E;
        border: 1px solid #293449;
        border-radius: 14px;
        padding: 22px;
    }

    [data-testid="stMetricValue"] {
        color: #C7D2FE;
        font-weight: 650;
    }

    .stButton > button {
        background: #4F46E5;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 500;
    }

    .stButton > button:hover {
        background: #6366F1;
        color: white;
    }

    hr {
        border-color: #293449;
    }

    .hero-label {
        color: #818CF8;
        font-size: 12px;
        letter-spacing: 2px;
        font-weight: 600;
    }

    .hero-description {
        color: #94A3B8;
        font-size: 17px;
        line-height: 1.7;
        margin-bottom: 25px;
    }

    </style>
    """, unsafe_allow_html=True)
