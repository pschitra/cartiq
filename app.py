"""cartIQ entrypoint - registers all pages explicitly with st.navigation.

Works whether the page files live in the repo root or in a pages/ folder,
so the app is layout-proof.
"""
import os
import streamlit as st

st.set_page_config(page_title="cartIQ Analytics Dashboard", page_icon="🛒",
                   layout="wide", initial_sidebar_state="expanded")


def _find(fname):
    """Locate a page file in the repo root or in pages/ (relative paths)."""
    for cand in (fname, os.path.join("pages", fname)):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(fname)


PAGES = [
    ("Home.py", "Home", "🛒"),
    ("1_Data_Cleaning.py", "Data Cleaning", "🧹"),
    ("2_Descriptive_Analytics.py", "Descriptive Analytics", "📊"),
    ("3_Diagnostic_Analytics.py", "Diagnostic Analytics", "🔍"),
    ("4_Classification_Cart_Outcome.py", "Classification — Cart Outcome", "🎯"),
    ("5_Regression_Revenue_Recovered.py", "Regression — Revenue Recovered", "📈"),
    ("6_Classification_Subscription_Conversion.py", "Classification — Subscription", "💳"),
    ("7_Clustering_Engagement_Segments.py", "Clustering — Segments", "🧩"),
    ("8_Association_Rules.py", "Association Rules", "🔗"),
    ("9_Findings_Recommendations.py", "Findings & Recommendations", "✅"),
    ("10_Merchant_Performance.py", "Merchant Performance", "🏪"),
    ("11_Merchant_Success_Classification.py", "Classification — Merchant Success", "🏆"),
]

pg = st.navigation([st.Page(_find(f), title=t, icon=i, default=(f == "Home.py"))
                    for f, t, i in PAGES])
pg.run()
