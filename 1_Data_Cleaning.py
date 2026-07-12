import streamlit as st
import pandas as pd
from utils import load_raw, load_clean

st.set_page_config(page_title="Data Cleaning | cartIQ", page_icon="🧹", layout="wide")
st.title("🧹 Tab 1 — Data Cleaning")

raw = load_raw()
clean, log = load_clean()

st.markdown(
    "Every fix below is shown as an explicit before/after comparison. Nothing is imputed or "
    "standardized silently."
)

for entry in log:
    with st.expander(f"**{entry['step']}**", expanded=False):
        st.write(entry["detail"])
        if entry["before"] is not None and isinstance(entry["before"], dict):
            c1, c2 = st.columns(2)
            with c1:
                st.caption("Before")
                st.dataframe(pd.Series(entry["before"], name="count").sort_values(ascending=False))
            with c2:
                st.caption("After")
                st.dataframe(pd.Series(entry["after"], name="count").sort_values(ascending=False))
        elif entry["before"] is not None:
            c1, c2 = st.columns(2)
            c1.metric("Missing before", entry["before"])
            c2.metric("Missing after", entry["after"])

st.divider()
st.markdown("### 🔎 Structural Missingness — A Finding, Not a Bug")
free_df = raw[raw["subscription_tier"] == "Free"]
paid_df = raw[raw["subscription_tier"] != "Free"]

c1, c2, c3 = st.columns(3)
c1.metric("Free-tier rows", f"{len(free_df):,}")
c2.metric("`churned` missing (Free)", f"{free_df['churned'].isna().mean()*100:.0f}%")
c3.metric("`churned` missing (Paid)", f"{paid_df['churned'].isna().mean()*100:.0f}%")

st.info(
    "Because Free-tier merchants never subscribed, there's no churn event and no upgrade date to "
    "measure for them — the missingness is a direct, deterministic consequence of `subscription_tier`, "
    "not randomness. Median/mode-imputing these columns would fabricate churn behavior for merchants who "
    "were never at risk of churning in the first place. Elsewhere in this dashboard, churn is analyzed "
    "as a **paid-merchant-only subset** (n = {}), and Free is kept as its own explicit category rather "
    "than silently dropped.".format(len(paid_df))
)

st.divider()
st.markdown("### Raw vs. Cleaned Sample")
c1, c2 = st.columns(2)
with c1:
    st.caption("Raw (first 8 rows, key columns)")
    st.dataframe(raw[["emirate", "merchant_industry", "cart_value_aed", "shopper_engagement_score"]].head(8))
with c2:
    st.caption("Cleaned")
    st.dataframe(clean[["emirate", "merchant_industry", "cart_value_aed", "shopper_engagement_score"]].head(8))

st.download_button(
    "⬇️ Download cleaned dataset (CSV)",
    clean.to_csv(index=False).encode("utf-8"),
    file_name="CartIQ_UAE_Clean.csv",
    mime="text/csv",
)
