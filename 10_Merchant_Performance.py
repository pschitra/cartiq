import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from utils import load_merchant_raw, load_merchant_clean, MERCHANT_NUMERIC

st.set_page_config(page_title="Merchant Performance | cartIQ", page_icon="🏪", layout="wide")
st.title("🏪 Tab 10 — Merchant Performance Overview")

raw = load_merchant_raw()
df, log = load_merchant_clean()

st.markdown(
    """
    A second dataset joins the analysis: **`cartiq_merchant_perf_clean.csv`** — 1,420 merchant
    accounts × 21 columns covering platform integration, region, subscription tier, usage volume,
    GMV growth, satisfaction, and a binary `merchant_success_tier` label (High Performer / At Risk).
    Despite the *_clean* filename it still carried real issues — documented below with the same
    before/after discipline as Tab 1.
    """
)

# ---------------------------------------------------------------- cleaning log
st.markdown("### Cleaning log")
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

# ---------------------------------------------------------------- KPIs
hp = df["high_performer"].mean()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Merchants", f"{len(df):,}")
c2.metric("High Performers", f"{df['high_performer'].sum():,}", f"{hp:.1%} of accounts",
          delta_color="off")
c3.metric("Median GMV growth", f"{df['gmv_growth_pct'].median():.1f}%")
c4.metric("Avg satisfaction (1-5)", f"{df['customer_satisfaction_score'].mean():.2f}")

st.divider()

# ---------------------------------------------------------------- filters
st.markdown("### Success-tier breakdowns")
c1, c2 = st.columns(2)
platforms = c1.multiselect("Platform", sorted(df["platform_integration"].unique()),
                           default=sorted(df["platform_integration"].unique()))
regions = c2.multiselect("Region", sorted(df["region"].unique()),
                         default=sorted(df["region"].unique()))
fdf = df[df["platform_integration"].isin(platforms) & df["region"].isin(regions)]
if len(fdf) == 0:
    st.warning("No merchants match the current filters.")
    st.stop()
st.caption(f"Showing {len(fdf):,} of {len(df):,} merchants")

cross_vars = ["platform_integration", "region", "current_subscription_tier",
              "merchant_size_segment", "tech_stack_complexity", "top_friction_point"]
pick = st.multiselect("Cross-tabulate success tier against", cross_vars,
                      default=["top_friction_point", "current_subscription_tier"])
for var in pick:
    ct = pd.crosstab(fdf[var], fdf["merchant_success_tier"], normalize="index") * 100
    fig = px.bar(ct, barmode="stack", title=f"Success tier by {var} (%)",
                 color_discrete_sequence=["#E8874A", "#3A5A9F"])
    fig.update_layout(yaxis_title="% of merchants", xaxis_title=var)
    st.plotly_chart(fig, width="stretch")

st.divider()

# ---------------------------------------------------------------- the leakage finding
st.markdown("### ⚠️ Leakage finding — `gmv_growth_pct` *is* the label")
fig = px.histogram(df, x="gmv_growth_pct", color="merchant_success_tier", nbins=60,
                   barmode="overlay", opacity=0.7,
                   color_discrete_sequence=["#E8874A", "#3A5A9F"],
                   title="GMV growth by success tier — zero overlap between the classes")
st.plotly_chart(fig, width="stretch")
st.warning(
    "The two tiers separate **perfectly** on `gmv_growth_pct` (AUC = 1.0 using this single "
    "column). That's because the High Performer / At Risk label is *defined from* GMV growth — "
    "it is the label in disguise, exactly like `revenue_recovered_aed` vs `cart_outcome` in the "
    "cart data. Tab 11 therefore excludes it from the classifier's feature set, with a toggle to "
    "demonstrate the artificially perfect (and meaningless) accuracy you get by including it."
)

st.divider()

# ---------------------------------------------------------------- diagnostics
st.markdown("### What actually differs between the tiers?")
c1, c2 = st.columns(2)
with c1:
    fig = px.box(fdf, x="merchant_success_tier", y="checkout_optimizations_deployed",
                 color="merchant_success_tier",
                 color_discrete_sequence=["#E8874A", "#3A5A9F"],
                 title="Checkout optimizations deployed — the strongest honest signal")
    st.plotly_chart(fig, width="stretch")
with c2:
    fig = px.box(fdf, x="merchant_success_tier", y="monthly_ad_spend_usd",
                 color="merchant_success_tier",
                 color_discrete_sequence=["#E8874A", "#3A5A9F"],
                 title="Monthly ad spend (USD)")
    st.plotly_chart(fig, width="stretch")

st.markdown(
    "High performers deploy visibly more **checkout optimizations** — a process lever a merchant "
    "controls — while satisfaction scores and recovered-cart counts barely differ between tiers. "
    "That contrast previews Tab 11's feature-importance result: *actions* separate the tiers, "
    "not account attributes."
)

# ---------------------------------------------------------------- correlation heatmap
st.divider()
st.markdown("### Correlation heatmap — numeric merchant features")
corr = fdf[MERCHANT_NUMERIC].corr()
fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                title="Note checkout_sessions_initiated vs api_calls_count — a near-duplicate volume pair")
fig.update_layout(height=620)
st.plotly_chart(fig, width="stretch")
st.caption(
    "`api_calls_count` and `checkout_sessions_initiated` are near-duplicates (both measure raw "
    "platform volume) — worth remembering when reading Tab 11's feature importances, since "
    "tree ensembles will split credit arbitrarily between them."
)

st.divider()
st.markdown("### Upgrade timing (upgraded tiers only)")
up = df[df["days_to_upgrade"].notna()]
fig = px.box(up, x="current_subscription_tier", y="days_to_upgrade",
             color="current_subscription_tier",
             color_discrete_sequence=["#3A5A9F", "#E8874A"],
             title=f"Days to upgrade — Professional vs Enterprise (n = {len(up):,}; Growth excluded, structural NaN)")
st.plotly_chart(fig, width="stretch")
