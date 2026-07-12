import streamlit as st
import plotly.express as px
import pandas as pd
from utils import load_clean, NUMERIC_COLS

st.set_page_config(page_title="Descriptive Analytics | cartIQ", page_icon="📊", layout="wide")
st.title("📊 Tab 2 — Descriptive Analytics")

df, _ = load_clean()

st.markdown("### Filters")
c1, c2, c3 = st.columns(3)
emirates = c1.multiselect("Emirate", sorted(df["emirate"].unique()), default=list(sorted(df["emirate"].unique())))
industries = c2.multiselect("Merchant industry", sorted(df["merchant_industry"].unique()), default=list(sorted(df["merchant_industry"].unique())))
stages = c3.multiselect("Checkout step reached", sorted(df["checkout_step_reached"].unique()), default=list(sorted(df["checkout_step_reached"].unique())))

fdf = df[df["emirate"].isin(emirates) & df["merchant_industry"].isin(industries) & df["checkout_step_reached"].isin(stages)]
st.caption(f"Showing {len(fdf):,} of {len(df):,} rows after filters")
if len(fdf) == 0:
    st.warning("No rows match the current filters — select at least one value in each filter.")
    st.stop()

st.divider()
st.markdown("### ⚠️ Leakage Finding (Descriptive View)")
st.warning(
    f"`revenue_recovered_aed` averages **AED {fdf.loc[fdf.cart_outcome=='Lost','revenue_recovered_aed'].mean():.1f}** "
    f"for Lost carts vs. **AED {fdf.loc[fdf.cart_outcome=='Recovered','revenue_recovered_aed'].mean():.1f}** for "
    f"Recovered carts — and `items_recovered_count` averages "
    f"**{fdf.loc[fdf.cart_outcome=='Lost','items_recovered_count'].mean():.2f}** vs. "
    f"**{fdf.loc[fdf.cart_outcome=='Recovered','items_recovered_count'].mean():.2f}**. This isn't just a modeling "
    f"footnote — it's a genuine descriptive insight: these two fields are essentially *definitions* of a "
    f"successful recovery, not independent predictors of one."
)

st.divider()
st.markdown("### Cross-tabulations: `cart_outcome` vs. key categoricals")
cross_vars = st.multiselect(
    "Choose variables to cross-tabulate against cart_outcome",
    ["merchant_industry", "checkout_step_reached", "payment_method_offered", "device_type",
     "subscription_tier", "customer_type", "discount_offered", "channel_match_quality", "traffic_source"],
    default=["checkout_step_reached", "payment_method_offered", "subscription_tier"],
)
for var in cross_vars:
    ct = pd.crosstab(fdf[var], fdf["cart_outcome"], normalize="index") * 100
    fig = px.bar(ct, barmode="stack", title=f"cart_outcome rate by {var} (%)",
                 color_discrete_sequence=["#E8874A", "#3A5A9F"])
    fig.update_layout(yaxis_title="% of rows", xaxis_title=var)
    st.plotly_chart(fig, width="stretch")

st.divider()
st.markdown("### Correlation Heatmap — Numeric Features")
corr = fdf[NUMERIC_COLS].corr()
fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                 title="Correlation matrix")
fig.update_layout(height=650)
st.plotly_chart(fig, width="stretch")
st.caption(
    "Note the very high correlation between `revenue_recovered_aed` and `items_recovered_count` "
    "(the leakage pair), and the moderate correlation between `predicted_recovery_score` and "
    "`revenue_recovered_aed` (the borderline co-outcome discussed in Tab 4)."
)
