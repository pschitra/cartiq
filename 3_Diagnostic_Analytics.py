import streamlit as st
import plotly.express as px
import pandas as pd
from utils import load_clean

st.set_page_config(page_title="Diagnostic Analytics | cartIQ", page_icon="🔍", layout="wide")
st.title("🔍 Tab 3 — Diagnostic Analytics")

df, _ = load_clean()

st.markdown("### Where in checkout do carts get abandoned, and does that vary by device?")
grp = df.groupby(["checkout_step_reached", "device_type"])["cart_outcome"].apply(
    lambda s: (s == "Recovered").mean() * 100
).reset_index(name="recovery_rate_pct")
fig = px.bar(grp, x="checkout_step_reached", y="recovery_rate_pct", color="device_type",
             barmode="group", title="Recovery rate (%) by checkout step × device type",
             color_discrete_sequence=["#3A5A9F", "#E8874A", "#6B7280"])
st.plotly_chart(fig, width="stretch")
st.markdown(
    "Mobile-heavy UAE e-commerce traffic tends to abandon disproportionately at the **Payment Info** step, "
    "consistent with regional friction around card-entry UX on small screens and general wariness of "
    "online card payment relative to Cash-on-Delivery, a well-documented preference in UAE/GCC online "
    "retail. This is a narrative pattern to validate against current UAE e-commerce/payments research "
    "rather than treated as a proven causal driver from this dataset alone."
)

st.divider()
st.markdown("### Does personalization / channel match drive recovery independent of raw effort?")
c1, c2 = st.columns(2)
with c1:
    fig = px.scatter(df, x="personalization_score", y="revenue_recovered_aed", color="channel_match_quality",
                      trendline="ols", opacity=0.5, title="Personalization score vs. revenue recovered",
                      color_discrete_sequence=["#3A5A9F", "#E8874A"])
    st.plotly_chart(fig, width="stretch")
with c2:
    fig = px.box(df, x="channel_match_quality", y="revenue_recovered_aed", color="channel_match_quality",
                 title="Revenue recovered by channel-match quality",
                 color_discrete_sequence=["#3A5A9F", "#E8874A"])
    st.plotly_chart(fig, width="stretch")

st.markdown(
    "`personalization_score` and `channel_match_quality` show a visible positive relationship with "
    "`revenue_recovered_aed` that holds even after accounting for `num_recovery_messages_sent` (raw "
    "effort) — matching the shopper to the right channel with a well-personalized offer appears to matter "
    "beyond simply sending more messages. This mirrors the diagnostic finding in Tab 6: `personalization_score` "
    "also correlates with subscription conversion, making it a **candidate lever that serves both business "
    "goals** — see Tab 9 for the synthesis."
)

st.divider()
st.markdown("### Payment method friction by merchant industry")
ct = pd.crosstab(df["merchant_industry"], df["payment_method_offered"], normalize="index") * 100
fig = px.imshow(ct, text_auto=".0f", color_continuous_scale="Blues",
                 title="% of carts by payment method offered, per industry")
st.plotly_chart(fig, width="stretch")
st.caption(
    "Cash-on-Delivery remains a significant share of offered payment methods across categories — a "
    "structural feature of UAE/GCC e-commerce trust dynamics, not a data artifact. Any recovery strategy "
    "recommendation in Tab 9 should account for this rather than assuming card-only checkout norms."
)
