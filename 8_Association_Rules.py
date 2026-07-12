import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from utils import load_clean, ASSOCIATION_CATEGORICALS

st.set_page_config(page_title="Association Rules | cartIQ", page_icon="🔗", layout="wide")
st.title("🔗 Tab 8 — Association Rule Mining")

df, _ = load_clean()

st.markdown(
    f"""
    **Feature set (categorical only):** {', '.join(f'`{c}`' for c in ASSOCIATION_CATEGORICALS)},
    plus binned `cart_value_aed` and `months_active` as pseudo-items.

    **Apriori over FP-Growth:** with only ~14 categorical items and 1,500 transactions, Apriori's
    candidate-generation cost is manageable and its rules are more directly interpretable for a business
    audience. FP-Growth would matter more at larger item-set scale — stated explicitly rather than picked
    arbitrarily.
    """
)

# Bin continuous vars into pseudo-items
work = df.copy()
work["cart_value_band"] = pd.cut(
    work["cart_value_aed"], bins=[0, 100, 250, 500, np.inf],
    labels=["cart_value:0-100", "cart_value:100-250", "cart_value:250-500", "cart_value:500+"]
)
work["months_active_band"] = pd.cut(
    work["months_active"], bins=[0, 6, 12, 18, 25],
    labels=["tenure:0-6mo", "tenure:6-12mo", "tenure:12-18mo", "tenure:18-24mo"]
)

item_cols = ASSOCIATION_CATEGORICALS + ["cart_value_band", "months_active_band"]
transactions = work[item_cols].astype(str).apply(
    lambda row: [f"{col}={val}" for col, val in zip(item_cols, row)], axis=1
).tolist()

te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
te_df = pd.DataFrame(te_ary, columns=te.columns_)

st.divider()
c1, c2 = st.columns(2)
min_support = c1.slider("Minimum support", 0.01, 0.5, 0.05, 0.01)
min_confidence = c2.slider("Minimum confidence", 0.1, 1.0, 0.5, 0.05)

@st.cache_data
def mine_rules(_te_df, min_support, min_confidence):
    freq = apriori(_te_df, min_support=min_support, use_colnames=True)
    if freq.empty:
        return pd.DataFrame()
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    rules["antecedents_str"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules["consequents_str"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
    return rules

rules = mine_rules(te_df, min_support, min_confidence)

if rules.empty:
    st.warning("No rules found at these thresholds — try lowering minimum support or confidence.")
else:
    st.markdown(f"### {len(rules):,} rules found")
    display_cols = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    sort_by = st.selectbox("Sort by", ["lift", "confidence", "support"], index=0)
    rules_sorted = rules.sort_values(sort_by, ascending=False)
    st.dataframe(
        rules_sorted[display_cols].rename(columns={
            "antecedents_str": "If (antecedent)", "consequents_str": "Then (consequent)"
        }).head(200).style.format({"support": "{:.3f}", "confidence": "{:.3f}", "lift": "{:.2f}"})
    )

    st.divider()
    st.markdown("### Rule network — bubble size = lift")
    top_rules = rules_sorted.head(40).copy()
    top_rules["rule_id"] = range(len(top_rules))
    fig = px.scatter(
        top_rules, x="support", y="confidence", size="lift", color="lift",
        hover_data={"antecedents_str": True, "consequents_str": True, "lift": ":.2f"},
        title="Rules: support (x) vs. confidence (y), bubble size/color = lift",
        color_continuous_scale="Oranges",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Look for rules involving `cart_outcome=Lost` with high lift — e.g. a specific "
        "`checkout_step_reached` + `payment_method_offered` combination — these are the explorable, "
        "business-relevant patterns this tab exists to surface, rather than a static list."
    )

    st.divider()
    st.markdown("### Rules ending in `cart_outcome=Lost` or `cart_outcome=Recovered`")
    outcome_rules = rules_sorted[
        rules_sorted["consequents_str"].str.contains("cart_outcome")
    ]
    st.dataframe(
        outcome_rules[display_cols].rename(columns={
            "antecedents_str": "If (antecedent)", "consequents_str": "Then (consequent)"
        }).head(30).style.format({"support": "{:.3f}", "confidence": "{:.3f}", "lift": "{:.2f}"})
    )
