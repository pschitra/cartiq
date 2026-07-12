import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import r2_score, mean_squared_error

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))
from statsmodels.stats.outliers_influence import variance_inflation_factor
from utils import load_clean, REGRESSION_FEATURES, split_num_cat

st.set_page_config(page_title="Regression: Revenue Recovered | cartIQ", page_icon="📈", layout="wide")
st.title("📈 Tab 5 — Regression: Revenue Recovered")

df, _ = load_clean()

st.markdown(
    """
    **Target:** `revenue_recovered_aed` (continuous — the granular version of `cart_outcome`)
    **Feature set:** same process/engagement variables as Tab 4, **minus** `cart_outcome`,
    `items_recovered_count`, and `predicted_recovery_score` — all three are co-outcomes of the same
    underlying recovery success, not independent predictors; including any of them reintroduces leakage
    in reverse.
    """
)

features = REGRESSION_FEATURES
target = "revenue_recovered_aed"
X = df[features].copy()
y = df[target]

num_cols, cat_cols = split_num_cat(X, features)

# --- VIF diagnostic on the numeric engagement-volume features ---
st.divider()
st.markdown("### Pre-modeling diagnostic: Variance Inflation Factor (VIF)")
st.write(
    "`num_recovery_messages_sent`, `num_recovery_channels_used`, and `site_visits_before_abandon` are "
    "all engagement-volume proxies and are likely correlated with each other. This VIF result is the "
    "actual justification for regularization below, rather than applying Ridge/Lasso/ElasticNet as a "
    "checklist."
)
vif_df = X[num_cols].copy()
vif_df = vif_df.assign(const=1)
vif_data = pd.DataFrame({
    "feature": num_cols,
    "VIF": [variance_inflation_factor(vif_df.values, i) for i in range(len(num_cols))],
}).sort_values("VIF", ascending=False)
fig = px.bar(vif_data, x="VIF", y="feature", orientation="h", title="VIF by numeric feature",
             color_discrete_sequence=["#E8874A"])
fig.add_vline(x=5, line_dash="dash", line_color="#6B7280", annotation_text="VIF = 5 (common concern threshold)")
st.plotly_chart(fig, width="stretch")
high_vif = vif_data[vif_data["VIF"] > 5]["feature"].tolist()
if high_vif:
    st.warning(f"Features with VIF > 5 (multicollinearity concern): {', '.join(high_vif)}. "
               f"Plain OLS coefficients on these features are likely to be unstable/inflated in variance — "
               f"this motivates Ridge/Lasso/ElasticNet below rather than trusting OLS coefficients directly.")
else:
    st.info("No features exceed VIF = 5 here; multicollinearity risk is modest but engagement-volume "
            "proxies still correlate meaningfully with each other, so regularization is shown for comparison.")

# --- Model pipeline ---
preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

st.divider()
st.markdown("### Linear Regression (baseline OLS)")
ols_pipe = Pipeline([("prep", preprocess), ("reg", LinearRegression())])
ols_pipe.fit(X_train, y_train)
ols_pred = ols_pipe.predict(X_test)
c1, c2 = st.columns(2)
c1.metric("OLS R²", f"{r2_score(y_test, ols_pred):.3f}")
c2.metric("OLS RMSE", f"AED {rmse(y_test, ols_pred):.1f}")
st.caption(
    "If VIF confirms multicollinearity among the engagement-volume features, OLS coefficients on those "
    "features specifically will show unstable/inflated magnitudes — shown as the motivating problem for "
    "regularization below, not as a general critique of OLS."
)

st.divider()
st.markdown("### Regularization: Ridge / Lasso / Elastic Net")
st.write(
    "- **Ridge** shrinks correlated coefficients together — appropriate if multicollinearity itself is the "
    "main issue, without needing to eliminate any feature.\n"
    "- **Lasso** drives some coefficients to exactly zero — appropriate if automatic feature selection is "
    "also wanted (e.g. if `num_recovery_messages_sent` turns out redundant given `num_recovery_channels_used`).\n"
    "- **Elastic Net** blends both — useful where pure Ridge leaves too many small nonzero coefficients, or "
    "pure Lasso zeroes out too aggressively."
)

alpha = st.slider("Regularization strength (α, log scale)", -3.0, 2.0, 0.0, 0.1,
                   help="Slider is in log10(α); actual α = 10^slider_value, range ≈ 0.001 to 100")
alpha_val = 10 ** alpha
st.caption(f"Current α = {alpha_val:.4f}")

reg_models = {
    "Ridge": Ridge(alpha=alpha_val),
    "Lasso": Lasso(alpha=alpha_val, max_iter=20000),
    "Elastic Net": ElasticNet(alpha=alpha_val, l1_ratio=0.5, max_iter=20000),
}

rows = []
coef_rows = []
for name, model in reg_models.items():
    pipe = Pipeline([("prep", preprocess), ("reg", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    ohe_names = pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_cols)
    all_names = num_cols + list(ohe_names)
    coefs = pipe.named_steps["reg"].coef_
    n_zero = int(np.sum(np.abs(coefs) < 1e-6))
    rows.append({"Model": name, "R²": r2_score(y_test, pred),
                 "RMSE": rmse(y_test, pred),
                 "# coefficients zeroed": n_zero})
    top_idx = np.argsort(-np.abs(coefs))[:15]
    for i in top_idx:
        coef_rows.append({"Model": name, "feature": all_names[i], "coefficient": coefs[i]})

st.dataframe(pd.DataFrame(rows).set_index("Model").style.format({"R²": "{:.3f}", "RMSE": "{:.1f}"}))

coef_df = pd.DataFrame(coef_rows)
fig = px.bar(coef_df, x="coefficient", y="feature", color="Model", orientation="h", barmode="group",
             title=f"Top coefficients at α = {alpha_val:.4f} (log-scale slider above)",
             color_discrete_sequence=["#3A5A9F", "#E8874A", "#6B7280"])
fig.update_layout(height=550, yaxis={"categoryorder": "total ascending"})
st.plotly_chart(fig, width="stretch")

st.divider()
st.markdown("### Coefficient shrinkage as α increases")
alphas_path = np.logspace(-3, 2, 25)
path_rows = []
for a in alphas_path:
    for name, ModelCls in [("Ridge", Ridge), ("Lasso", Lasso)]:
        m = ModelCls(alpha=a, max_iter=20000) if name == "Lasso" else ModelCls(alpha=a)
        pipe = Pipeline([("prep", preprocess), ("reg", m)])
        pipe.fit(X_train, y_train)
        mean_abs_coef = np.mean(np.abs(pipe.named_steps["reg"].coef_))
        path_rows.append({"alpha": a, "model": name, "mean_abs_coefficient": mean_abs_coef})
path_df = pd.DataFrame(path_rows)
fig = px.line(path_df, x="alpha", y="mean_abs_coefficient", color="model", log_x=True,
              title="Mean |coefficient| vs. α — this is where 'why regularization helped or hurt' becomes visual",
              color_discrete_sequence=["#3A5A9F", "#E8874A"])
fig.add_vline(x=alpha_val, line_dash="dash", line_color="black", annotation_text="current α")
st.plotly_chart(fig, width="stretch")
st.caption(
    "As α grows, Ridge coefficients shrink smoothly toward zero (but rarely hit exactly zero), while "
    "Lasso coefficients collapse to exactly zero more abruptly — visually, this is why Lasso performs "
    "feature selection and Ridge does not."
)
