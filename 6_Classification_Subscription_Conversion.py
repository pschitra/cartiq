import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from utils import load_clean, CONVERSION_FEATURES, split_num_cat

st.set_page_config(page_title="Classification: Subscription Conversion | cartIQ", page_icon="💳", layout="wide")
st.title("💳 Tab 6 — Classification: Subscription Conversion")

df, _ = load_clean()

st.markdown(
    """
    **Target:** `converted` — derived binary from `subscription_tier` (Free = 0, Basic/Premium = 1).
    This is a **separate business question from cart outcome** — the Tab 4 model is not reused here.

    **Feature set:** `signup_channel`, `referred_friend`, `personalization_score`,
    `num_recovery_channels_used`, `num_recovery_messages_sent`, `shopper_engagement_score`,
    `merchant_industry`, `merchant_size`, `checkout_step_reached`, `response_time_minutes`.

    **Excluded:** `churned`, `days_to_upgrade` — these only exist *after* conversion, so using them to
    predict conversion would be circular.
    """
)

features = CONVERSION_FEATURES
X = df[features].copy()
y = df["converted"]

num_cols, cat_cols = split_num_cat(X, features)

st.caption(f"Class balance — Converted: {y.mean()*100:.1f}% | Free: {(1-y.mean())*100:.1f}% "
           f"(706-ish vs 580-ish split pattern; stratified split used).")

preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

MODELS = {
    "KNN": KNeighborsClassifier(n_neighbors=15),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42),
}

@st.cache_data(show_spinner=True)
def fit_all(_X_train, _y_train, _X_test, _y_test):
    results = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in MODELS.items():
        pipe = Pipeline([("prep", preprocess), ("clf", model)])
        pipe.fit(_X_train, _y_train)
        pred = pipe.predict(_X_test)
        proba = pipe.predict_proba(_X_test)[:, 1]
        cv_scores = cross_validate(pipe, pd.concat([_X_train, _X_test]), pd.concat([_y_train, _y_test]),
                                    cv=skf, scoring=["accuracy", "f1", "roc_auc"])
        results[name] = {
            "pipe": pipe,
            "accuracy": accuracy_score(_y_test, pred),
            "precision": precision_score(_y_test, pred),
            "recall": recall_score(_y_test, pred),
            "f1": f1_score(_y_test, pred),
            "roc_auc": roc_auc_score(_y_test, proba),
            "cv_accuracy_mean": cv_scores["test_accuracy"].mean(),
            "cv_roc_auc_mean": cv_scores["test_roc_auc"].mean(),
            "confusion": confusion_matrix(_y_test, pred),
        }
    return results

results = fit_all(X_train, y_train, X_test, y_test)

st.divider()
st.markdown("### Side-by-side metrics")
metrics_df = pd.DataFrame({
    name: {"Accuracy": r["accuracy"], "Precision": r["precision"], "Recall": r["recall"],
           "F1": r["f1"], "ROC-AUC": r["roc_auc"], "5-fold CV Accuracy": r["cv_accuracy_mean"],
           "5-fold CV ROC-AUC": r["cv_roc_auc_mean"]}
    for name, r in results.items()
}).T
st.dataframe(metrics_df.style.format("{:.3f}").highlight_max(axis=0, color="#d9ead3"))

st.divider()
choice = st.selectbox("Inspect model", list(MODELS.keys()), index=2)
r = results[choice]
c1, c2 = st.columns(2)
with c1:
    cm = r["confusion"]
    fig = ff.create_annotated_heatmap(cm, x=["Predicted Free", "Predicted Converted"],
                                       y=["Actual Free", "Actual Converted"], colorscale="Oranges")
    fig.update_layout(title=f"Confusion matrix — {choice}")
    st.plotly_chart(fig, width="stretch")
with c2:
    st.metric("Accuracy", f"{r['accuracy']:.3f}")
    st.metric("F1", f"{r['f1']:.3f}")
    st.metric("ROC-AUC", f"{r['roc_auc']:.3f}")

if choice in ("Random Forest", "Gradient Boosting"):
    pipe = r["pipe"]
    ohe_names = pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_cols)
    all_names = num_cols + list(ohe_names)
    importances = pipe.named_steps["clf"].feature_importances_
    imp_df = pd.DataFrame({"feature": all_names, "importance": importances}).sort_values("importance", ascending=False).head(15)
    fig = px.bar(imp_df, x="importance", y="feature", orientation="h", title=f"Top 15 features — {choice}",
                 color_discrete_sequence=["#E8874A"])
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, width="stretch")

st.divider()
st.markdown("### Overlap with Tab 4")
st.info(
    "`personalization_score` and `response_time_minutes` appear in **both** the cart-outcome model (Tab 4) "
    "and this conversion model — that overlap is itself a finding worth highlighting: a well-personalized, "
    "fast recovery experience may drive both merchant revenue (recovered carts) and cartIQ's own revenue "
    "(subscription upgrades). `signup_channel` and `referred_friend`, by contrast, are conversion-specific "
    "and have no reason to matter for whether an individual cart gets recovered."
)
