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
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)
from utils import load_merchant_clean, MERCHANT_FEATURES, split_num_cat

st.set_page_config(page_title="Classification: Merchant Success | cartIQ", page_icon="🏆", layout="wide")
st.title("🏆 Tab 11 — Classification: Merchant Success Tier")

df, _ = load_merchant_clean()

st.markdown(
    """
    **Target:** `merchant_success_tier` (High Performer / At Risk)
    **Excluded (leakage):** `gmv_growth_pct` — the tier label is defined from GMV growth, so it
    separates the classes perfectly (AUC = 1.0 alone; see Tab 10's histogram).
    **Excluded (structural):** `days_to_upgrade` — NaN for every Growth-tier merchant; imputing it
    would encode the subscription tier a second time under a numeric disguise.
    """
)

include_gmv = st.checkbox(
    "Include `gmv_growth_pct` (demonstrate the leakage)", value=False,
    help="Turn this on to watch every model hit ~100% accuracy — impressive-looking and "
         "completely meaningless, because the feature is the label under another name.")

features = MERCHANT_FEATURES + (["gmv_growth_pct"] if include_gmv else [])
X = df[features].copy()
y = df["high_performer"]
num_cols, cat_cols = split_num_cat(X, features)

st.caption(f"Class balance — High Performer: {y.mean()*100:.1f}% | At Risk: {(1-y.mean())*100:.1f}% "
           f"(stratified split used). Feature matrix: {len(features)} raw features.")

preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y,
                                                    random_state=42)

MODELS = {
    "KNN": KNeighborsClassifier(n_neighbors=15),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42),
}

MODEL_NOTES = {
    "KNN": "Distance baseline — one-hot encoding the 6 categorical columns puts it in a sparse "
           "space where Euclidean distance degrades (curse of dimensionality).",
    "Decision Tree": "Interpretability baseline; depth capped at 6 to limit single-tree variance.",
    "Random Forest": "Bagged ensemble — averages away the single tree's overfitting and provides "
                     "feature importances to cross-check Tab 10's diagnostics.",
    "Gradient Boosting": "Sequential error-correction; usually strongest on tabular data this "
                         "size, kept honest by 5-fold CV rather than a single split.",
}

@st.cache_data(show_spinner="Training 4 models with 5-fold CV…")
def fit_all(feat_key):
    feats = MERCHANT_FEATURES + (["gmv_growth_pct"] if feat_key == "gmv" else [])
    X_ = df[feats].copy()
    y_ = df["high_performer"]
    n_c, c_c = split_num_cat(X_, feats)
    prep = ColumnTransformer([("num", StandardScaler(), n_c),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), c_c)])
    Xtr, Xte, ytr, yte = train_test_split(X_, y_, test_size=0.25, stratify=y_, random_state=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, model in MODELS.items():
        pipe = Pipeline([("prep", prep), ("clf", model)])
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        proba = pipe.predict_proba(Xte)[:, 1]
        cv = cross_validate(pipe, X_, y_, cv=skf, scoring=["accuracy", "f1", "roc_auc"])
        results[name] = {
            "pipe": pipe, "num_cols": n_c, "cat_cols": c_c,
            "accuracy": accuracy_score(yte, pred),
            "precision": precision_score(yte, pred, zero_division=0),
            "recall": recall_score(yte, pred, zero_division=0),
            "f1": f1_score(yte, pred, zero_division=0),
            "roc_auc": roc_auc_score(yte, proba),
            "cv_accuracy_mean": cv["test_accuracy"].mean(),
            "cv_accuracy_std": cv["test_accuracy"].std(),
            "cv_roc_auc_mean": cv["test_roc_auc"].mean(),
            "confusion": confusion_matrix(yte, pred),
        }
    return results

results = fit_all("gmv" if include_gmv else "no_gmv")

st.divider()
st.markdown("### Side-by-side metrics (all models)")
metrics_df = pd.DataFrame({
    name: {"Accuracy": r["accuracy"], "Precision": r["precision"], "Recall": r["recall"],
           "F1": r["f1"], "ROC-AUC": r["roc_auc"],
           "5-fold CV Accuracy": r["cv_accuracy_mean"], "5-fold CV ROC-AUC": r["cv_roc_auc_mean"]}
    for name, r in results.items()
}).T
st.dataframe(metrics_df.style.format("{:.3f}").highlight_max(axis=0, color="#d9ead3"))
st.caption(
    f"A trivial model predicting the majority class scores ~{max(y.mean(), 1-y.mean())*100:.1f}% "
    "accuracy for free — hence the full metric suite and cross-validation, not accuracy alone."
)
if include_gmv:
    st.error(
        "With `gmv_growth_pct` included, the near-perfect scores above are **not a modeling "
        "achievement** — the feature is the label's own definition. This is what leakage looks "
        "like when it slips through: spectacular metrics, zero business value."
    )

st.divider()
st.markdown("### Inspect a single model")
choice = st.selectbox("Model", list(MODELS.keys()), index=2)
r = results[choice]
st.info(MODEL_NOTES[choice])

c1, c2 = st.columns(2)
with c1:
    cm = r["confusion"]
    fig = ff.create_annotated_heatmap(
        cm, x=["Predicted At Risk", "Predicted High Perf."],
        y=["Actual At Risk", "Actual High Perf."], colorscale="Blues")
    fig.update_layout(title=f"Confusion matrix — {choice}")
    st.plotly_chart(fig, width="stretch")
with c2:
    st.metric("Accuracy", f"{r['accuracy']:.3f}")
    st.metric("F1", f"{r['f1']:.3f}")
    st.metric("ROC-AUC", f"{r['roc_auc']:.3f}")
    st.metric("5-fold CV Accuracy (mean ± std)",
              f"{r['cv_accuracy_mean']:.3f} ± {r['cv_accuracy_std']:.3f}")

if choice in ("Random Forest", "Gradient Boosting"):
    st.markdown("### Feature importance")
    pipe = r["pipe"]
    ohe_names = pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(r["cat_cols"])
    all_names = r["num_cols"] + list(ohe_names)
    importances = pipe.named_steps["clf"].feature_importances_
    imp_df = (pd.DataFrame({"feature": all_names, "importance": importances})
              .sort_values("importance", ascending=False).head(15))
    fig = px.bar(imp_df, x="importance", y="feature", orientation="h",
                 title=f"Top 15 features — {choice}", color_discrete_sequence=["#3A5A9F"])
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Without the leaked GMV column, `checkout_optimizations_deployed` dominates — the one "
        "feature that is a merchant *action* rather than an account attribute. That matters "
        "prescriptively (Tab 9-style): cartIQ can coach At-Risk merchants to deploy "
        "optimizations, but it cannot coach them to 'have more API calls'. The usual caveat "
        "applies — this is observational, so high performers may simply be the kind of "
        "merchants who deploy optimizations, and an A/B test should confirm the lever before "
        "success teams are targeted on it."
    )
