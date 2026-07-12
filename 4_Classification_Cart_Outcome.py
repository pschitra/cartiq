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
from utils import load_clean, CLASSIFICATION_FEATURES, split_num_cat

st.set_page_config(page_title="Classification: Cart Outcome | cartIQ", page_icon="🎯", layout="wide")
st.title("🎯 Tab 4 — Classification: Cart Outcome")

df, _ = load_clean()

st.markdown(
    """
    **Target:** `cart_outcome` (Recovered / Lost)
    **Excluded (leakage):** `items_recovered_count`, `revenue_recovered_aed` — see the Tab 1/2 leakage callouts.
    """
)

include_prs = st.checkbox(
    "Include `predicted_recovery_score` as a feature (borderline co-outcome)",
    value=False,
    help="predicted_recovery_score correlates ~0.77 with revenue_recovered_aed and may be computed "
         "*during or after* the recovery attempt rather than purely beforehand — it could be a co-outcome "
         "rather than a true leading predictor. Toggle this to see how much it changes model performance; "
         "we deliberately don't resolve the ambiguity for you.",
)

features = CLASSIFICATION_FEATURES + (["predicted_recovery_score"] if include_prs else [])
target = "cart_outcome"

X = df[features].copy()
y = (df[target] == "Recovered").astype(int)

num_cols, cat_cols = split_num_cat(X, features)

st.caption(f"Class balance — Recovered: {y.mean()*100:.1f}% | Lost: {(1-y.mean())*100:.1f}% "
           f"(mildly imbalanced; stratified split used).")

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

MODEL_NOTES = {
    "KNN": "Baseline distance-based method. Expected to underperform here: one-hot encoding 8+ "
           "category columns creates a high-dimensional sparse space where Euclidean distance becomes "
           "less meaningful (curse of dimensionality).",
    "Decision Tree": "Interpretable, handles mixed data natively, but a single tree is prone to "
                      "overfitting variance. Used here as an interpretability baseline against the ensembles.",
    "Random Forest": "Ensemble averaging over many trees should reduce the single Decision Tree's "
                      "overfitting variance and typically outperforms it, while still giving feature importance.",
    "Gradient Boosting": "Sequentially corrects prior errors, often the best raw accuracy on tabular data "
                          "this size — but with only ~1,500 rows and default-ish settings it risks overfitting "
                          "without cross-validation, which is why 5-fold CV is reported below rather than a "
                          "single train/test split.",
}

@st.cache_data(show_spinner=True)
def fit_all(_X_train, _y_train, _X_test, _y_test, feat_key):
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
            "cv_accuracy_std": cv_scores["test_accuracy"].std(),
            "cv_f1_mean": cv_scores["test_f1"].mean(),
            "cv_roc_auc_mean": cv_scores["test_roc_auc"].mean(),
            "confusion": confusion_matrix(_y_test, pred),
        }
    return results

results = fit_all(X_train, y_train, X_test, y_test, "prs" if include_prs else "no_prs")

st.divider()
st.markdown("### Side-by-side metrics (all models, not just the winner)")
metrics_df = pd.DataFrame({
    name: {
        "Accuracy": r["accuracy"], "Precision": r["precision"], "Recall": r["recall"],
        "F1": r["f1"], "ROC-AUC": r["roc_auc"],
        "5-fold CV Accuracy": r["cv_accuracy_mean"], "5-fold CV ROC-AUC": r["cv_roc_auc_mean"],
    } for name, r in results.items()
}).T
st.dataframe(metrics_df.style.format("{:.3f}").highlight_max(axis=0, color="#d9ead3"))
st.caption(
    "A trivial model predicting 'Recovered' for everyone would score ~"
    f"{max(y.mean(), 1-y.mean())*100:.1f}% accuracy — that's why Precision/Recall/F1/ROC-AUC are reported "
    "alongside Accuracy, not just Accuracy alone."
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
        cm, x=["Predicted Lost", "Predicted Recovered"], y=["Actual Lost", "Actual Recovered"],
        colorscale="Blues",
    )
    fig.update_layout(title=f"Confusion matrix — {choice}")
    st.plotly_chart(fig, width="stretch")
with c2:
    st.metric("Accuracy", f"{r['accuracy']:.3f}")
    st.metric("F1", f"{r['f1']:.3f}")
    st.metric("ROC-AUC", f"{r['roc_auc']:.3f}")
    st.metric("5-fold CV Accuracy (mean ± std)", f"{r['cv_accuracy_mean']:.3f} ± {r['cv_accuracy_std']:.3f}")

if choice in ("Random Forest", "Gradient Boosting"):
    st.markdown("### Feature importance")
    pipe = r["pipe"]
    ohe_names = pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_cols)
    all_names = num_cols + list(ohe_names)
    importances = pipe.named_steps["clf"].feature_importances_
    imp_df = pd.DataFrame({"feature": all_names, "importance": importances}).sort_values("importance", ascending=False).head(15)
    fig = px.bar(imp_df, x="importance", y="feature", orientation="h", title=f"Top 15 features — {choice}",
                 color_discrete_sequence=["#3A5A9F"])
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Connects back to Tab 3: does the model confirm `personalization_score`, `channel_match_quality`, "
        "and `num_recovery_channels_used` matter, or does something else (e.g. `checkout_step_reached`) "
        "dominate instead?"
    )
