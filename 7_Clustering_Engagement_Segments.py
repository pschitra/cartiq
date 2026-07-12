import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.cluster.hierarchy import fcluster
from utils import load_clean, CLUSTERING_FEATURES

st.set_page_config(page_title="Clustering: Engagement Segments | cartIQ", page_icon="🧩", layout="wide")
st.title("🧩 Tab 7 — Clustering: Mentee-equivalent Engagement Segments")

df, _ = load_clean()

st.markdown(
    f"""
    **Feature set (behavioral/engagement only, demographics deliberately excluded):**
    {', '.join(f'`{c}`' for c in CLUSTERING_FEATURES)}

    K-Means requires continuous, scaled, Euclidean-meaningful features. Mixing in one-hot categoricals
    (`merchant_industry`, `emirate`) would distort distances. A separate demographic segmentation would
    need a different method (e.g. k-modes or Gower distance) — out of scope here, but named as a limitation.
    """
)

X = df[CLUSTERING_FEATURES].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
st.caption(
    "StandardScaler applied before clustering: `months_active` ranges roughly 1–24 while "
    "`personalization_score` ranges up to ~99 — without scaling, the larger-range feature would dominate "
    "distance calculations."
)

st.divider()
st.markdown("### Elbow method + Silhouette analysis, K = 2 to 15")
k_range = range(2, 16)

@st.cache_data
def compute_elbow_silhouette(_X_scaled):
    inertias, sils = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(_X_scaled)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(_X_scaled, labels))
    return inertias, sils

inertias, sils = compute_elbow_silhouette(X_scaled)

c1, c2 = st.columns(2)
with c1:
    fig = px.line(x=list(k_range), y=inertias, markers=True, title="Elbow method (inertia)")
    fig.update_layout(xaxis_title="K", yaxis_title="Inertia")
    st.plotly_chart(fig, width="stretch")
with c2:
    fig = px.line(x=list(k_range), y=sils, markers=True, title="Silhouette score")
    fig.update_layout(xaxis_title="K", yaxis_title="Silhouette score")
    st.plotly_chart(fig, width="stretch")

best_k_sil = list(k_range)[int(np.argmax(sils))]
st.info(
    f"Elbow and silhouette are used together because elbow alone is often ambiguous. Silhouette peaks at "
    f"**K = {best_k_sil}**. The final K should be chosen where the two roughly agree, not just from the "
    f"elbow's visual kink alone — use the slider below to explore."
)

k_final = st.slider("Choose final K for the analysis below", 2, 15, best_k_sil)

km = KMeans(n_clusters=k_final, n_init=10, random_state=42)
labels = km.fit_predict(X_scaled)
df_clustered = df.copy()
df_clustered["cluster"] = labels.astype(str)

st.divider()
st.markdown("### PCA to 3 components for visualization")
pca = PCA(n_components=3, random_state=42)
pcs = pca.fit_transform(X_scaled)
var_explained = pca.explained_variance_ratio_
st.caption(
    f"Raw {len(CLUSTERING_FEATURES)}-dimensional data can't be plotted directly in 3D. These 3 components "
    f"explain **{var_explained.sum()*100:.1f}%** of total variance "
    f"(PC1: {var_explained[0]*100:.1f}%, PC2: {var_explained[1]*100:.1f}%, PC3: {var_explained[2]*100:.1f}%) "
    f"— stated explicitly so the visualization's fidelity is transparent, not just decorative."
)
pc_df = pd.DataFrame(pcs, columns=["PC1", "PC2", "PC3"])
pc_df["cluster"] = labels.astype(str)
fig = px.scatter_3d(pc_df, x="PC1", y="PC2", z="PC3", color="cluster",
                     title=f"K-Means segments (K={k_final}) projected onto 3 principal components",
                     color_discrete_sequence=px.colors.qualitative.Bold)
st.plotly_chart(fig, width="stretch")

st.divider()
st.markdown("### Cluster profiles")
profile = df_clustered.groupby("cluster")[CLUSTERING_FEATURES].mean().round(1)
st.dataframe(profile)

st.divider()
st.markdown("### Validation: Hierarchical clustering (dendrogram)")
sample_idx = np.random.RandomState(42).choice(len(X_scaled), size=min(200, len(X_scaled)), replace=False)
Z = linkage(X_scaled[sample_idx], method="ward")
fig = go.Figure()
dendro_data = dendrogram(Z, no_plot=True)
for xs, ys in zip(dendro_data["icoord"], dendro_data["dcoord"]):
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#3A5A9F"), showlegend=False))
fig.update_layout(title="Ward-linkage dendrogram (200-row sample, for readability)",
                   xaxis=dict(showticklabels=False), yaxis_title="Distance")
st.plotly_chart(fig, width="stretch")

hier_labels = fcluster(Z, t=k_final, criterion="maxclust")
st.caption(
    f"Cutting the dendrogram at {k_final} clusters gives a segment-size distribution that can be compared "
    f"to K-Means's: {pd.Series(hier_labels).value_counts().sort_index().to_dict()}. If the two methods "
    f"roughly agree on how the sample splits, that strengthens confidence the segments are real rather "
    f"than an artifact of K-Means's spherical-cluster assumption — if they disagree substantially, treat "
    f"the K-Means segments with more caution."
)
