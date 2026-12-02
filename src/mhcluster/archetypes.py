"""Types of speakers: cluster the *people* by how they use the patterns (no labels involved)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def user_feature_table(msgs: pd.DataFrame, k: int, night=(0, 6)) -> pd.DataFrame:
    """Per user: share of messages in each cluster plus volume, message length and night-time share."""
    share = pd.crosstab(msgs["user"], msgs["cluster"]).reindex(columns=range(k), fill_value=0)
    share = share.div(share.sum(1), axis=0)
    share.columns = [f"c{j}" for j in range(k)]
    g = msgs.groupby("user")
    hour = pd.DatetimeIndex(msgs["date"]).hour
    night_share = pd.Series(((hour >= night[0]) & (hour < night[1])).astype(float), index=msgs.index).groupby(msgs["user"]).mean()
    out = share.copy()
    out["log_messages"] = np.log1p(g.size())
    out["mean_chars"] = g["chars"].mean() if "chars" in msgs.columns else 0.0
    out["night_share"] = night_share
    return out


def cluster_users(T: pd.DataFrame, k_range=range(4, 9), seed: int = 0) -> dict:
    """K-Means on the standardised feature table; K = best Silhouette in ``k_range``.

    Returns labels, K, scores, the standardised matrix and a 2-D PCA projection for plotting.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    Z = StandardScaler().fit_transform(T.values.astype(float))
    best, scores = None, []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)
        s = float(silhouette_score(Z, km.labels_))
        scores.append({"k": int(k), "silhouette": s})
        if best is None or s > best[0]:
            best = (s, km)
    pca = PCA(n_components=2, random_state=seed).fit(Z)
    return {"labels": best[1].labels_, "k": int(best[1].n_clusters), "scores": scores, "Z": Z,
            "xy": pca.transform(Z), "explained": pca.explained_variance_ratio_.tolist(), "columns": list(T.columns)}


def archetype_signature(Z: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mean standardised value of every feature inside each archetype (``(K, features)``)."""
    labels = np.asarray(labels)
    return np.vstack([Z[labels == a].mean(0) for a in range(labels.max() + 1)])
