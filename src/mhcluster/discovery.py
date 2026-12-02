"""Open-ended discovery: topics (what is said) apart from tone (how it is said), and how they cross.

The hybrid vector mixes both. Here they are separated:

* **topics**: density-based clustering (UMAP + HDBSCAN, leaf selection) of the semantic block only. Chat
  sentences are short, so most of them form a continuum; what HDBSCAN finds are compact *islands* of
  sentences about the same thing. The rest is labelled ``-1`` (no topic of its own).
* **tone**: K-Means on the emotion block alone.
* :func:`cross_lift` crosses both: which topics carry which tone more often than chance.
"""
from __future__ import annotations

import numpy as np

from .distances import l2_normalize


def umap_embed(X, n_components: int, n_neighbors: int = 30, min_dist: float = 0.0,
               metric: str = "cosine", seed: int = 42) -> np.ndarray:
    import umap

    return umap.UMAP(n_neighbors=n_neighbors, n_components=n_components, min_dist=min_dist,
                     metric=metric, random_state=seed).fit_transform(X).astype(np.float32)


def semantic_topics(E: np.ndarray, n_components: int = 8, n_neighbors: int = 30, min_cluster_size: int = 40,
                    min_samples: int = 5, seed: int = 42):
    """Topic islands of a semantic embedding. Returns ``(labels, Z)``; label ``-1`` = no own topic."""
    from sklearn.cluster import HDBSCAN

    Z = umap_embed(l2_normalize(np.asarray(E, dtype=np.float32)), n_components, n_neighbors, 0.0, "cosine", seed)
    labels = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                     cluster_selection_method="leaf").fit_predict(Z)
    return labels, Z


def tone_clusters(Emo: np.ndarray, k_range=range(4, 11), seed: int = 0, sample: int = 6000):
    """K-Means (cosine) on the emotion block. K is the best sampled Silhouette in ``k_range``."""
    from sklearn.metrics import silhouette_score

    from .kmeans import KMeansCustom

    Emo = l2_normalize(np.asarray(Emo, dtype=np.float32))
    rs = np.random.RandomState(seed)
    idx = rs.choice(len(Emo), min(sample, len(Emo)), replace=False)
    best, scores = None, []
    for k in k_range:
        km = KMeansCustom(n_clusters=k, metric="cosine", n_init=5, random_state=seed, init_method="kmeans++",
                          stop_by="centroid_shift").fit(Emo)
        s = float(silhouette_score(Emo[idx], km.labels_[idx], metric="cosine"))
        scores.append({"k": int(k), "silhouette": s})
        if best is None or s > best[0]:
            best = (s, km)
    return {"labels": best[1].labels_, "centers": best[1].cluster_centers_, "k": int(best[1].k), "scores": scores}


def cross_lift(a, b, ka: int, kb: int):
    """Contingency of two partitions (negative labels ignored).

    Returns ``(counts, row_share, lift)``: ``lift[i, j] = P(b=j | a=i) / P(b=j)``; 1 = as expected.
    """
    a, b = np.asarray(a), np.asarray(b)
    ok = (a >= 0) & (b >= 0)
    C = np.zeros((ka, kb))
    np.add.at(C, (a[ok], b[ok]), 1)
    row = C / np.maximum(C.sum(1, keepdims=True), 1)
    marg = C.sum(0) / max(C.sum(), 1)
    return C, row, row / np.maximum(marg, 1e-12)


def describe_topics(texts, users, labels, top_user_flag: float = 0.25, top: int = 30, min_df: int = 3) -> list[dict]:
    """Size, number of distinct users, weight of the most active user and distinctive words per topic.

    A topic whose sentences come mostly from one user (``top_user_share >= top_user_flag``) is flagged
    ``single_user``: it is a personal repetition (pasted text, a signature...), not a shared pattern.
    """
    import pandas as pd

    from .naming import ctfidf_keywords

    labels = np.asarray(labels)
    k = int(labels.max()) + 1
    ok = labels >= 0
    kw = ctfidf_keywords(np.asarray(texts, dtype=object)[ok], labels[ok], k, top=top, min_df=min_df)
    s = pd.DataFrame({"user": np.asarray(users), "t": labels})
    out = []
    for t in range(k):
        g = s[s["t"] == t]["user"].value_counts()
        share = float(g.iloc[0] / g.sum()) if len(g) else 0.0
        out.append({"id": t, "n": int(g.sum()), "users": int(len(g)), "top_user_share": share,
                    "single_user": bool(share >= top_user_flag), "keywords": kw[t]})
    return out


def subcluster(E: np.ndarray, mask, k_range=range(4, 11), seed: int = 0, sample: int = 4000):
    """Re-cluster the sentences selected by ``mask`` (e.g. the catch-all cluster) into finer patterns."""
    from sklearn.metrics import silhouette_score

    from .kmeans import KMeansCustom

    mask = np.asarray(mask, dtype=bool)
    Es = l2_normalize(np.asarray(E, dtype=np.float32)[mask])
    idx = np.random.RandomState(seed).choice(len(Es), min(sample, len(Es)), replace=False)
    best, scores = None, []
    for k in k_range:
        km = KMeansCustom(n_clusters=k, metric="cosine", n_init=5, random_state=seed, init_method="kmeans++",
                          stop_by="centroid_shift").fit(Es)
        s = float(silhouette_score(Es[idx], km.labels_[idx], metric="cosine"))
        scores.append({"k": int(k), "silhouette": s})
        if best is None or s > best[0]:
            best = (s, km)
    labels = np.full(len(mask), -1, dtype=int)
    labels[mask] = best[1].labels_
    return {"labels": labels, "k": int(best[1].k), "scores": scores}
