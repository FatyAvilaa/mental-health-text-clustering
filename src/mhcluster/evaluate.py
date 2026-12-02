"""Evaluate the clusters on held-out data: the test set is assigned to the train centroids.

There is no ground truth for the clusters themselves, so the held-out checks are:

* **Generalisation of the geometry**: Silhouette / Davies-Bouldin on test with the *train* centroids,
  and the mean similarity of each sentence to its centroid (train vs test).
* **Stability of the partition**: share of sentences per cluster in train vs test
  (Jensen-Shannon distance; ~0 means test falls in the clusters in the same proportions).
* **Relation with the task folder** (Ansiedad / Depresion / TCA): contingency table, purity, ARI and NMI.
  Careful: the folder is the *task* the user belongs to, not a diagnosis (every folder mixes cases and
  controls); case vs control is evaluated per user in :mod:`mhcluster.users`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from .metrics import davies_bouldin, silhouette_score
from .model import ClusterModel


def cluster_shares(labels: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(labels, minlength=k) / max(len(labels), 1)


def evaluate_split(model: ClusterModel, X_train: np.ndarray, X_test: np.ndarray,
                   y_train=None, y_test=None, sample_sil: int | None = None, seed: int = 0) -> dict:
    """Assign train and test to the centroids and compute the held-out indicators."""
    k = model.k
    lt, le = model.predict_vectors(X_train), model.predict_vectors(X_test)
    st, se = model.score(X_train).max(axis=1), model.score(X_test).max(axis=1)

    Xe = model._prep(X_test)
    idx = np.arange(len(le))
    if sample_sil and len(idx) > sample_sil:
        idx = np.random.RandomState(seed).choice(len(idx), sample_sil, replace=False)
    metric = model.metric
    res = {
        "k": k,
        "test_silhouette": float(silhouette_score(Xe[idx], le[idx], metric=metric)),
        "test_davies_bouldin": float(davies_bouldin(Xe[idx], le[idx], metric=metric)),
        "mean_sim_train": float(st.mean()), "mean_sim_test": float(se.mean()),
        "share_train": cluster_shares(lt, k), "share_test": cluster_shares(le, k),
        "labels_train": lt, "labels_test": le, "sim_test": se,
    }
    res["js_distance_shares"] = float(jensenshannon(res["share_train"], res["share_test"], base=2))
    res["empty_test_clusters"] = int((np.bincount(le, minlength=k) == 0).sum())

    if y_test is not None:
        res["vs_disorder_test"] = disorder_agreement(le, y_test, k)
    if y_train is not None:
        res["vs_disorder_train"] = disorder_agreement(lt, y_train, k)
    return res


def disorder_agreement(clusters: np.ndarray, disorder, k: int) -> dict:
    """Cluster x disorder table (row-normalised) plus purity / ARI / NMI."""
    disorder = np.asarray(disorder).astype(str)
    table = pd.crosstab(pd.Series(clusters, name="cluster"),
                        pd.Series(disorder, name="disorder")).reindex(range(k), fill_value=0)
    purity = float(table.max(axis=1).sum() / table.values.sum())
    return {"table": table, "table_row_pct": table.div(table.sum(axis=1).replace(0, 1), axis=0),
            "purity": purity, "ari": float(adjusted_rand_score(disorder, clusters)),
            "nmi": float(normalized_mutual_info_score(disorder, clusters))}


def typical_examples(model: ClusterModel, X_test: np.ndarray, texts_test, n_clusters: int | None = None,
                     neighbors: int = 3) -> list[dict]:
    """Per cluster, the test sentence closest to the centroid and its nearest train neighbours."""
    labels = model.predict_vectors(X_test)
    sims = model.score(X_test).max(axis=1)
    counts = np.bincount(labels, minlength=model.k)
    order = np.argsort(-counts)[: n_clusters or model.k]
    out = []
    for c in order:
        members = np.where(labels == c)[0]
        if members.size == 0:
            continue
        q = members[np.argmax(sims[members])]
        _, nn = model.neighbors(X_test[q], n=neighbors, cluster=int(c))
        out.append({"cluster": int(c), "size_test": int(counts[c]), "sim_to_centroid": float(sims[q]),
                    "text": str(texts_test[q]), "neighbors": nn})
    return out
