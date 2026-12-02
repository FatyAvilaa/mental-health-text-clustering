"""Clusters as new labels: assign unseen sentences to one of the K discovered clusters.

``ClusterModel`` bundles what is needed to classify a new sentence::

    text -> clean_text -> E5 (768) + GoEmotions (28) -> HybridEncoder (train statistics)
         -> nearest centroid (cosine)  ->  cluster id C0..C{K-1}

The centroids come from the custom K-Means fitted on the training set, and the hybrid encoder keeps
the emotion z-score statistics of that same training set, so test data and new sentences land in
exactly the space the centroids live in.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .distances import cosine_sim_matrix, l2_normalize, minkowski_dist_matrix
from .hybrid import HybridEncoder


class ClusterModel:
    def __init__(self, centers: np.ndarray, encoder: HybridEncoder | None = None, metric: str = "cosine"):
        self.centers = np.asarray(centers, dtype=np.float32)
        self.encoder = encoder
        self.metric = metric
        self.k = self.centers.shape[0]
        self.names = [f"C{i}" for i in range(self.k)]
        if metric == "cosine":
            self.centers = l2_normalize(self.centers)
        self._gallery = None  # (X, texts, labels) of the training set, for neighbours

    def set_names(self, names) -> "ClusterModel":
        """Human-readable names for the clusters: a list, or a dict ``{cluster_id: name}``."""
        if isinstance(names, dict):
            names = [names.get(i, names.get(str(i), f"C{i}")) for i in range(self.k)]
        if len(names) != self.k:
            raise ValueError(f"expected {self.k} names, got {len(names)}")
        self.names = [str(n) for n in names]
        return self

    # ------------------------------------------------------------------ construction / persistence
    @classmethod
    def from_kmeans(cls, km, encoder: HybridEncoder | None = None) -> "ClusterModel":
        return cls(km.cluster_centers_, encoder, metric=km.metric)

    @classmethod
    def from_legacy_pickle(cls, pickle_path: str | Path, hybrid_npz: str | Path) -> "ClusterModel":
        """Build a model from the notebook's ``.pkl`` (centers, labels, best_k, metric) and the
        train hybrid ``.npz`` (which stores the train emotion statistics)."""
        with open(pickle_path, "rb") as f:
            saved = pickle.load(f)
        return cls(saved["centers"], HybridEncoder.from_hybrid_npz(hybrid_npz),
                   metric=str(saved.get("metric", "cosine")))

    def save(self, path: str | Path) -> None:
        extra = self.encoder.get_params() if self.encoder is not None else {}
        np.savez_compressed(path, centers=self.centers, metric=self.metric,
                            names=np.array(self.names, dtype=object), **extra)

    @classmethod
    def load(cls, path: str | Path) -> "ClusterModel":
        d = np.load(path, allow_pickle=True)
        enc = None
        if "emo_mu" in d.files:
            enc = HybridEncoder.from_params(d["beta"], d["final_l2"], d["clip_z"], d["emo_mu"], d["emo_std"])
        m = cls(d["centers"], enc, metric=str(d["metric"]))
        if "names" in d.files and len(d["names"]) == m.k:
            m.set_names([str(n) for n in d["names"]])
        return m

    # ------------------------------------------------------------------ assignment on vectors
    def _prep(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return l2_normalize(X) if self.metric == "cosine" else X

    def score(self, X: np.ndarray) -> np.ndarray:
        """``(n, K)`` similarity (cosine) or negative distance (Euclidean) to every centroid."""
        X = self._prep(X)
        if self.metric == "cosine":
            return cosine_sim_matrix(X, self.centers)
        return -minkowski_dist_matrix(X, self.centers, p=2)

    def predict_vectors(self, X: np.ndarray) -> np.ndarray:
        """Cluster id of every hybrid vector (the new label)."""
        return np.argmax(self.score(X), axis=1)

    # ------------------------------------------------------------------ assignment on raw text
    def encode_texts(self, texts: list[str], clean: bool = True, emoji_map: dict | None = None) -> np.ndarray:
        """Raw sentences -> hybrid vectors, using the semantic/emotion models and train statistics."""
        from .embeddings import emotion_probabilities, semantic_embeddings
        from .preprocessing import clean_text

        if self.encoder is None:
            raise RuntimeError("This model has no HybridEncoder; use predict_vectors on ready-made vectors.")
        texts = [clean_text(t, emoji_map) for t in texts] if clean else [str(t) for t in texts]
        sem = semantic_embeddings(texts)
        emo, _ = emotion_probabilities(texts)
        return self.encoder.transform(sem, emo)

    def predict(self, texts: list[str] | str, top: int = 3, **kw) -> list[dict]:
        """Classify new sentences. Returns, per sentence, the cluster, its similarity and the runner-ups."""
        if isinstance(texts, str):
            texts = [texts]
        S = self.score(self.encode_texts(texts, **kw))
        out = []
        for row in S:
            order = np.argsort(-row)[:top]
            out.append({"cluster": int(order[0]), "name": self.names[int(order[0])],
                        "score": float(row[order[0]]),
                        "top": [(int(c), float(row[c])) for c in order]})
        return out

    # ------------------------------------------------------------------ neighbours (interpretation)
    def attach_gallery(self, X_train: np.ndarray, texts_train) -> "ClusterModel":
        """Keep the training vectors and texts so a query can be explained by its nearest neighbours."""
        X = self._prep(X_train)
        self._gallery = (X, np.asarray(texts_train).astype(str), self.predict_vectors(X))
        return self

    def neighbors(self, x: np.ndarray, n: int = 3, cluster: int | None = None):
        """Nearest training sentences (cosine) inside ``cluster`` (default: the query's own cluster)."""
        if self._gallery is None:
            raise RuntimeError("Call attach_gallery(X_train, texts_train) first.")
        Xg, tg, lg = self._gallery
        x = self._prep(np.asarray(x, dtype=np.float32).reshape(1, -1))
        c = int(self.predict_vectors(x)[0]) if cluster is None else int(cluster)
        idx = np.where(lg == c)[0]
        if idx.size == 0:
            return c, []
        sims = (Xg[idx] @ x[0])
        order = np.argsort(-sims)[:n]
        return c, [(int(idx[i]), float(sims[i]), str(tg[idx[i]])) for i in order]
