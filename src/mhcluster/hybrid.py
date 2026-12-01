"""Hybrid representation: semantic embedding + emotion probabilities.

Each block is scaled on its own and then weighted per feature so that a block with few
dimensions (28 emotions) is not drowned out by a block with many (768 semantic dimensions)::

    sem  -> L2 per row
    emo  -> z-score per column -> L2 per row
    X    = [ sqrt((1-beta)/d_sem) * sem  |  sqrt(beta/d_emo) * emo ]   (then L2 per row)

The emotion z-score statistics are learned in :meth:`HybridEncoder.fit` (on the training set)
and re-used by :meth:`HybridEncoder.transform`, so test data never influences the scaling.
"""
from __future__ import annotations

import numpy as np

from .distances import l2_normalize


class HybridEncoder:
    def __init__(self, beta: float = 0.5, final_l2: bool = True, clip_z: float | None = None):
        if not 0.0 <= beta <= 1.0:
            raise ValueError("beta must be in [0, 1]")
        self.beta = beta

        self.final_l2 = final_l2
        self.clip_z = clip_z
        self.mu_ = None
        self.std_ = None

    def fit(self, X_emo: np.ndarray) -> "HybridEncoder":
        X_emo = np.asarray(X_emo, dtype=np.float32)
        self.mu_ = X_emo.mean(axis=0, keepdims=True)
        self.std_ = X_emo.std(axis=0, keepdims=True) + 1e-8
        return self

    def transform(self, X_sem: np.ndarray, X_emo: np.ndarray) -> np.ndarray:
        if self.mu_ is None:
            raise RuntimeError("Call fit(X_emo_train) first.")
        X_sem = np.asarray(X_sem, dtype=np.float32)
        X_emo = np.asarray(X_emo, dtype=np.float32)
        if len(X_sem) != len(X_emo):
            raise ValueError("Semantic and emotion blocks must have the same number of rows.")
        sem = l2_normalize(X_sem)
        z = (X_emo - self.mu_) / self.std_
        if self.clip_z is not None:
            z = np.clip(z, -self.clip_z, self.clip_z)
        emo = l2_normalize(z)
        w_sem = np.float32(np.sqrt((1.0 - self.beta) / sem.shape[1]))
        w_emo = np.float32(np.sqrt(self.beta / emo.shape[1]))
        X = np.concatenate([w_sem * sem, w_emo * emo], axis=1).astype(np.float32)
        return l2_normalize(X) if self.final_l2 else X

    def fit_transform(self, X_sem: np.ndarray, X_emo: np.ndarray) -> np.ndarray:
        return self.fit(X_emo).transform(X_sem, X_emo)
