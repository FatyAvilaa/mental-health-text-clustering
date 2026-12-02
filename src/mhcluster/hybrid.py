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

from pathlib import Path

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

    # ------------------------------------------------------------------ persistence
    def get_params(self) -> dict:
        """Everything needed to rebuild the encoder: beta, flags and the train z-score statistics."""
        if self.mu_ is None:
            raise RuntimeError("The encoder is not fitted.")
        return {"beta": np.float32(self.beta), "final_l2": np.bool_(self.final_l2),
                "clip_z": np.float32(np.nan if self.clip_z is None else self.clip_z),
                "emo_mu": self.mu_, "emo_std": self.std_}

    @classmethod
    def from_params(cls, beta, final_l2, clip_z, emo_mu, emo_std) -> "HybridEncoder":
        clip = float(clip_z)
        enc = cls(beta=float(beta), final_l2=bool(final_l2), clip_z=None if np.isnan(clip) else clip)
        enc.mu_ = np.asarray(emo_mu, dtype=np.float32).reshape(1, -1)
        enc.std_ = np.asarray(emo_std, dtype=np.float32).reshape(1, -1)
        return enc

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, **self.get_params())

    @classmethod
    def load(cls, path: str | Path) -> "HybridEncoder":
        d = np.load(path, allow_pickle=True)
        return cls.from_params(d["beta"], d["final_l2"], d["clip_z"], d["emo_mu"], d["emo_std"])

    @classmethod
    def from_hybrid_npz(cls, path: str | Path) -> "HybridEncoder":
        """Rebuild the encoder from a hybrid ``.npz`` written by the original notebook.

        Those files store ``goemo_mu``, ``goemo_std``, ``beta``, ``final_l2`` and ``clip_z``, so the
        train-fitted scaling can be recovered without recomputing any embedding.
        """
        d = np.load(path, allow_pickle=True)
        clip = d["clip_z"].item() if "clip_z" in d.files else None
        clip = np.nan if clip in (None, "None") else float(clip)
        final_l2 = bool(d["final_l2"].item()) if "final_l2" in d.files else True
        return cls.from_params(d["beta"], final_l2, clip, d["goemo_mu"], d["goemo_std"])


def semantic_block_from_hybrid(X_hybrid: np.ndarray, d_sem: int = 768) -> np.ndarray:
    """Recover the (L2-normalised) semantic block of an already fused hybrid matrix.

    The semantic part was L2-normalised before weighting, so its direction is preserved exactly.
    The emotion block cannot be recovered this way (its z-score scale is lost in the L2 step):
    recompute those probabilities from the text instead.
    """
    return l2_normalize(np.asarray(X_hybrid, dtype=np.float32)[:, :d_sem])
