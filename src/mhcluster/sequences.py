"""Time: how the patterns chain, when they appear and how they drift along a person's history.

Everything works at **message** level (one row per message, its dominant cluster): sentences of the same
message share a timestamp and the original sentence order is not reliable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def message_level(df: pd.DataFrame, user_col: str = "user", msg_col: str = "id_message",
                  cluster_col: str = "cluster", time_col: str = "date") -> pd.DataFrame:
    """One row per (user, message): dominant cluster and timestamp, sorted chronologically per user."""
    g = df.groupby([user_col, msg_col], sort=False)
    out = g.agg(cluster=(cluster_col, lambda s: int(s.mode().iat[0])), date=(time_col, "first"),
                chars=("text", lambda s: int(s.str.len().sum())) if "text" in df.columns else (cluster_col, "size")
                ).reset_index()
    return out.sort_values([user_col, "date", msg_col], kind="stable").reset_index(drop=True)


def _pairs(msgs: pd.DataFrame, max_gap_minutes: float | None, user_col: str = "user"):
    u = msgs[user_col].to_numpy()
    c = msgs["cluster"].to_numpy()
    t = msgs["date"].to_numpy().astype("datetime64[s]").astype(np.int64)
    same = u[1:] == u[:-1]
    gap = (t[1:] - t[:-1]) / 60.0
    ok = same if max_gap_minutes is None else same & (gap <= max_gap_minutes)
    return u, c, ok


def transitions(msgs: pd.DataFrame, k: int, max_gap_minutes: float | None = None) -> np.ndarray:
    """``counts[i, j]``: times a message of cluster ``i`` is followed by one of ``j`` (same user)."""
    _, c, ok = _pairs(msgs, max_gap_minutes)
    return np.bincount(c[:-1][ok] * k + c[1:][ok], minlength=k * k).reshape(k, k).astype(float)


def transition_zscores(msgs: pd.DataFrame, k: int, max_gap_minutes: float | None = None,
                       n_perm: int = 200, seed: int = 0):
    """Which transitions happen more (or less) than chance.

    The null model shuffles the cluster labels *within each user* (keeping each person's mix and the
    timestamps), so any structure left is about order, not about who talks about what.
    Returns ``(counts, expected_mean, z)``.
    """
    u, c, ok = _pairs(msgs, max_gap_minutes)
    counts = np.bincount(c[:-1][ok] * k + c[1:][ok], minlength=k * k).reshape(k, k).astype(float)
    rng = np.random.RandomState(seed)
    _, ucode = np.unique(u, return_inverse=True)
    sims = np.zeros((n_perm, k, k))
    for p in range(n_perm):
        order = np.lexsort((rng.random_sample(len(c)), ucode))  # permutes inside each user block
        cp = c[order]
        sims[p] = np.bincount(cp[:-1][ok] * k + cp[1:][ok], minlength=k * k).reshape(k, k)
    mu, sd = sims.mean(0), sims.std(0)
    return counts, mu, (counts - mu) / np.maximum(sd, 1e-9)


def hour_profile(msgs: pd.DataFrame, k: int):
    """``counts[c, h]`` and ``lift[c, h]``: how much more a cluster appears at hour ``h`` than messages
    do in general (1 = as expected). Hours are the timestamps of the corpus, whatever their timezone."""
    h = pd.DatetimeIndex(msgs["date"]).hour.to_numpy()
    C = np.zeros((k, 24))
    np.add.at(C, (msgs["cluster"].to_numpy(), h), 1)
    general = C.sum(0) / C.sum()
    lift = (C / np.maximum(C.sum(1, keepdims=True), 1)) / np.maximum(general, 1e-12)
    return C, lift


def drift(msgs: pd.DataFrame, k: int, min_messages: int = 9) -> pd.DataFrame:
    """Change of each cluster's share between the first and the last third of a user's history.

    Paired over users with at least ``min_messages`` messages; Wilcoxon signed-rank test with
    Benjamini-Hochberg correction over the ``k`` clusters.
    """
    from scipy.stats import wilcoxon

    first, last = [], []
    for _, g in msgs.groupby("user", sort=False):
        if len(g) < min_messages:
            continue
        n = len(g) // 3
        c = g["cluster"].to_numpy()
        first.append(np.bincount(c[:n], minlength=k) / n)
        last.append(np.bincount(c[-n:], minlength=k) / n)
    A, B = np.array(first), np.array(last)
    rows = []
    for j in range(k):
        d = B[:, j] - A[:, j]
        p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)
        rows.append({"cluster": j, "first": float(A[:, j].mean()), "last": float(B[:, j].mean()),
                     "delta": float(d.mean()), "p": p})
    out = pd.DataFrame(rows)
    order = np.argsort(out["p"].values)
    adj = np.empty(k)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, out["p"].values[i] * k / rank)
        adj[i] = prev
    out["p_adj"] = adj
    out.attrs["users"] = len(A)
    return out
