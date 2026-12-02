"""From sentences to people: cluster profiles per user and what they say about risk.

A user's *profile* is the share of their sentences that fall in each cluster. It is interpretable
(each coordinate is a named way of speaking) and compact (K numbers), and it can be evaluated
against the case / control label of the user, which the clustering never saw.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def link_sentences(sent: pd.DataFrame, raw: pd.DataFrame, keys=("label", "subset", "id_message")) -> pd.DataFrame:
    """Attach ``subject``, ``case``, ``severity`` and a unique ``user`` key to cleaned sentences.

    ``raw`` is the output of :func:`mhcluster.preprocessing.load_corpus` after
    :func:`mhcluster.preprocessing.attach_gold`. Subject ids repeat across tasks, so the user key is
    ``label/subset/subject``.
    """
    keys = list(keys)
    r = raw.assign(id_message=raw["id_message"].astype(str)).drop_duplicates(keys)
    s = sent.assign(id_message=sent["id_message"].astype(str))
    out = s.merge(r[keys + ["subject", "case", "severity"]], on=keys, how="left")
    out["user"] = out["label"] + "/" + out["subset"] + "/" + out["subject"]
    return out


def cluster_profiles(df: pd.DataFrame, k: int, n_first: int | None = None, user_col: str = "user",
                     cluster_col: str = "cluster", time_col: str | None = "date") -> pd.DataFrame:
    """Share of each user's sentences per cluster (rows sum to 1).

    With ``n_first`` only the user's first ``n_first`` sentences (by ``time_col``) are used, which
    simulates having seen only the beginning of their history (early detection).
    """
    d = df
    if time_col is not None and time_col in d.columns:
        d = d.assign(_row=np.arange(len(d))).sort_values([user_col, time_col, "_row"], kind="stable")
    if n_first is not None:
        d = d.groupby(user_col, sort=False).head(n_first)
    counts = pd.crosstab(d[user_col], d[cluster_col]).reindex(columns=range(k), fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0).sort_index()


def cluster_auc(F: np.ndarray, y: np.ndarray, n_boot: int = 300, seed: int = 0) -> pd.DataFrame:
    """Per-cluster AUC of its share for separating cases from controls, with a bootstrap 95 % CI.

    AUC > 0.5: the cluster is more frequent in cases; < 0.5: more frequent in controls.
    """
    from sklearn.metrics import roc_auc_score

    F, y = np.asarray(F), np.asarray(y).astype(int)
    rng = np.random.RandomState(seed)
    rows = []
    for c in range(F.shape[1]):
        auc = roc_auc_score(y, F[:, c])
        boots = []
        for _ in range(n_boot):
            i = rng.randint(0, len(y), len(y))
            if y[i].min() != y[i].max():
                boots.append(roc_auc_score(y[i], F[i, c]))
        rows.append({"cluster": c, "auc": auc, "lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5)})
    return pd.DataFrame(rows)


def cv_auc(F: np.ndarray, y: np.ndarray, C: float = 0.3, n_splits: int = 5, repeats: int = 5, seed: int = 0) -> dict:
    """Repeated stratified CV AUC of a standardised logistic regression at *user* level.

    Returns the mean and std over repeats and the out-of-fold probabilities of the last repeat.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    F, y = np.asarray(F), np.asarray(y).astype(int)
    aucs, p = [], np.zeros(len(y))
    for r in range(repeats):
        p = np.zeros(len(y))
        for a, b in StratifiedKFold(n_splits, shuffle=True, random_state=seed + r).split(F, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(F[a], y[a])
            p[b] = m.predict_proba(F[b])[:, 1]
        aucs.append(roc_auc_score(y, p))
    return {"mean": float(np.mean(aucs)), "std": float(np.std(aucs)), "oof": p}


def holdout_auc(F_train, y_train, F_test, y_test, C: float = 0.3) -> float:
    """Train on one group of users and score another (e.g. the official Train / Test users)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(F_train, y_train)
    return float(roc_auc_score(y_test, m.predict_proba(F_test)[:, 1]))
