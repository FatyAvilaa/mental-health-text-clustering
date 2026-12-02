"""Discovery analysis: topics vs tone, finer patterns inside the catch-all cluster, sequences, time, speaker types.

Needs the sentence table produced by ``user_analysis.py`` logic (``build_frame``) and the 796-d hybrid vectors.
Writes ``results/discovery.json`` (no message text) and ``results/discovery_topics.npy``.

    python scripts/discovery_analysis.py --project ../Proyecto --corpus path/to/corpus
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mhcluster as m  # noqa: E402
from build_atlas import EMO_ES  # noqa: E402
from user_analysis import build_frame  # noqa: E402

GEN = {"más", "así", "ahora", "hacer", "cosas", "hace", "siempre", "también", "está", "creo", "mismo"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="../Proyecto")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    project, out = Path(a.project), Path(a.out)
    out.mkdir(exist_ok=True)
    model = m.ClusterModel.load(out / "cluster_model.npz")
    df, X = build_frame(project, Path(a.corpus), model)
    E, Emo = m.semantic_block_from_hybrid(X), X[:, 768:]
    k = model.centers.shape[0]

    # 1. topics (what) vs tone (how)
    topics, _ = m.semantic_topics(E)
    np.save(out / "discovery_topics.npy", topics)
    tinfo = m.describe_topics(df["text"].values, df["user"].values, topics)
    for t in tinfo:
        t["keywords"] = [w for w in t["keywords"] if w not in GEN][:10]
        g = df[topics == t["id"]]
        t["case_rate"] = float(g["case"].mean())
        t["clusters"] = {int(c): float(v) for c, v in g["cluster"].value_counts(normalize=True).head(3).items()}
    tone = m.tone_clusters(Emo)
    df["tone"] = tone["labels"]
    emo_names = _emo_names(project)
    tone_info = []
    glob = Emo.mean(0)
    for j in range(tone["k"]):
        sel = tone["labels"] == j
        diff = Emo[sel].mean(0) - glob
        top = np.argsort(-diff)[:3]
        tone_info.append({"id": j, "n": int(sel.sum()), "top_emotions": [emo_names[i] for i in top],
                          "top_diff": [float(diff[i]) for i in top]})
    keep = [t["id"] for t in tinfo if not t["single_user"] and t["n"] >= 40]
    remap = {t: i for i, t in enumerate(keep)}
    tlab = np.array([remap.get(t, -1) for t in topics])
    C, row, lift = m.cross_lift(tlab, tone["labels"], len(keep), tone["k"])

    # 2. finer patterns inside the biggest, catch-all cluster
    big = int(np.bincount(df["cluster"]).argmax())
    sub = m.subcluster(E, (df["cluster"] == big).values)

    # 3. sequences and time
    msgs = m.message_level(df)
    cnt, mu, z = m.transition_zscores(msgs, k, max_gap_minutes=60, n_perm=200)
    off = z.copy()
    np.fill_diagonal(off, -np.inf)
    top_idx = np.dstack(np.unravel_index(np.argsort(-off.ravel())[:12], off.shape))[0]
    _, hlift = m.hour_profile(msgs, k)
    dr = m.drift(msgs, k)

    # 4. speaker types
    T = m.user_feature_table(msgs, k)
    ar = m.cluster_users(T)
    sig = m.archetype_signature(ar["Z"], ar["labels"])
    ucase = df.groupby("user")["case"].first().reindex(T.index)
    arch = []
    for i in range(ar["k"]):
        sel = ar["labels"] == i
        arch.append({"id": i, "n": int(sel.sum()), "case_rate": float(ucase[sel].mean()),
                     "signature": dict(zip(ar["columns"], map(float, sig[i])))})

    res = {"big_cluster": big, "topics": tinfo, "kept_topics": keep, "topic_coverage": float((topics >= 0).mean()),
           "tone": {"k": tone["k"], "scores": tone["scores"], "info": tone_info},
           "topic_tone": {"counts": C.tolist(), "lift": lift.tolist()},
           "sub": {"k": sub["k"], "scores": sub["scores"]},
           "transitions": {"counts": cnt.tolist(), "z": z.tolist(), "max_gap_minutes": 60,
                           "top_cross": [[int(i), int(j), float(z[i, j]), int(cnt[i, j])] for i, j in top_idx]},
           "hour_lift": hlift.tolist(),
           "drift": dr.to_dict("records"), "drift_users": int(dr.attrs["users"]),
           "archetypes": {"k": ar["k"], "scores": ar["scores"], "columns": ar["columns"], "items": arch,
                          "xy": ar["xy"].round(3).tolist(), "labels": ar["labels"].tolist(),
                          "explained": ar["explained"], "case": ucase.tolist()}}
    (out / "discovery.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf8")
    print("topics", len(keep), "coverage", res["topic_coverage"], "tone K", tone["k"], "archetypes", ar["k"])


def _emo_names(project: Path):
    labels = list(np.load(project / "embeddings" / "hibrido_train5.npz", allow_pickle=True)["emotion_labels"])
    return [EMO_ES.get(e, e) for e in labels]


if __name__ == "__main__":
    main()
