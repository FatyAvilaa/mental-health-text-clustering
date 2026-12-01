"""Command line interface: ``mhcluster {preprocess,embed,hybrid,cluster}``."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd


def _preprocess(a):
    from .preprocessing import clean_corpus, group_split, load_corpus

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_corpus(a.corpus)
    clean = group_split(clean_corpus(raw), seed=a.seed)
    clean.to_parquet(out / "corpus_clean.parquet", index=False)
    for s in ("train", "test"):
        clean[clean["split"] == s].reset_index(drop=True).to_parquet(out / f"corpus_clean_{s}.parquet", index=False)
    print(f"raw messages: {len(raw)} | clean sentences: {len(clean)} | "
          f"train: {(clean.split == 'train').sum()} | test: {(clean.split == 'test').sum()}")


def _embed(a):
    from .embeddings import emotion_probabilities, semantic_embeddings

    df = pd.read_parquet(a.input)
    texts = df["text"].astype(str).tolist()
    X_sem = semantic_embeddings(texts)
    X_emo, emo_labels = emotion_probabilities(texts)
    np.savez_compressed(a.out, X_sem=X_sem, X_emo=X_emo, emotion_labels=np.array(emo_labels, dtype=object),
                        sentence=np.array(texts, dtype=object),
                        label=df["label"].astype(str).to_numpy(dtype=object),
                        id_message=df["id_message"].astype(str).to_numpy(dtype=object))
    print(f"saved {a.out}: sem={X_sem.shape} emo={X_emo.shape}")


def _hybrid(a):
    from .hybrid import HybridEncoder

    tr = np.load(a.train, allow_pickle=True)
    enc = HybridEncoder(beta=a.beta).fit(tr["X_emo"])  # statistics from TRAIN only
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, path in (("train", a.train), ("test", a.test)):
        if not path:
            continue
        d = np.load(path, allow_pickle=True)
        meta = {k: d[k] for k in ("sentence", "label", "id_message") if k in d.files}
        X = enc.transform(d["X_sem"], d["X_emo"])
        np.savez_compressed(out / f"hybrid_{name}.npz", X=X, beta=a.beta, **meta)
        print(f"hybrid_{name}: {X.shape}")


def _cluster(a):
    from .kmeans import KMeansCustom
    from .metrics import davies_bouldin, silhouette_score

    X = np.load(a.embeddings, allow_pickle=True)["X"].astype(np.float32)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, models = [], {}
    for k in range(a.k_min, a.k_max + 1):
        t0 = time.time()
        km = KMeansCustom(n_clusters=k, metric="cosine", n_init=a.n_init, init_method="kmeans++",
                          stop_by="centroid_shift", random_state=a.seed).fit(X)
        sil = silhouette_score(X, km.labels_, metric="cosine")
        db = davies_bouldin(X, km.labels_, metric="cosine")
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil, "davies_bouldin": db,
                     "seconds": round(time.time() - t0, 1)})
        models[k] = km
        print(f"K={k:2d} sil={sil:.4f} db={db:.4f} inertia={km.inertia_:.1f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "k_sweep.csv", index=False)
    best_k = a.k if a.k else int(df.loc[df["silhouette"].idxmax(), "k"])
    best = models[best_k]
    np.savez_compressed(out / "kmeans_model.npz", centers=best.cluster_centers_, labels=best.labels_,
                        k=best_k, metric="cosine")
    print(f"selected K={best_k} -> {out / 'kmeans_model.npz'}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="mhcluster", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("preprocess", help="clean corpus and make a grouped, stratified 80/20 split")
    s.add_argument("--corpus", default="corpus")
    s.add_argument("--out", default="data/processed")
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(fn=_preprocess)

    s = sub.add_parser("embed", help="compute semantic + emotion embeddings for a parquet split")
    s.add_argument("--input", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_embed)

    s = sub.add_parser("hybrid", help="build hybrid vectors (scaling fitted on train only)")
    s.add_argument("--train", required=True)
    s.add_argument("--test")
    s.add_argument("--beta", type=float, default=0.5)
    s.add_argument("--out-dir", default="data/hybrid")
    s.set_defaults(fn=_hybrid)

    s = sub.add_parser("cluster", help="sweep K with the custom K-Means and save the chosen model")
    s.add_argument("--embeddings", required=True)
    s.add_argument("--k-min", type=int, default=2)
    s.add_argument("--k-max", type=int, default=17)
    s.add_argument("--k", type=int, help="force K instead of the best Silhouette")
    s.add_argument("--n-init", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out-dir", default="results")
    s.set_defaults(fn=_cluster)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
