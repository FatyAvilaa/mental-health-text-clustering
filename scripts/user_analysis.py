"""People, not sentences: what the named clusters say about risk (case vs control).

Needs the notebook artifacts (hybrid .npz + pickle + clean parquets) and the raw corpus folder
(``<corpus>/<Task>/<Train|Trial|Test>/subject*.json`` + ``Gold/gold_a.txt``), e.g. unzipped from
``corpus.zip``::

    python scripts/user_analysis.py --project ../Proyecto --corpus path/to/corpus

Writes ``results/analysis.json`` (consumed by ``scripts/build_atlas.py``), ``results/cluster_model.npz``
(with cluster names) and two figures in ``docs/figures``. No message text is stored in any output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mhcluster import (ClusterModel, cluster_auc, cluster_profiles, ctfidf_keywords, cv_auc,
                       emotion_signature, link_sentences)
from mhcluster.preprocessing import attach_gold, load_corpus
from mhcluster.users import holdout_auc

TASKS = ["Depresion", "TCA", "Ansiedad"]
EARLY_N = [1, 2, 3, 5, 8, 12, 20, 30, 50, 100]


def build_frame(project: Path, corpus: Path, model: ClusterModel):
    """One row per cleaned sentence (train then test) aligned with its hybrid vector."""
    emb = project / "embeddings"
    parts, Xs = [], []
    for split, parq in (("train", "corpus_clean_train.parquet"), ("test", "corpus_clean_test.parquet")):
        d = np.load(emb / ("hibrido_train5.npz" if split == "train" else "hibrido_test.npz"), allow_pickle=True)
        clean = pd.read_parquet(project / "clean_database" / parq)
        idx = np.array([int(u.split("__")[1]) for u in d["row_uid"].astype(str)])
        sub = clean.iloc[idx].reset_index(drop=True)
        assert (sub["id_message"].astype(str).values == np.array([u.split("__")[0] for u in d["row_uid"].astype(str)])).all()
        sub["split"], sub["vec_row"] = split, np.arange(len(sub))
        parts.append(sub)
        Xs.append(d["X"].astype(np.float32))
    df, X = pd.concat(parts, ignore_index=True), np.vstack(Xs)
    raw = attach_gold(load_corpus(corpus), corpus)
    df = link_sentences(df, raw)
    assert df["case"].notna().all(), "some sentences could not be linked to a user"
    df["date"] = pd.to_datetime(df["date"])
    df["cluster"] = model.predict_vectors(X)
    df["sim"] = model.score(X).max(axis=1)
    return df, X


def describe_clusters(df, X, model, names, emotion_labels, d_sem=768):
    k = model.k
    tr = df["split"] == "train"
    kw = ctfidf_keywords(df.loc[tr, "text"], df.loc[tr, "cluster"], k, top=30)
    sig = emotion_signature(X[:, d_sem:], df["cluster"].values, emotion_labels, k)
    base = df.groupby("label")["case"].mean()
    out = []
    for c in range(k):
        g = df[df["cluster"] == c]
        rate = g.groupby("label")["case"].mean()
        out.append({"id": c, **names["clusters"][str(c)], "n": int(len(g)), "share": float(len(g) / len(df)),
                    "users": int(g["user"].nunique()), "mean_chars": float(g["text"].str.len().mean()),
                    "keywords": kw[c], "emotions_high": sig[c]["high"], "emotions_low": sig[c]["low"],
                    "case_rate": {t: float(rate.get(t, np.nan)) for t in TASKS},
                    "lift": {t: float(rate.get(t, np.nan) / base[t]) for t in TASKS}})
    return out


def user_tables(df, X, k):
    """Per task: user ids, case labels, profiles and mean hybrid vectors, in one consistent order."""
    res = {}
    for t in TASKS:
        d = df[df["label"] == t]
        F = cluster_profiles(d, k)
        users = F.index
        y = d.groupby("user")["case"].first().reindex(users).values.astype(int)
        subset = d.groupby("user")["subset"].first().reindex(users).values
        rows = d.groupby("user").indices  # positional indices into d
        Xd = X[d.index.values] if d.index.max() < len(X) else None
        M = np.vstack([Xd[rows[u]].mean(0) for u in users])
        res[t] = {"users": users, "F": F.values, "y": y, "subset": subset, "M": M, "d": d}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="../Proyecto")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--pickle", default="clustering_results_custom/kmeans_best_model_e5.pkl")
    ap.add_argument("--names", default="docs/cluster_names.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="docs/figures")
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    project, out = Path(a.project), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = json.loads(Path(a.names).read_text(encoding="utf-8"))

    model = ClusterModel.from_legacy_pickle(project / a.pickle, project / "embeddings" / "hibrido_train5.npz")
    model.set_names([names["clusters"][str(i)]["es"] for i in range(model.k)])
    model.save(out / "cluster_model.npz")
    k = model.k
    emo_labels = list(np.load(project / "embeddings" / "hibrido_train5.npz", allow_pickle=True)["emotion_labels"])

    df, X = build_frame(project, Path(a.corpus), model)
    print(f"{len(df)} sentences | {df['user'].nunique()} users | cases {df.groupby('user')['case'].first().mean():.3f}")
    clusters = describe_clusters(df, X, model, names, emo_labels)
    T = user_tables(df, X, k)

    result = {"meta": {"k": k, "sentences": int(len(df)), "users": int(df["user"].nunique()), "families": names["families"],
                       "tasks": {t: {"users": int(len(T[t]["y"])), "cases": int(T[t]["y"].sum())} for t in TASKS}},
              "clusters": clusters, "cv": {}, "holdout": {}, "early": {}, "fingerprints": {}}

    for t in TASKS:
        F, y, M = T[t]["F"], T[t]["y"], T[t]["M"]
        au = cluster_auc(F, y)
        for c in range(k):
            clusters[c].setdefault("auc", {})[t] = {"auc": float(au.auc[c]), "lo": float(au.lo[c]), "hi": float(au.hi[c])}
        h = cv_auc(F, y, C=0.3, repeats=a.repeats)
        m = cv_auc(M, y, C=0.01, repeats=a.repeats)
        result["cv"][t] = {"profile15": {"mean": h["mean"], "std": h["std"]}, "mean_vector796": {"mean": m["mean"], "std": m["std"]}}
        # official split: users of Train (+Trial) -> users of Test
        tr, te = T[t]["subset"] != "Test", T[t]["subset"] == "Test"
        if tr.sum() > 20 and te.sum() > 20:
            result["holdout"][t] = {"profile15": holdout_auc(F[tr], y[tr], F[te], y[te]),
                                    "mean_vector796": holdout_auc(M[tr], y[tr], M[te], y[te], C=0.01),
                                    "train_users": int(tr.sum()), "test_users": int(te.sum())}
        # early detection: only the first n sentences of every user
        curve = []
        for n in EARLY_N:
            Fn = cluster_profiles(T[t]["d"], k, n_first=n).reindex(T[t]["users"]).values
            curve.append(cv_auc(Fn, y, C=0.3, repeats=3)["mean"])
        result["early"][t] = {"n": EARLY_N, "auc": curve}
        # fingerprints: users sorted by out-of-fold risk
        risk = h["oof"]
        o = np.argsort(-risk)
        result["fingerprints"][t] = {"case": y[o].tolist(), "risk": np.round(risk[o], 3).tolist(),
                                     "F": np.round(F[o], 3).tolist(), "subset": T[t]["subset"][o].tolist()}
        print(f"{t}: profile15 AUC {h['mean']:.3f}±{h['std']:.3f} | mean-vector {m['mean']:.3f} | holdout {result['holdout'].get(t)}")
        print("   early:", dict(zip(EARLY_N, np.round(curve, 3))))

    # 2-D map of the train sentences (UMAP computed in the notebook)
    xy = project / "embeddings" / "train_hibrido_full_xy.parquet"
    if xy.exists():
        import pyarrow.parquet as pq
        pts = pq.read_table(xy, columns=["x", "y"]).to_pandas()
        tr = df[df["split"] == "train"].sort_values("vec_row")
        assert len(pts) == len(tr)
        task_id = tr["label"].map({t: i for i, t in enumerate(TASKS)}).values
        result["map"] = {"x": np.round(pts["x"].values, 2).tolist(), "y": np.round(pts["y"].values, 2).tolist(),
                         "cluster": tr["cluster"].tolist(), "case": tr["case"].astype(int).tolist(), "task": task_id.tolist()}

    (out / "analysis.json").write_text(json.dumps(result), encoding="utf-8")
    make_figures(result, Path(a.figures))
    print("wrote", out / "analysis.json")


def make_figures(res, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    cl = res["clusters"]
    BLUE, RED, GRID, INK = "#257de0", "#ec4647", "#d9d9d9", "#191919"
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
    # One common row order for all panels (they share the y axis and its labels):
    # clusters sorted by their mean AUC across tasks.
    order = sorted(range(len(cl)), key=lambda c: np.mean([cl[c]["auc"][t]["auc"] for t in TASKS]))
    for ax, t in zip(axes, TASKS):
        for i, c in enumerate(order):
            a = cl[c]["auc"][t]
            col = RED if a["auc"] > 0.5 else BLUE
            ax.barh(i, a["auc"] - 0.5, color=col, height=0.62)
            ax.plot([a["lo"] - 0.5, a["hi"] - 0.5], [i, i], color=INK, lw=0.9, alpha=0.7)
        ax.axvline(0, color="#888", lw=1)
        ax.set_xlim(-0.25, 0.4)
        ax.set_yticks(range(len(order)), [f"C{c} {cl[c]['es']}" for c in order], fontsize=8.5)
        ax.set_title(f"{t}  ({res['meta']['tasks'][t]['cases']} casos / {res['meta']['tasks'][t]['users'] - res['meta']['tasks'][t]['cases']} controles)", fontsize=10)
        ax.set_xlabel("AUC − 0,5  (→ más frecuente en casos)", fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("¿Qué clústeres separan a casos de controles? (por usuario, con IC 95 %)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "risk_markers.png", dpi=150)
    plt.close(fig)

    cols = {"Depresion": "#257de0", "TCA": "#f47230", "Ansiedad": "#00b894"}
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for t in TASKS:
        e = res["early"][t]
        ax.plot(e["n"], e["auc"], marker="o", lw=2, ms=5, color=cols[t], label=t)
    ax.set_xscale("log")
    ax.set_xticks(EARLY_N, [str(n) for n in EARLY_N], fontsize=8)
    ax.axhline(0.5, color="#888", lw=1, ls="--")
    ax.set_ylim(0.45, 0.9)
    ax.set_xlabel("frases observadas por usuario (orden cronológico)")
    ax.set_ylabel("AUC caso vs control (validación cruzada)")
    ax.set_title("Detección temprana con el perfil de 15 clústeres", loc="left", fontsize=11)
    ax.legend(frameon=False)
    ax.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "early_detection.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
