"""Re-run the held-out evaluation on the artifacts produced by ``clustering.ipynb``.

Fixes the original test hybrid (it was scaled with the *test* emotion statistics) by rebuilding it.
The original ``hibrido_test.npz`` is kept as ``hibrido_test_oldstats.npz`` and the corrected matrix is
written to ``hibrido_test.npz`` (the name the notebook reads):

* semantic block  -> recovered from the existing hybrid test file (it was L2-normalised);
* emotion block   -> raw GoEmotions probabilities of the test sentences (``goemo-28-multi-test.npz``);
* both are fused with the **train** encoder, i.e. the same space as the K-Means centroids.

Usage (paths default to the layout of the original project folder)::

    python scripts/evaluate_notebook_artifacts.py --project "../Proyecto"
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from mhcluster import ClusterModel, HybridEncoder, semantic_block_from_hybrid
from mhcluster.evaluate import evaluate_split, typical_examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="../Proyecto")
    ap.add_argument("--pickle", default="clustering_results_custom/kmeans_best_model_e5.pkl")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="docs/figures")
    ap.add_argument("--examples", type=int, default=0)
    a = ap.parse_args()
    P = Path(a.project)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    emb = P / "embeddings"

    # 1) model = train centroids + hybrid encoder fitted on train
    model = ClusterModel.from_legacy_pickle(P / a.pickle, emb / "hibrido_train5.npz")
    model.save(out / "cluster_model.npz")
    print(f"model: K={model.k}, beta={model.encoder.beta}")

    tr = np.load(emb / "hibrido_train5.npz", allow_pickle=True)
    old_path = emb / "hibrido_test_oldstats.npz"
    if not old_path.exists():  # first run: keep the original file untouched as a backup
        shutil.copy2(emb / "hibrido_test.npz", old_path)
    te_old = np.load(old_path, allow_pickle=True)
    go = np.load(emb / "goemo-28-multi-test.npz", allow_pickle=True)
    Xtr = tr["X"].astype(np.float32)

    # 2) rebuild the test hybrid with TRAIN statistics
    assert (go["row_uid"].astype(str) == te_old["row_uid"].astype(str)).all(), "row_uid misaligned"
    sem_te = semantic_block_from_hybrid(te_old["X"], int(te_old["d_e5"]))
    Xte = model.encoder.transform(sem_te, go["X"])
    np.savez_compressed(emb / "hibrido_test.npz", X=Xte, y=te_old["y"], ids=te_old["ids"],
                        row_uid=te_old["row_uid"], trastorno=te_old["trastorno"], subset=te_old["subset"],
                        sentence=te_old["sentence"], classes=te_old["classes"], beta=model.encoder.beta,
                        goemo_mu=model.encoder.mu_, goemo_std=model.encoder.std_, final_l2=True,
                        note=np.array("test hybrid scaled with TRAIN emotion statistics", dtype=object))

    old_labels = model.predict_vectors(te_old["X"].astype(np.float32))
    new_labels = model.predict_vectors(Xte)
    agree = float((old_labels == new_labels).mean())
    cos_old_new = float((l2(te_old["X"]) * l2(Xte)).sum(1).mean())
    print(f"test: same cluster with old (test-stats) vs fixed (train-stats) hybrid: {agree:.3f} "
          f"| mean cosine old vs fixed vector: {cos_old_new:.4f}")

    # 3) evaluate: test -> train centroids
    ytr, yte = tr["trastorno"].astype(str), te_old["trastorno"].astype(str)
    r = evaluate_split(model, Xtr, Xte, ytr, yte)
    r_old = evaluate_split(model, Xtr, te_old["X"].astype(np.float32), ytr, yte)
    summary = {k: v for k, v in r.items() if isinstance(v, (int, float))}
    summary["fixed_vs_old_same_cluster"] = agree
    summary["old_hybrid"] = {k: v for k, v in r_old.items() if isinstance(v, (int, float))}
    for part in ("vs_disorder_test", "vs_disorder_train"):
        summary[part] = {k: v for k, v in r[part].items() if isinstance(v, float)}
        r[part]["table"].to_csv(out / f"clusters_x_disorder_{part.split('_')[-1]}.csv")
    (out / "test_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame({"cluster": range(model.k), "share_train": r["share_train"], "share_test": r["share_test"]}
                 ).to_csv(out / "cluster_shares.csv", index=False)
    print(json.dumps(summary, indent=2))

    # 4) figures (no message text)
    fig_dir = Path(a.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_shares(r, model.k, fig_dir / "test_cluster_shares.png")

    if a.examples:
        gal = tr["sentence"]
        model.attach_gallery(Xtr, gal)
        for e in typical_examples(model, Xte, te_old["sentence"], n_clusters=a.examples):
            print(f"\nC{e['cluster']} n_test={e['size_test']} sim={e['sim_to_centroid']:.3f}: {e['text'][:120]}")
            for i, s, t in e["neighbors"]:
                print(f"   train#{i} sim={s:.3f}: {t[:120]}")


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def plot_shares(r, k, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(k)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, r["share_train"], 0.4, label="train")
    ax.bar(x + 0.2, r["share_test"], 0.4, label="test (assigned to train centroids)")
    ax.set_xticks(x, [f"C{i}" for i in x])
    ax.set_ylabel("share of sentences")
    ax.set_title(f"Cluster sizes, train vs test (JS distance = {r['js_distance_shares']:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_disorder(table_pct, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 6))
    im = ax.imshow(table_pct.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(table_pct.shape[1]), table_pct.columns)
    ax.set_yticks(range(table_pct.shape[0]), [f"C{i}" for i in table_pct.index])
    for i in range(table_pct.shape[0]):
        for j in range(table_pct.shape[1]):
            v = table_pct.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.5 else "black", fontsize=8)
    ax.set_title("Test: share of each disorder inside every cluster")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
