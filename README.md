# Mental-Health Text Clustering

[![tests](https://github.com/FatyAvilaa/mental-health-text-clustering/actions/workflows/ci.yml/badge.svg)](https://github.com/FatyAvilaa/mental-health-text-clustering/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)

Find what people talk about, and with which emotional tone, in Spanish-language mental-health
chats, without labelled topics.

Every sentence becomes a **hybrid vector** (multilingual semantic embedding + 28 emotion
probabilities). A **K-Means implementation written from scratch** groups the vectors using cosine
distance and reports 15 clusters.

*Course project, Data Mining, University of the Basque Country (UPV/EHU).
Versión en español: [README.es.md](README.es.md).*

![Final clustering, K = 15](docs/figures/final_umap_k15.png)

## What is inside

| | |
|---|---|
| **Pipeline** | raw JSON chats → cleaning and sentence segmentation → leak-free split → embeddings → clustering → evaluation |
| **Package** `mhcluster` | installable library with a CLI: `preprocess`, `embed`, `hybrid`, `cluster` |
| **Custom K-Means** | cosine / Euclidean / Minkowski, 3 initialisations, 2 stopping rules, empty-cluster repair |
| **Custom metrics** | Silhouette, Davies–Bouldin, Calinski–Harabasz (+ spherical variant) |
| **Tests** | 15 unit tests (distances, K-Means, metrics vs scikit-learn, hybrid encoder, cleaning, no-leakage split), run on CI for Python 3.10–3.12 |
| **Notebook** | `clustering.ipynb`, full experiment with outputs |

## Results

| | |
|---|---|
| Corpus after cleaning | 28,747 sentences (from 28,085 messages) |
| Train / test | 23,011 / 5,736, split by message group, stratified by label |
| Vector | 796 dimensions = 768 semantic + 28 emotional |
| Selected K | 15 (Silhouette 0.569, Davies–Bouldin 0.553, best of K = 2..17) |
| Custom vs scikit-learn K-Means | ARI 0.939 · NMI 0.914 |
| Effect of emotions | Silhouette 0.49 → ≈ 0.67 when the emotion share β goes from 0.05 to ≥ 0.4 |

<p>
  <img src="docs/figures/k_sweep.png" width="49%">
  <img src="docs/figures/beta_experiment.png" width="49%">
</p>

Reasoning behind each choice (β, K, scaling, validation): [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Quick start

```bash
git clone https://github.com/FatyAvilaa/mental-health-text-clustering.git
cd mental-health-text-clustering
pip install -e ".[embeddings,notebook,dev]"
pytest                                   # 15 tests, no data needed
```

The data is **not included** (real user messages). Place it as described in
[data/README.md](data/README.md), then:

```bash
mhcluster preprocess --corpus corpus --out data/processed
mhcluster embed --input data/processed/corpus_clean_train.parquet --out data/emb_train.npz
mhcluster embed --input data/processed/corpus_clean_test.parquet  --out data/emb_test.npz
mhcluster hybrid  --train data/emb_train.npz --test data/emb_test.npz --beta 0.5
mhcluster cluster --embeddings data/hybrid/hybrid_train.npz --k-min 2 --k-max 17
```

As a library:

```python
from mhcluster import HybridEncoder, KMeansCustom, silhouette_score

enc = HybridEncoder(beta=0.5).fit(emo_train)           # scaling learned on train only
X_train = enc.transform(sem_train, emo_train)
X_test  = enc.transform(sem_test,  emo_test)

km = KMeansCustom(n_clusters=15, metric="cosine", init_method="kmeans++",
                  stop_by="centroid_shift", n_init=10, random_state=0).fit(X_train)
print(silhouette_score(X_train, km.labels_, metric="cosine"))
```

## Repository layout

```
src/mhcluster/   preprocessing · embeddings · hybrid · kmeans · metrics · distances · cli
tests/           unit tests
docs/            METHODOLOGY.md and figures
clustering.ipynb exploratory notebook with outputs
data/            instructions for the (excluded) data
```

## Data, ethics and limits

- The corpus holds **real people's messages about mental health** and is not published. The notebook
  outputs were stripped of message text.
- Clusters describe language patterns, **not diagnoses**; this is not a clinical tool.
- Results use one seed per configuration, and internal indices do not prove topical meaning
  (see [limitations](docs/METHODOLOGY.md#limitations)).

## License

[MIT](LICENSE)
