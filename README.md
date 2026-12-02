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
| **Package** `mhcluster` | installable library with a CLI: `preprocess`, `embed`, `hybrid`, `cluster`, `export-model`, `assign`, `predict` |
| **Hybrid vector** | `HybridEncoder`: fitted on train, saved/loaded (`.save` / `.load`), rebuilt from the notebook's `.npz` (`from_hybrid_npz`) |
| **Clusters as labels** | `ClusterModel`: the K clusters become new labels; new sentences (and the test set) are assigned to the nearest train centroid |
| **Custom K-Means** | cosine / Euclidean / Minkowski, 3 initialisations, 2 stopping rules, empty-cluster repair |
| **Custom metrics** | Silhouette, Davies–Bouldin, Calinski–Harabasz (+ spherical variant) |
| **Tests** | 31 unit tests (distances, K-Means, metrics vs scikit-learn, hybrid encoder and its persistence, cluster model, held-out evaluation, cleaning, no-leakage split), run on CI for Python 3.10–3.12 |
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
| **Held-out test** (5,736 sentences → train centroids) | Silhouette 0.567 · Davies–Bouldin 0.563 · mean similarity to centroid 0.842 (train: 0.843) · no empty cluster · cluster shares train vs test: JS distance 0.023 |
| Clusters vs task folder (test) | ARI 0.010: expected, each folder mixes cases and controls (see below for case vs control) |
| **Users: case vs control from 15 numbers** | AUC 0.84 anxiety · 0.82 depression · 0.79 eating disorders (5×5-fold CV by user); official Train→Test: 0.84 depression, 0.77 eating disorders |

<p>
  <img src="docs/figures/k_sweep.png" width="49%">
  <img src="docs/figures/beta_experiment.png" width="49%">
</p>

<p align="center">
  <img src="docs/figures/test_cluster_shares.png" width="70%">
</p>

The clusters hold up on unseen sentences: geometry and sizes are stable.

## Beyond sentences: what the 15 named clusters say about people

The clusters were found **without labels**, and they turn out to be *ways of speaking* (asking, agreeing,
wishing, laughing, fear, sadness…) rather than topics. Each was named from its distinctive words, its
emotional signature and its most typical sentences ([`docs/cluster_names.json`](docs/cluster_names.json)).
Every user is then summarised by **15 numbers**: the share of their sentences in each cluster. Case /
control labels (`gold_a.txt`) are used only to evaluate.

![Risk markers](docs/figures/risk_markers.png)

- The unsupervised clusters recover clinically sensible markers: **Sadness & emotional pain** separates
  depression (AUC 0.79) and **Anxiety & fear** separates anxiety (AUC 0.87), without being told to look for them.
- Controls speak more in *Everyday chat*, *Greetings & joyful emojis* and *Questions to the group*.
- **Early detection**: with the first 12 sentences of a user, depression is already at AUC 0.79.

<p align="center"><img src="docs/figures/early_detection.png" width="62%"></p>

**Interpretable vs maximum accuracy.** The 796-d mean vector scores higher (0.92 depression, 0.99 eating
disorders on the official split) but it mixes in *topic* (food, weight, sport) and possibly how the corpus
was assembled, and it cannot be explained. The 15-number profile trades accuracy for readability.

## Discovery beyond classification

`scripts/discovery_analysis.py` looks for new patterns without using labels (`mhcluster.discovery`, `sequences`, `archetypes`):

- **Topics vs tone.** Density clustering (UMAP + HDBSCAN) on the semantic block alone finds ~76 compact topic islands (28 % of sentences; the rest is a continuum with no topic of its own). Tone comes from the emotion block alone (10 groups). Crossing them shows that health and treatment topics carry 3.5x the sadness expected, community topics 4.5x the gratitude, while body/food and sport topics are mostly neutral.
- **The catch-all cluster is a continuum.** Re-clustering the biggest cluster (29 %) gives Silhouette about 0.04: there are no hidden sub-clusters in it, only a gradient. Reported as a negative result.
- **Speaker types.** Clustering the people (cluster shares + volume, length, night share) gives 7 types; two of them (night venting, fear) are 85-86 % cases although labels were never used.
- **Sequences and time.** Patterns repeat in bursts; transitions between different patterns above chance are tested against a within-user shuffle. Anxiety & fear and Questions to the group decrease between the first and last third of a person's history (Benjamini-Hochberg corrected).

All of it is in the *Descubrimientos* tab of `docs/atlas.html`; names are in `docs/discovery_names.json`.

### Interactive atlas

[`docs/atlas.html`](docs/atlas.html) is a single offline file (no message text inside): a map of the sentences,
the 15 named clusters, the risk markers, the early-detection curve and a heatmap with the fingerprint of
every person. Open it in a browser. Rebuild it with:

```bash
python scripts/user_analysis.py --project ../Proyecto --corpus path/to/corpus   # needs corpus.zip unzipped
python scripts/discovery_analysis.py --project ../Proyecto --corpus path/to/corpus
python scripts/build_atlas.py
```

Reasoning behind each choice (β, K, scaling, validation): [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Quick start

```bash
git clone https://github.com/FatyAvilaa/mental-health-text-clustering.git
cd mental-health-text-clustering
pip install -e ".[embeddings,notebook,dev]"
pytest                                   # 31 tests, no data needed
```

The data is **not included** (real user messages). Place it as described in
[data/README.md](data/README.md), then:

```bash
mhcluster preprocess --corpus corpus --out data/processed
mhcluster embed --input data/processed/corpus_clean_train.parquet --out data/emb_train.npz
mhcluster embed --input data/processed/corpus_clean_test.parquet  --out data/emb_test.npz
mhcluster hybrid  --train data/emb_train.npz --test data/emb_test.npz --beta 0.5
mhcluster cluster --embeddings data/hybrid/hybrid_train.npz --k-min 2 --k-max 17 --k 15
```

### Use the clusters as labels

`cluster` also writes `results/cluster_model.npz` (centroids + the hybrid encoder fitted on train).
A new sentence goes through the same path as the training data (clean → E5 + GoEmotions → hybrid → nearest centroid):

```bash
mhcluster predict --model results/cluster_model.npz --text "Tengo el corazón acelerado y me da miedo salir de casa"
# C7 Ansiedad y miedo  (sim=0.876; then Tristeza y dolor emocional=0.28, ...)  <-  Tengo el corazón acelerado ...

mhcluster assign  --model results/cluster_model.npz \
                  --train data/hybrid/hybrid_train.npz --test data/hybrid/hybrid_test.npz --examples 5
```

If you already have the notebook's artifacts (`hibrido_train5.npz`, `hibrido_test.npz`, the `.pkl`):
`mhcluster export-model --pickle <model.pkl> --hybrid-train hibrido_train5.npz`, or run
`scripts/evaluate_notebook_artifacts.py` to rebuild the test hybrid with train statistics and evaluate.

As a library:

```python
from mhcluster import HybridEncoder, KMeansCustom, silhouette_score

enc = HybridEncoder(beta=0.5).fit(emo_train)           # scaling learned on train only
X_train = enc.transform(sem_train, emo_train)
X_test  = enc.transform(sem_test,  emo_test)
enc.save("hybrid_encoder.npz")                          # or HybridEncoder.from_hybrid_npz("hibrido_train5.npz")

km = KMeansCustom(n_clusters=15, metric="cosine", init_method="kmeans++",
                  stop_by="centroid_shift", n_init=10, random_state=0).fit(X_train)
print(silhouette_score(X_train, km.labels_, metric="cosine"))

from mhcluster import ClusterModel                       # clusters -> new labels
model = ClusterModel.from_kmeans(km, enc)
model.predict(["No puedo dejar de contar las calorías"])  # [{'cluster': 8, 'score': 0.87, ...}]
model.predict_vectors(X_test)                            # cluster id of every test vector
```

## Repository layout

```
src/mhcluster/   preprocessing · embeddings · hybrid · kmeans · model · evaluate · naming · users · discovery · sequences · archetypes · metrics · distances · cli
scripts/         evaluate_notebook_artifacts.py · user_analysis.py · build_atlas.py
docs/atlas.html  interactive explorer (offline, no message text) · docs/cluster_names.json
tests/           unit tests
docs/            METHODOLOGY.md and figures
clustering.ipynb exploratory notebook with outputs
data/            instructions for the (excluded) data
```

## Data, ethics and limits

- The corpus holds **real people's messages about mental health** and is not published. The notebook
  outputs were stripped of message text.
- Clusters describe language patterns, **not diagnoses**; this is not a clinical tool. Cases and controls of each task may come from different chat communities, so part of the AUC can reflect how the corpus was built.
- Results use one seed per configuration, and internal indices do not prove topical meaning
  (see [limitations](docs/METHODOLOGY.md#limitations)).

## License

[MIT](LICENSE)
