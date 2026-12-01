# Mental-Health Text Clustering: Hybrid Semantic + Emotion Embeddings

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Spanish-orange)

> 🇪🇸 Versión en español: [README.es.md](README.es.md)

Unsupervised discovery of recurring themes in Spanish-language chat messages from people
affected by **anxiety, depression and eating disorders (TCA)**. Each sentence is represented
by a **hybrid vector** (multilingual semantic embedding + 28-dimensional emotion profile) and
grouped with a **K-Means implementation written from scratch** (cosine distance, k-means++,
custom stopping rules and validity indices).

Course project for *Data Mining* (Minería de Datos), MSc-level AI program,
University of the Basque Country (UPV/EHU), Spain.

![Final clustering, K=15](docs/figures/final_umap_k15.png)

## Why it matters

Text from support communities is large, noisy and unlabeled at the topic level. Knowing *what*
people talk about, and *with which emotional tone*, is useful for moderation triage, content
analysis and early-risk research. This project shows an end-to-end, reproducible pipeline that
goes from raw JSON chats to interpretable clusters, with every modelling choice measured.

## Highlights

- **End-to-end pipeline**: ingestion → cleaning/segmentation → leakage-free split → embeddings → clustering → evaluation → retrieval.
- **Hybrid representation (796-d)**: 768-d sentence embedding + 28-d GoEmotions probabilities. Blocks are normalised independently and weighted by `β` so the small emotion block is not drowned out by the large semantic one.
- **From-scratch K-Means** (`src/kmeans_custom.py`): cosine / Euclidean / Minkowski metrics, three initialisations (`kmeans++`, `random`, `2k_separated`), two stopping criteria (inertia, centroid shift), empty-cluster repair, multi-restart.
- **From-scratch validity indices** (`src/metrics_custom.py`): Silhouette, Davies–Bouldin, Calinski–Harabasz and a spherical (cosine) Calinski–Harabasz variant.
- **Validated against scikit-learn**: the custom model agrees with `sklearn.KMeans` at ARI 0.94 / NMI 0.91.
- **Data hygiene**: split is done by message group (`id_message`) and stratified by label, with an automatic assertion that no group appears in both train and test.

## Pipeline

```
corpus/ (JSON per user)
   │  clean, de-duplicate, segment long messages, fix encoding
   ▼
clean_database/  ──  80/20 split by id_message, stratified (no leakage)
   │
   ├─► multilingual sentence embedding (768-d) ─┐
   └─► GoEmotions-28 (multilingual, 28-d) ──────┤
                                                ▼
                         hybrid vector (796-d): L2 per block, z-score on emotions,
                         per-feature weights from β, final L2
                                                │
                                                ▼
                  K-Means (custom, cosine) · sweep K = 2..17 · Silhouette / DB / CH
                                                │
                                                ▼
              final model K = 15 → assign test sentences + nearest train neighbours
```

## Results

| Item | Value |
|---|---|
| Sentences after cleaning | 28,747 (from 28,085 raw messages) |
| Train / test | 23,011 / 5,736 sentences (80/20, grouped by message, stratified) |
| Hybrid embedding | 796 dimensions (768 semantic + 28 emotion) |
| Selected K | 15 |
| Silhouette (cosine) at K = 15 | 0.569 |
| Davies–Bouldin at K = 15 | 0.553 |
| Custom vs. scikit-learn K-Means | ARI 0.939 · NMI 0.914 · AMI 0.914 |

Silhouette is highest at K = 15 (0.569, over the K = 2..17 sweep) and that K also has the lowest Davies–Bouldin of the
sweep, which is why 15 was chosen. A separate experiment varied `β` (the emotion share of the
hybrid vector) from 0.05 to 0.90 on a UMAP-reduced space; emotion information clearly helps
(Silhouette 0.49 at β = 0.05 vs. ≈ 0.67 for β ≥ 0.4 at K = 6). Full outputs are stored in the notebook.

> These are internal clustering-quality metrics on an unsupervised task. Disorder labels were
> used only to check split balance and interpret clusters, not to train anything.

## Repository layout

```
├── clustering.ipynb      # full pipeline with outputs (analysis → cleaning → embeddings → clustering → test)
├── src/
│   ├── distances.py      # L2 normalisation, cosine and Minkowski distance matrices
│   ├── kmeans_custom.py  # KMeansCustom
│   └── metrics_custom.py # Silhouette, Davies–Bouldin, Calinski–Harabasz (+ spherical)
├── data/README.md        # how to obtain / place the data
├── docs/figures/         # result figures
├── requirements.txt
└── LICENSE
```

## Getting started

```bash
git clone https://github.com/FatyAvilaa/mental-health-text-clustering.git
cd mental-health-text-clustering
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place the corpus following [`data/README.md`](data/README.md) and run `clustering.ipynb`
top to bottom. Embedding extraction runs on CPU (a few minutes) and uses GPU automatically if available.

Using the clustering code on its own:

```python
import numpy as np
from src.kmeans_custom import KMeansCustom
from src.metrics_custom import silhouette_score

X = np.load("embeddings/hibrido_train5.npz", allow_pickle=True)["X"]
km = KMeansCustom(n_clusters=15, metric="cosine", init_method="kmeans++",
                  stop_by="centroid_shift", n_init=10, random_state=0).fit(X)
print(silhouette_score(X, km.labels_, metric="cosine"))
```

## Tech stack

Python · NumPy · pandas · PyArrow · scikit-learn · SciPy · UMAP · PyTorch · Hugging Face
Transformers / Sentence-Transformers (`intfloat/multilingual-e5-base`,
`AnasAlokla/multilingual_go_emotions`) · Matplotlib / Seaborn · Jupyter.

## Data, ethics and limitations

- The corpus consists of **real users' messages** about mental health and is **not included**. Only code and aggregate figures are published.
- Clusters describe language patterns, **not diagnoses**. Nothing here is a clinical tool.
- The pairwise Silhouette in `metrics_custom.py` builds an `n × n` matrix; it is intended for datasets of tens of thousands of rows, not millions.
- Short chat sentences are ambiguous out of context; some clusters reflect style or topic more than condition.

## License

Released under the [MIT License](LICENSE).
