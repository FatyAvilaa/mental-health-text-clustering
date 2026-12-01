# Methodology

Design decisions and the reasoning behind them. Figures quoted here come from the stored outputs
of `clustering.ipynb`.

## 1. Data

Spanish-language chat messages grouped per user (`subject<ID>.json`), labelled by disorder
(anxiety, depression, eating disorders). The corpus is not redistributed (see `data/README.md`).
In the original run, 28,085 raw messages were cleaned into 28,747 sentences.

Two implementation details worth knowing:

- All subsets (Train/Trial/Test of the original task) were pooled and re-split 80/20, so the
  `train`/`test` of this project are **not** the official task splits.
- The split is made **by `id_message` group** and stratified by label, so no message group is in both
  sets. `group_split` implements this and a test checks for leakage.

## 2. Cleaning (`mhcluster.preprocessing`)

| Step | Why |
|---|---|
| Repair mojibake (`olÃ©` → `olé`) | Some exports were double-encoded |
| Map textual emoji phrases (“cara llorando de risa”) to `<emoji_*>` tags | Emojis were exported as words; tagging keeps the signal and reduces vocabulary noise |
| Remove URLs and `@mentions`; collapse letter runs (`holaaaa` → `holaa`) | Noise that carries no topic |
| Keep only letters, digits and basic punctuation | Stable input for the encoders |
| Split messages > 400 characters into sentences; drop < 6 characters; de-duplicate | One short, comparable unit per vector |

Known quirk, kept on purpose so results stay reproducible: `_` is outside the allowed character set,
so tags are stored as `<emoji triste>` instead of `<emoji_triste>`.

## 3. Hybrid representation (`mhcluster.hybrid`)

Two views of the same sentence:

- **Semantic**: multilingual sentence embedding (768-d, `intfloat/multilingual-e5-base`).
- **Emotional**: probabilities of the 28 GoEmotions classes
  (`AnasAlokla/multilingual_go_emotions`, 28-d).

A plain concatenation would let the 768 semantic dimensions dominate the 28 emotional ones.
Each block is therefore scaled separately and weighted per feature:

```
sem = L2(sem_raw)
emo = L2( zscore(emo_raw) )
X   = L2( [ sqrt((1-β)/768) · sem  |  sqrt(β/28) · emo ] )
```

`β` is the share of importance given to emotions. The scaling statistics of `zscore` are fitted
on **training data only** in `HybridEncoder.fit` and re-used for new data. (The original notebook
computed them on whichever file was being transformed; the package fixes that.)

### Choosing β

On a UMAP-reduced space at K = 6, Silhouette goes from 0.49 (β = 0.05) to about 0.67 (β ≥ 0.4)
and Davies–Bouldin from 1.33 to about 0.71, so emotion information helps. Beyond β ≈ 0.4 the curve
is flat, with a drop at β = 0.9. The final model uses β = 0.5, inside the plateau.

![β experiment](figures/beta_experiment.png)

## 4. Clustering (`mhcluster.kmeans`)

A K-Means written from scratch so every part is inspectable and configurable:

- distances: cosine (default for normalised embeddings), Euclidean, Minkowski-p;
- initialisation: `kmeans++`, `random`, `2k_separated`;
- stopping: relative inertia change or maximum centroid shift;
- empty clusters are re-seeded from the largest cluster; best of `n_init` restarts;
- for cosine, centroids are re-projected onto the unit sphere after each update (spherical K-Means).

### Choosing K

K was swept from 2 to 17. The elbow heuristic points to K = 6, while Silhouette peaks at K = 15
(0.569) and K = 15 also has the lowest Davies–Bouldin (0.553). K = 15 was selected because the
internal indices prefer it and it gives finer, more interpretable topics. The dip at K = 13 is a
bad local optimum of one run, not a property of the data.

![K sweep](figures/k_sweep.png)

### Validity indices (`mhcluster.metrics`)

Silhouette, Davies–Bouldin, Calinski–Harabasz and a spherical Calinski–Harabasz for cosine
clustering. Euclidean versions are unit-tested against scikit-learn.

## 5. Validation against scikit-learn

The final custom model was compared with `sklearn.cluster.KMeans` on the same data
(ARI 0.939, NMI 0.914, AMI 0.914). Most clusters match one-to-one (≥ 0.9 of their mass);
a few split or merge differently.

![Custom vs sklearn](figures/custom_vs_sklearn_confusion.png)

## 6. Use on new data

Test sentences are assigned to the nearest centroid by cosine similarity, and the nearest
training sentences of that cluster are retrieved as neighbours to interpret it.

## Limitations

- Internal indices measure geometry, not whether topics are meaningful. Cluster interpretation
  was qualitative.
- Disorder labels were not used for training and were not evaluated as ground truth.
- Silhouette needs an `n × n` distance matrix (about 4 GB in float64 for 23k points).
- Results come from one random seed per configuration.
- Not a clinical tool; clusters are language patterns, not diagnoses.
