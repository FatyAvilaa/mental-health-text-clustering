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
computed them on whichever file was being transformed, so the test hybrid used the *test* statistics:
the emotion `std` differed from train by up to 13.6 %. The package, the corrected notebook cell and
`scripts/evaluate_notebook_artifacts.py` fix that; the effect was small — 98.8 % of test sentences
keep the same cluster — but the test is now in exactly the space of the centroids.)

The fitted encoder is persistent (`HybridEncoder.save/load`, or `from_hybrid_npz` on the notebook's
own file, which already stores `goemo_mu`, `goemo_std` and `β`), which is what makes it possible to
vectorise sentences that arrive later.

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

## 6. Clusters as new labels, and held-out evaluation (`mhcluster.model`, `mhcluster.evaluate`)

The K = 15 clusters become the new labels C0..C14. A new sentence follows the training path:
`clean_text` → E5 + GoEmotions → `HybridEncoder` (train statistics) → nearest centroid by cosine
similarity (`ClusterModel.predict`). The nearest training sentences of that cluster are retrieved as
neighbours to interpret it.

The test split (5,736 sentences) is assigned to the **train** centroids; nothing is refitted on it:

| Check | Result |
|---|---|
| Silhouette / Davies–Bouldin on test | 0.567 / 0.563 (train: 0.569 / 0.553) |
| Mean similarity to the assigned centroid | 0.842 test · 0.843 train |
| Empty clusters on test | 0 |
| Cluster shares train vs test (Jensen–Shannon distance) | 0.023 |
| Clusters vs task folder, test (purity / ARI / NMI) | 0.47 / 0.010 / 0.015 |

![Shares](figures/test_cluster_shares.png)

The geometry generalises: test points sit as close to the train centroids as train points do.

The near-zero agreement with the *task folder* is expected: the folder (Ansiedad / Depresion / TCA) is the
task a user belongs to, and **every folder mixes cases and controls** (`gold_a.txt`: 1 = case, 0 = control).
The clusters are ways of speaking, not disorders. What matters is their relation to case vs control, §7.

## 7. Naming the clusters and moving from sentences to people (`mhcluster.naming`, `mhcluster.users`)

**Naming.** For each cluster: distinctive words (class-based TF-IDF, `ctfidf_keywords`), the emotions it
expresses above the corpus average (`emotion_signature`) and its most typical sentences. The 15 names are in
`docs/cluster_names.json` and group into four families: negative affect, positive affect, questions & doubt,
and narrative / agreement / support. The clusters turn out to be **communicative functions with an emotional
tone**, not topics, which is why they do not match the task folders.

**From sentences to users.** The profile of a user is the share of their sentences in each cluster
(`cluster_profiles`). Evaluated against `gold_a` (case / control), never used to build the clusters:

| Task | Profile of 15 (5x5-fold CV by user) | Official Train→Test | 796-d mean vector (Train→Test) |
|---|---|---|---|
| Depression (335 users) | AUC 0.82 | 0.84 | 0.92 |
| Eating disorders (335) | 0.79 | 0.77 | 0.99 |
| Anxiety (150, Test only) | 0.84 | — | 0.89 (CV) |

![Risk markers](figures/risk_markers.png)

Per-cluster AUC with bootstrap CIs: *Sadness & emotional pain* is the strongest depression marker (0.79),
*Anxiety & fear* the strongest anxiety marker (0.87) and the top marker overall for eating disorders (0.68, then
*Sadness* and *Help & mutual support*). Controls over-use *Everyday chat*, *Greetings & joyful emojis* and
*Questions to the group*.

**Early detection.** Using only the first *n* sentences of each user in chronological order:

![Early detection](figures/early_detection.png)

Depression reaches AUC 0.79 with 12 sentences; anxiety 0.74 with 12 and 0.84 with all; eating disorders need
about 30 sentences to pass 0.75.

**Interpretable vs accurate.** The 15-number profile is deliberately coarse: every coordinate has a name. The
full vector is more accurate but mixes topic (food, weight, sport) with style and possibly corpus construction,
and cannot be explained. `docs/atlas.html` lets you explore both views (map, markers, curve, per-person heatmap).

## Limitations

- Internal indices measure geometry, not whether topics are meaningful. Cluster interpretation
  was qualitative.
- Case/control labels were not used to form the clusters, only to evaluate them (§7). Cases and controls of a task may come from different communities, so AUC can partly reflect how the corpus was assembled, especially with the full 796-d vector (0.99 on eating disorders).
- Only 820 users (150 for anxiety): confidence intervals are wide. The clusters were fitted on the sentences of all users (no labels), so they have seen the text of the evaluation users, though never their labels.
- Silhouette needs an `n × n` distance matrix (about 4 GB in float64 for 23k points).
- Results come from one random seed per configuration.
- Not a clinical tool; clusters are language patterns, not diagnoses.
