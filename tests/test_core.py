import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm
from sklearn.datasets import make_blobs

from mhcluster import (HybridEncoder, KMeansCustom, calinski_harabasz, davies_bouldin,
                       l2_normalize, silhouette_score)
from mhcluster.distances import cosine_dist_matrix, minkowski_dist_matrix
from mhcluster.preprocessing import (build_emoji_map, clean_corpus, clean_text, group_split,
                                     segment_if_long)


@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(n_samples=300, centers=4, n_features=8, cluster_std=0.6, random_state=0)
    return X.astype(np.float32), y


def test_cosine_distance_non_negative_and_zero_on_self():
    X = l2_normalize(np.random.RandomState(0).randn(20, 5))
    D = cosine_dist_matrix(X, X)
    assert D.min() >= 0 and np.allclose(np.diag(D), 0, atol=1e-6)


def test_minkowski_matches_scipy_euclidean():
    from scipy.spatial.distance import cdist
    rng = np.random.RandomState(1)
    A, B = rng.randn(10, 4), rng.randn(3, 4)
    assert np.allclose(minkowski_dist_matrix(A, B, p=2), cdist(A, B), atol=1e-6)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("init", ["kmeans++", "random", "2k_separated"])
def test_kmeans_recovers_blobs(blobs, metric, init):
    X, y = blobs
    if metric == "cosine":
        X = X - X.mean(0)  # blobs must be angularly separated for cosine
    km = KMeansCustom(n_clusters=4, metric=metric, init_method=init, n_init=5, random_state=0).fit(X)
    assert km.cluster_centers_.shape == (4, X.shape[1])
    assert len(np.unique(km.labels_)) == 4
    if metric == "euclidean":
        assert skm.adjusted_rand_score(y, km.labels_) > 0.95


def test_metrics_match_sklearn_euclidean(blobs):
    X, y = blobs
    assert silhouette_score(X, y, metric="euclidean") == pytest.approx(skm.silhouette_score(X, y), abs=1e-4)
    assert davies_bouldin(X, y, metric="euclidean") == pytest.approx(skm.davies_bouldin_score(X, y), rel=1e-3)
    assert calinski_harabasz(X, y) == pytest.approx(skm.calinski_harabasz_score(X, y), rel=1e-4)


def test_hybrid_is_unit_norm_and_uses_train_statistics():
    rng = np.random.RandomState(0)
    sem_tr, sem_te = rng.randn(50, 16), rng.randn(10, 16)
    emo_tr, emo_te = rng.rand(50, 4), rng.rand(10, 4)
    enc = HybridEncoder(beta=0.5).fit(emo_tr)
    Xte = enc.transform(sem_te, emo_te)
    assert Xte.shape == (10, 20)
    assert np.allclose(np.linalg.norm(Xte, axis=1), 1, atol=1e-5)
    # test rows must not change when the *other* test rows change (no test-set statistics)
    assert np.allclose(enc.transform(sem_te[:1], emo_te[:1]), Xte[:1], atol=1e-6)


def test_hybrid_beta_extremes():
    rng = np.random.RandomState(0)
    sem, emo = rng.randn(20, 8), rng.rand(20, 3)
    X0 = HybridEncoder(beta=0.0).fit_transform(sem, emo)
    assert np.allclose(X0[:, 8:], 0)       # emotions ignored
    X1 = HybridEncoder(beta=1.0).fit_transform(sem, emo)
    assert np.allclose(X1[:, :8], 0)       # semantics ignored
    with pytest.raises(ValueError):
        HybridEncoder(beta=1.5)


def test_clean_text():
    assert clean_text("holaaaa mira http://x.com @user ¿qué tal???") == "holaa mira ¿qué tal??"
    assert clean_text("olÃ© amigo") == "olé amigo"
    emap = build_emoji_map(["me siento mal cara llorando de risa"])
    # NB: "_" is not in the allowed charset, so tags end up as "<emoji triste>" (kept as in the original run)
    assert "<emoji triste>" in clean_text("ay cara llorando de risa", emap)


def test_segmentation_only_for_long_text():
    short = "Hola. Que tal."
    assert segment_if_long(short) == [short]
    long = ("Esta es una frase bastante larga. " * 20).strip()
    assert len(segment_if_long(long, threshold=100)) > 1


def test_clean_corpus_dedups_and_filters():
    raw = pd.DataFrame({"label": ["TCA"] * 3, "subset": ["Train"] * 3, "subject": ["s1"] * 3,
                        "id_message": [1, 2, 3], "date": [""] * 3,
                        "message": ["hola que tal estas", "hola que tal estas", "ok"]})
    out = clean_corpus(raw)
    assert out["text"].tolist() == ["hola que tal estas"]


def test_group_split_has_no_leakage():
    df = pd.DataFrame({"id_message": np.repeat(np.arange(100), 2), "label": np.repeat(["A", "B"], 100)})
    out = group_split(df)
    tr, te = set(out[out.split == "train"].id_message), set(out[out.split == "test"].id_message)
    assert not tr & te and te
