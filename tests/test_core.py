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


# ---------------------------------------------------------------- persistence and cluster-as-label
from mhcluster import ClusterModel, semantic_block_from_hybrid  # noqa: E402
from mhcluster.evaluate import disorder_agreement, evaluate_split  # noqa: E402


def _fake_hybrid(n=200, seed=0):
    rng = np.random.RandomState(seed)
    sem = rng.randn(n, 16).astype(np.float32)
    emo = rng.rand(n, 6).astype(np.float32)
    return sem, emo


def test_encoder_save_load_roundtrip(tmp_path):
    sem, emo = _fake_hybrid()
    enc = HybridEncoder(beta=0.3).fit(emo)
    enc.save(tmp_path / "enc.npz")
    enc2 = HybridEncoder.load(tmp_path / "enc.npz")
    assert np.allclose(enc.transform(sem, emo), enc2.transform(sem, emo))
    assert enc2.beta == pytest.approx(0.3) and enc2.clip_z is None


def test_encoder_from_notebook_npz(tmp_path):
    sem, emo = _fake_hybrid()
    enc = HybridEncoder(beta=0.5).fit(emo)
    X = enc.transform(sem, emo)
    np.savez(tmp_path / "h.npz", X=X, goemo_mu=enc.mu_, goemo_std=enc.std_, beta=np.float32(0.5),
             final_l2=np.array(True, dtype=object), clip_z=np.array("None", dtype=object))
    enc2 = HybridEncoder.from_hybrid_npz(tmp_path / "h.npz")
    assert np.allclose(enc2.transform(sem, emo), X, atol=1e-6)


def test_semantic_block_recovered_from_hybrid():
    sem, emo = _fake_hybrid()
    X = HybridEncoder(beta=0.5).fit_transform(sem, emo)
    assert np.allclose(semantic_block_from_hybrid(X, 16), l2_normalize(sem), atol=1e-5)


def test_cluster_model_assigns_training_points_to_their_kmeans_cluster(tmp_path):
    sem, emo = _fake_hybrid(300)
    enc = HybridEncoder(beta=0.5).fit(emo)
    X = enc.transform(sem, emo)
    km = KMeansCustom(n_clusters=4, metric="cosine", n_init=3, random_state=0).fit(X)
    m = ClusterModel.from_kmeans(km, enc)
    assert (m.predict_vectors(X) == km.labels_).all()
    m.save(tmp_path / "m.npz")
    m2 = ClusterModel.load(tmp_path / "m.npz")
    assert (m2.predict_vectors(X) == km.labels_).all()
    assert np.allclose(m2.encoder.mu_, enc.mu_)


def test_neighbors_stay_inside_the_cluster():
    sem, emo = _fake_hybrid(300)
    enc = HybridEncoder().fit(emo)
    X = enc.transform(sem, emo)
    km = KMeansCustom(n_clusters=3, metric="cosine", n_init=3, random_state=0).fit(X)
    m = ClusterModel.from_kmeans(km, enc).attach_gallery(X, [f"t{i}" for i in range(len(X))])
    c, nn = m.neighbors(X[0], n=3)
    assert c == km.labels_[0] and len(nn) == 3
    assert all(km.labels_[i] == c for i, _, _ in nn)
    assert nn[0][1] >= nn[1][1] >= nn[2][1]


def test_evaluate_split_and_disorder_agreement():
    X, y = make_blobs(n_samples=400, centers=3, n_features=6, cluster_std=0.5, random_state=1)
    X = (X - X.mean(0)).astype(np.float32)
    km = KMeansCustom(n_clusters=3, metric="cosine", n_init=3, random_state=0).fit(X[:300])
    m = ClusterModel.from_kmeans(km)
    r = evaluate_split(m, X[:300], X[300:], y[:300], y[300:])
    assert r["empty_test_clusters"] == 0 and 0 <= r["js_distance_shares"] <= 1
    assert r["vs_disorder_test"]["purity"] > 0.9
    ag = disorder_agreement(np.array([0, 0, 1, 1]), ["a", "a", "b", "b"], 2)
    assert ag["purity"] == 1.0 and ag["ari"] == pytest.approx(1.0)


# ---------------------------------------------------------------- names, naming and user level
from mhcluster import cluster_auc, cluster_profiles, ctfidf_keywords, cv_auc, emotion_signature, link_sentences  # noqa: E402
from mhcluster.preprocessing import attach_gold, load_gold  # noqa: E402


def test_cluster_names_roundtrip(tmp_path):
    m = ClusterModel(np.eye(3, 4, dtype=np.float32))
    assert m.names == ["C0", "C1", "C2"]
    m.set_names({0: "a", 2: "c"})
    assert m.names == ["a", "C1", "c"]
    m.save(tmp_path / "m.npz")
    assert ClusterModel.load(tmp_path / "m.npz").names == ["a", "C1", "c"]
    with pytest.raises(ValueError):
        m.set_names(["x"])


def test_ctfidf_and_emotion_signature():
    texts = ["me siento triste y solo", "triste todo el dia", "gracias jajaja", "jajaja que risa gracias"] * 5
    labels = [0, 0, 1, 1] * 5
    kw = ctfidf_keywords(texts, labels, k=2, top=3, min_df=1, ngram_range=(1, 1))
    assert "triste" in kw[0] and "jajaja" in kw[1]
    E = np.array([[1, 0], [1, 0], [0, 1], [0, 1]] * 5, dtype=np.float32)
    sig = emotion_signature(E, labels, ["sad", "joy"], k=2, top=1)
    assert sig[0]["high"] == ["sad"] and sig[1]["high"] == ["joy"]


def _toy_corpus(tmp_path):
    import json
    for label, subset, subj, case, msgs in [("Dep", "Train", "subject1", 1, [(1, "2020-01-01"), (2, "2020-01-02")]),
                                            ("Dep", "Train", "subject2", 0, [(3, "2020-01-01")])]:
        d = tmp_path / label / subset
        (d / "Gold").mkdir(parents=True, exist_ok=True)
        (d / f"{subj}.json").write_text(json.dumps([{"id_message": i, "message": f"hola {i}", "date": dt} for i, dt in msgs]))
        g = d / "Gold" / "gold_a.txt"
        g.write_text((g.read_text() if g.exists() else "Subject,label\n") + f"{subj},{case}\n")
        gb = d / "Gold" / "gold_b.txt"
        gb.write_text((gb.read_text() if gb.exists() else "Subject,label\n") + f"{subj},{0.9 if case else 0.1}\n")


def test_gold_and_user_linking(tmp_path):
    from mhcluster.preprocessing import load_corpus
    _toy_corpus(tmp_path)
    g = load_gold(tmp_path)
    assert sorted(g["case"]) == [0, 1] and g["severity"].notna().all()
    raw = attach_gold(load_corpus(tmp_path), tmp_path)
    sent = pd.DataFrame({"label": ["Dep"] * 3, "subset": ["Train"] * 3, "id_message": [1, 2, 3]})
    out = link_sentences(sent, raw)
    assert out["user"].tolist() == ["Dep/Train/subject1"] * 2 + ["Dep/Train/subject2"]
    assert out["case"].tolist() == [1, 1, 0]


def test_profiles_early_window_and_user_metrics():
    rng = np.random.RandomState(0)
    rows = []
    for u in range(60):
        case = u % 2
        for t in range(20):
            c = rng.choice(3, p=[0.1, 0.1, 0.8] if case else [0.7, 0.2, 0.1])
            rows.append({"user": f"u{u}", "cluster": c, "date": pd.Timestamp("2021-01-01") + pd.Timedelta(days=t), "case": case})
    df = pd.DataFrame(rows)
    F = cluster_profiles(df, 3)
    assert np.allclose(F.sum(1), 1) and F.shape == (60, 3)
    early = cluster_profiles(df, 3, n_first=5)
    assert ((early * 5).round().sum(1) == 5).all()
    y = df.groupby("user")["case"].first().reindex(F.index).values
    assert cluster_auc(F.values, y, n_boot=50)["auc"].iloc[2] > 0.8
    assert cv_auc(F.values, y, repeats=2)["mean"] > 0.85


# ---------------------------------------------------------------- discovery, sequences, archetypes
from mhcluster import (archetype_signature, cluster_users, cross_lift, describe_topics, drift,  # noqa: E402
                       hour_profile, message_level, transition_zscores, transitions, user_feature_table)


def test_cross_lift_ignores_noise_and_detects_association():
    a = np.array([0, 0, 1, 1, -1, 0, 1])
    b = np.array([0, 0, 1, 1, 1, 0, 1])
    C, row, lift = cross_lift(a, b, 2, 2)
    assert C.sum() == 6 and np.allclose(row.sum(1), 1)
    assert lift[0, 0] > 1 and lift[0, 1] == 0


def test_describe_topics_flags_single_user_topics():
    texts = ["hola amigos"] * 6 + ["me duele la cabeza", "me duele el pecho", "me duele mucho", "me duele"] * 2
    users = ["u1"] * 6 + list("abcdefgh")
    labels = [0] * 6 + [1] * 8
    t = describe_topics(texts, users, labels, min_df=1)
    assert t[0]["single_user"] and not t[1]["single_user"] and t[1]["users"] == 8


def _toy_msgs(seed=0, users=40, n=30):
    rng = np.random.RandomState(seed)
    rows = []
    for u in range(users):
        t = pd.Timestamp("2021-03-01 20:00")
        c = 0
        for i in range(n):
            c = (c + 1) % 3 if rng.rand() < 0.8 else rng.randint(3)  # strong 0->1->2->0 cycle
            t += pd.Timedelta(minutes=int(rng.choice([2, 5, 600])))
            rows.append({"user": f"u{u}", "id_message": f"{u}-{i}", "cluster": c, "date": t, "text": "x" * (5 + c), "label": "T"})
    return pd.DataFrame(rows)


def test_message_level_picks_dominant_cluster():
    d = pd.DataFrame({"user": ["u"] * 3, "id_message": ["m", "m", "n"], "cluster": [2, 2, 1],
                      "date": pd.to_datetime(["2020-01-01 10:00"] * 2 + ["2020-01-01 11:00"]), "text": ["ab", "c", "d"]})
    m = message_level(d)
    assert m["cluster"].tolist() == [2, 1] and m["chars"].tolist() == [3, 1]


def test_transitions_find_the_planted_cycle():
    msgs = _toy_msgs()
    counts, mu, z = transition_zscores(msgs, 3, max_gap_minutes=None, n_perm=60)
    assert counts.sum() == 40 * 29
    assert z[0, 1] > 5 and z[1, 2] > 5 and z[2, 0] > 5 and z[0, 2] < -3
    short = transitions(msgs, 3, max_gap_minutes=10)
    assert short.sum() < counts.sum()


def test_hour_profile_and_drift():
    msgs = _toy_msgs()
    C, lift = hour_profile(msgs, 3)
    assert C.sum() == len(msgs) and lift.shape == (3, 24)
    d = drift(msgs, 3)
    assert set(d.columns) >= {"cluster", "first", "last", "delta", "p", "p_adj"} and len(d) == 3


def test_user_archetypes_separate_two_planted_groups():
    rng = np.random.RandomState(0)
    rows = []
    for u in range(60):
        for i in range(25):
            c = rng.choice(3, p=[.8, .1, .1] if u < 30 else [.1, .1, .8])
            rows.append({"user": f"u{u}", "id_message": f"{u}-{i}", "cluster": c, "chars": 20,
                         "date": pd.Timestamp("2021-01-01") + pd.Timedelta(hours=i)})
    msgs = pd.DataFrame(rows)
    T = user_feature_table(msgs, 3)
    res = cluster_users(T, k_range=range(2, 3))
    lab = pd.Series(res["labels"], index=T.index)
    a = lab[[f"u{i}" for i in range(30)]]
    b = lab[[f"u{i}" for i in range(30, 60)]]
    assert a.nunique() == 1 and b.nunique() == 1 and a.iloc[0] != b.iloc[0]
    lab = res["labels"]
    sig = archetype_signature(res["Z"], lab)
    assert sig.shape[0] == res["k"]
