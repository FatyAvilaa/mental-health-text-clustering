import numpy as np
from .distances import l2_normalize, cosine_dist_matrix, minkowski_dist_matrix

class KMeansCustom:
    def __init__(self, n_clusters=10, metric="cosine", p=2, max_iter=300,
                 n_init=10, tol=1e-4, random_state=42, verbose=False,
                 init_method="kmeans++",      # "kmeans++" | "random" | "2k_separated"
                 stop_by="inertia",           # "inertia" | "centroid_shift"
                 codebook_tol=1e-4):
        self.k = n_clusters
        self.metric = metric
        self.p = p
        self.max_iter = max_iter
        self.n_init = n_init
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose
        self.init_method = init_method
        self.stop_by = stop_by
        self.codebook_tol = codebook_tol

        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None

    # ---------- helpers ----------
    def _rng(self):
        return np.random.RandomState(self.random_state)

    def _distance(self, X, C):
        if self.metric == "cosine":
            return cosine_dist_matrix(X, C)
        elif self.metric in ("euclidean", "l2"):
            return minkowski_dist_matrix(X, C, p=2)
        elif self.metric == "minkowski":
            return minkowski_dist_matrix(X, C, p=self.p)
        else:
            raise ValueError(f"Métrica no soportada: {self.metric}")

    def _inertia(self, X, C, labels):
        D = self._distance(X, C)
        return float(np.sum(D[np.arange(len(X)), labels]))

    # ---------- k-means++ ----------
    def _kmeans_plus_plus(self, X):
        n, d = X.shape
        C = np.empty((self.k, d), dtype=X.dtype)
        rng = self._rng()

        i0 = rng.randint(0, n)
        C[0] = X[i0]
        chosen = {i0}

        Dmin = self._distance(X, C[0:1]).ravel()
        Dmin = np.clip(Dmin, 0.0, None)

        for t in range(1, self.k):
            s = float(Dmin.sum())
            if not np.isfinite(s) or s <= 0.0:
                idx = rng.randint(0, n)
                tries = 0
                while idx in chosen and tries < 20:
                    idx = rng.randint(0, n)
                    tries += 1
            else:
                probs = Dmin / s
                probs = np.clip(probs, 0.0, None)
                total = probs.sum()
                if total <= 0.0 or not np.isfinite(total):
                    idx = rng.randint(0, n)
                else:
                    probs = probs / total
                    idx = rng.choice(n, p=probs)

            C[t] = X[idx]
            chosen.add(idx)

            Dt = self._distance(X, C[t:t+1]).ravel()
            Dmin = np.minimum(Dmin, Dt)
            Dmin = np.clip(Dmin, 0.0, None)

        if self.metric == "cosine":
            C = l2_normalize(C)
        return C

    # ---------- nuevas inicializaciones ----------
    def _init_random(self, X):
        rng = self._rng()
        idx = rng.choice(X.shape[0], size=self.k, replace=False)
        C = X[idx].copy()
        if self.metric == "cosine":
            C = l2_normalize(C)
        return C

    def _init_2k_separated(self, X):
        k2 = min(2 * self.k, X.shape[0])
        tmp = KMeansCustom(
            n_clusters=k2, metric=self.metric, p=self.p, max_iter=max(50, self.max_iter // 2),
            n_init=1, tol=self.tol, random_state=self.random_state, verbose=False,
            init_method="kmeans++", stop_by=self.stop_by, codebook_tol=self.codebook_tol
        )
        tmp.fit(X)
        C2 = tmp.cluster_centers_
        rng = self._rng()
        first = rng.randint(0, C2.shape[0])
        selected = [first]
        while len(selected) < self.k:
            D = minkowski_dist_matrix(C2, C2[selected], p=2 if self.metric in ("euclidean", "l2") else self.p)
            dmin = D.min(axis=1)
            dmin[selected] = -1.0
            selected.append(int(np.argmax(dmin)))
        C = C2[selected]
        if self.metric == "cosine":
            C = l2_normalize(C)
        return C

    def _init_centers(self, X):
        if self.init_method == "kmeans++":
            return self._kmeans_plus_plus(X)
        if self.init_method == "random":
            return self._init_random(X)
        if self.init_method == "2k_separated":
            return self._init_2k_separated(X)
        raise ValueError(f"init_method no soportado: {self.init_method}")

    # ---------- loop principal ----------
    def _assign(self, X, C):
        D = self._distance(X, C)
        return np.argmin(D, axis=1)

    def _recompute(self, X, labels):
        C = np.zeros((self.k, X.shape[1]), dtype=X.dtype)
        counts = np.bincount(labels, minlength=self.k)
        for c in range(self.k):
            mask = labels == c
            if np.any(mask):
                C[c] = X[mask].mean(0)
            else:
                C[c] = 0.0

        if np.any(counts == 0):
            biggest = np.argmax(counts)
            pool = np.where(labels == biggest)[0]
            rng = self._rng()
            for c in np.where(counts == 0)[0]:
                C[c] = X[rng.choice(pool)]

        if self.metric == "cosine":
            C = l2_normalize(C)
        return C

    def _fit_once(self, X):
        Xw = l2_normalize(X) if self.metric == "cosine" else X
        C = self._init_centers(Xw)

        prev_inertia = None
        it_used = 0

        for it in range(1, self.max_iter + 1):
            y = self._assign(Xw, C)
            C_new = self._recompute(Xw, y)
            if self.metric == "cosine":
                C_new = l2_normalize(C_new)

            J = self._inertia(Xw, C_new, y)
            if self.verbose:
                print(f"[iter {it}] inertia={J:.6f}")

            stop = False
            if self.stop_by == "inertia":
                if prev_inertia is not None and abs(prev_inertia - J) <= self.tol * max(prev_inertia, 1.0):
                    stop = True
            else:
                shift = np.linalg.norm(C_new - C, ord=np.inf)
                if shift <= self.codebook_tol:
                    stop = True

            C = C_new
            prev_inertia = J
            it_used = it
            if stop:
                break

        return C, y, J, it_used

    def fit(self, X):
        best = (np.inf, None, None, None)
        for _ in range(self.n_init):
            C, y, J, it = self._fit_once(X)
            if J < best[0]:
                best = (J, C, y, it)
        self.inertia_, self.cluster_centers_, self.labels_, self.n_iter_ = best
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
