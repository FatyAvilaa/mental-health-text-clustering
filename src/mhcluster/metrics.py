
import numpy as np
from .distances import l2_normalize, minkowski_dist_matrix

# ------------------------------------------------------------
# Función auxiliar: matriz de distancias entre pares
# ------------------------------------------------------------
def _pairwise(X, metric="cosine", p=2):
    """
    Calcula matriz de distancias entre pares.
    Retorna una matriz (n x n).
    """
    if metric == "cosine":
        Xn = l2_normalize(X)
        return 1.0 - (Xn @ Xn.T)
    elif metric in ("euclidean", "l2"):
        return minkowski_dist_matrix(X, X, p=2)
    elif metric == "minkowski":
        return minkowski_dist_matrix(X, X, p=p)
    else:
        raise ValueError("Métrica no soportada.")


# ------------------------------------------------------------
# 1️ SILHOUETTE SCORE
# ------------------------------------------------------------
def silhouette_score(X, labels, metric="cosine", p=2):
    """
    Calcula el índice de Silhouette para una partición.
    Cuanto mayor, mejor (rango [-1, 1]).
    """
    D = _pairwise(X, metric, p)
    n = X.shape[0]
    labs = labels.astype(int)
    sil = np.zeros(n, dtype=float)
    for i in range(n):
        c = labs[i]
        same = labs == c
        other = labs != c
        # a(i): distancia media intra-cluster
        if np.sum(same) > 1:
            a = np.sum(D[i, same]) / (np.sum(same) - 1)
        else:
            a = 0.0
        # b(i): mínima distancia media a otro cluster
        b = np.inf
        for c2 in np.unique(labs[other]):
            mask = labs == c2
            b = min(b, np.mean(D[i, mask]))
        sil[i] = 0.0 if b == 0 else (b - a) / max(a, b)
    return float(np.mean(sil))


# ------------------------------------------------------------
# 2️ DAVIES–BOULDIN INDEX
# ------------------------------------------------------------
def davies_bouldin(X, labels, metric="cosine", p=2):
    """
    Índice de Davies–Bouldin (menor es mejor).
    Evalúa compacidad intra-cluster vs separación inter-cluster.
    """
    labs = labels.astype(int)
    k = len(np.unique(labs))

    # Calcular centroides
    C = np.vstack([X[labs == c].mean(0) for c in range(k)])

    # Dispersión intra-cluster (S_i)
    intra = []
    if metric == "cosine":
        Xn = l2_normalize(X)
        Cn = l2_normalize(C)
        for c in range(k):
            if np.sum(labs == c) == 0:
                intra.append(0.0)
                continue
            D = 1.0 - (Xn[labs == c] @ Cn[c].reshape(-1, 1)).ravel()
            intra.append(np.mean(D))
        # Distancias entre centroides (1 - similitud coseno)
        M = 1.0 - (Cn @ Cn.T)
    else:
        for c in range(k):
            Xc = X[labs == c]
            if len(Xc) == 0:
                intra.append(0.0)
                continue
            muc = Xc.mean(0, keepdims=True)
            Dc = minkowski_dist_matrix(Xc, muc, p=2 if metric in ("euclidean", "l2") else p).ravel()
            intra.append(np.mean(Dc))
        M = np.zeros((k, k))
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                M[i, j] = np.linalg.norm(C[i] - C[j]) if metric != "minkowski" else np.sum(np.abs(C[i] - C[j])**p)**(1/p)

    intra = np.array(intra)
    R = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            denom = M[i, j] if M[i, j] > 1e-12 else 1e-12
            R[i, j] = (intra[i] + intra[j]) / denom

    DBI = np.mean(np.max(R, axis=1))
    return float(DBI)

def calinski_harabasz(X, labels):
    """
    Índice de Calinski–Harabasz (mayor es mejor).
    Relación entre varianza entre clusters y varianza intra-cluster.
    
    *** NOTA: Esta métrica es para K-Means EUCLÍDEO. ***
    """
    labs = labels.astype(int)
    k = len(np.unique(labs))
    n, d = X.shape

    if k <= 1 or k >= n:
        return 0.0

    mu = X.mean(0)

    # Within-cluster (W_k)
    W = 0.0
    for c in range(k):
        Xc = X[labs == c]
        if len(Xc) == 0:
            continue
        muc = Xc.mean(0)
        W += np.sum((Xc - muc)**2)

    # Between-cluster (B_k)
    B = 0.0
    for c in range(k):
        Xc = X[labs == c]
        n_k = len(Xc)
        if n_k == 0:
            continue
        muc = Xc.mean(0)
        B += n_k * np.sum((muc - mu)**2)

    if W == 0.0:
        return 0.0

    CH = (B / (k - 1)) / (W / (n - k))
    return float(CH)

# ------------------------------------------------------------
# 4️ CALINSKI–HARABASZ SPHERE (Coseno - Versión corregida)
# ------------------------------------------------------------
def calinski_harabasz_sphere(X, labels):
    """
    Índice de Calinski–Harabasz adaptado para clusters esféricos (métrica coseno).
    Relación entre dispersión coseno inter-cluster y dispersión coseno intra-cluster.
    
    *** NOTA: Esta métrica es para K-Means COSENO (Spherical). ***
    """
    # 1. Todos los cálculos se hacen sobre datos normalizados
    X_norm = l2_normalize(X)
    
    labs = labels.astype(int)
    k = len(np.unique(labs))
    n, d = X_norm.shape

    if k <= 1 or k >= n:
        return 0.0

    # 2. El "centroide global" es la media esférica (media normalizada)
    mu_sphere = l2_normalize(X_norm.mean(0, keepdims=True))

    # 3. Calcular dispersión inter (B) e intra (W)
    W_sphere = 0.0
    B_sphere = 0.0
    
    for c in range(k):
        Xc_norm = X_norm[labs == c]
        n_k = len(Xc_norm)
        
        if n_k == 0:
            continue
            
        # 4. El "centroide de cluster" es la media esférica del cluster
        muc_sphere = l2_normalize(Xc_norm.mean(0, keepdims=True))

        # 5. W_sphere: Suma de distancias coseno (1 - sim) de puntos a su centroide
        # sims_W = Xc_norm @ muc_sphere.T  --> (n_k, 1)
        # dists_W = 1.0 - sims_W
        # W_sphere += np.sum(dists_W)
        
        # (Forma más estable numéricamente para evitar clips)
        W_sphere += n_k - np.sum(Xc_norm @ muc_sphere.T)

        # 6. B_sphere: Suma ponderada de distancias coseno (1 - sim) del centroide
        #              del cluster al centroide global
        # sim_B = (muc_sphere @ mu_sphere.T)[0, 0]
        # dist_B = 1.0 - sim_B
        # B_sphere += n_k * dist_B
        
        B_sphere += n_k * (1.0 - (muc_sphere @ mu_sphere.T)[0, 0])

    if W_sphere == 0.0:
        return 0.0

    # 7. La fórmula final es idéntica, pero usando B y W esféricos
    CH_sphere = (B_sphere / (k - 1)) / (W_sphere / (n - k))
    return float(CH_sphere)
