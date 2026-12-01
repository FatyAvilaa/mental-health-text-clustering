import numpy as np

def l2_normalize(X, eps=1e-12):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, eps)

def cosine_sim_matrix(A, B):
    return A @ B.T

def cosine_dist_matrix(A, B):
    # dist_cos = 1 - cos_sim ; puede caer a valores negativos tiny por redondeo
    D = 1.0 - (A @ B.T)
    return np.clip(D, 0.0, None)  # <-- CLIP: nunca negativos

def minkowski_dist_matrix(A, B, p=2):
    n, d = A.shape
    k = B.shape[0]
    D = np.empty((n, k), dtype=A.dtype)
    for j in range(k):
        D[:, j] = np.sum(np.abs(A - B[j])**p, axis=1)**(1.0/p)
    return D
