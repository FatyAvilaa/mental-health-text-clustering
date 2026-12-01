"""Hybrid semantic + emotion embeddings and from-scratch K-Means for Spanish mental-health text."""
from .distances import cosine_dist_matrix, l2_normalize, minkowski_dist_matrix
from .hybrid import HybridEncoder
from .kmeans import KMeansCustom
from .metrics import (calinski_harabasz, calinski_harabasz_sphere, davies_bouldin,
                      silhouette_score)

__version__ = "1.0.0"
__all__ = [
    "KMeansCustom", "HybridEncoder", "l2_normalize", "cosine_dist_matrix",
    "minkowski_dist_matrix", "silhouette_score", "davies_bouldin",
    "calinski_harabasz", "calinski_harabasz_sphere",
]
