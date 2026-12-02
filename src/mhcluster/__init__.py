"""Hybrid semantic + emotion embeddings and from-scratch K-Means for Spanish mental-health text."""
from .distances import cosine_dist_matrix, l2_normalize, minkowski_dist_matrix
from .hybrid import HybridEncoder, semantic_block_from_hybrid
from .kmeans import KMeansCustom
from .model import ClusterModel
from .naming import ctfidf_keywords, emotion_signature
from .archetypes import archetype_signature, cluster_users, user_feature_table
from .discovery import cross_lift, describe_topics, semantic_topics, subcluster, tone_clusters
from .sequences import drift, hour_profile, message_level, transition_zscores, transitions
from .users import cluster_auc, cluster_profiles, cv_auc, link_sentences
from .metrics import (calinski_harabasz, calinski_harabasz_sphere, davies_bouldin,
                      silhouette_score)

__version__ = "1.3.0"
__all__ = [
    "KMeansCustom", "HybridEncoder", "ClusterModel", "ctfidf_keywords", "emotion_signature",
    "cluster_profiles", "cluster_auc", "semantic_topics", "tone_clusters", "cross_lift", "describe_topics",
    "subcluster", "message_level", "transitions", "transition_zscores", "hour_profile", "drift",
    "user_feature_table", "cluster_users", "archetype_signature", "cv_auc", "link_sentences", "semantic_block_from_hybrid", "l2_normalize", "cosine_dist_matrix",
    "minkowski_dist_matrix", "silhouette_score", "davies_bouldin",
    "calinski_harabasz", "calinski_harabasz_sphere",
]
