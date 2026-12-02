"""Describe clusters so they can be named: distinctive words (c-TF-IDF) and emotional signature."""
from __future__ import annotations

import numpy as np

# Compact Spanish stop-word list (function words, fillers, chat spellings, emoji placeholders).
SPANISH_STOPWORDS = frozenset("""
a al algo algun alguna algunas alguno algunos ante antes aqui asi aun aunque bien cada casi como con
contra cual cuando de del desde donde dos el ella ellas ello ellos en entre era eran es esa esas ese
eso esos esta estaba estan estar estas este esto estos estoy fue fueron ha había han hasta hay la las
le les lo los mas me mi mis mucho muy nada ni no nos nosotros o os otra otro para pero poco por porque
que quien se sea ser si sin sobre solo son soy su sus tambien tan tanto te tengo ti tiene todo todos
tu tus un una uno unos vez y ya yo q xq pq ahi voy va vas vamos puede puedo pues the emoji_cara
emoji_feliz emoji_triste emoji cara llorando risa
""".split())


def ctfidf_keywords(texts, labels, k: int, top: int = 10, min_df: int = 5,
                    ngram_range=(1, 2), stopwords=SPANISH_STOPWORDS) -> list[list[str]]:
    """Class-based TF-IDF: the words that distinguish each cluster from the rest of the corpus.

    All sentences of a cluster are treated as one document; a term scores high when it is frequent
    in that cluster and rare overall (``tf * log(1 + total / term_total)``).
    """
    from sklearn.feature_extraction.text import CountVectorizer

    labels = np.asarray(labels)
    cv = CountVectorizer(stop_words=list(stopwords), token_pattern=r"(?u)\b[a-záéíóúüñ]{3,}\b",
                         lowercase=True, min_df=min_df, ngram_range=ngram_range, max_features=40000)
    X = cv.fit_transform(list(texts))
    voc = np.array(cv.get_feature_names_out())
    M = np.vstack([np.asarray(X[labels == c].sum(0)).ravel() for c in range(k)]).astype(float)
    tf = M / np.maximum(M.sum(1, keepdims=True), 1)
    idf = np.log(1 + M.sum() / np.maximum(M.sum(0), 1))
    score = tf * idf
    return [list(voc[np.argsort(-score[c])[:top]]) for c in range(k)]


def emotion_signature(E: np.ndarray, labels, emotion_labels, k: int, top: int = 4) -> list[dict]:
    """Emotions a cluster expresses above / below the corpus average.

    ``E`` is the emotion block of the hybrid vectors (or any ``(n, 28)`` emotion matrix); only the
    *difference to the global mean* is ranked, so a cluster is described by what makes it different.
    """
    E = np.asarray(E, dtype=np.float32)
    labels = np.asarray(labels)
    g = E.mean(0)
    out = []
    for c in range(k):
        diff = E[labels == c].mean(0) - g
        o = np.argsort(-diff)
        out.append({"high": [emotion_labels[i] for i in o[:top]],
                    "low": [emotion_labels[i] for i in o[::-1][:top]]})
    return out
