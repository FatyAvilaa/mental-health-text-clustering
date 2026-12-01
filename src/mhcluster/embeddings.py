"""Sentence and emotion embeddings. Heavy dependencies are imported lazily."""
from __future__ import annotations

import numpy as np

SEMANTIC_MODEL = "intfloat/multilingual-e5-base"
EMOTION_MODEL = "AnasAlokla/multilingual_go_emotions"


def semantic_embeddings(texts: list[str], model_name: str = SEMANTIC_MODEL,
                        batch_size: int = 64) -> np.ndarray:
    """Un-normalised sentence embeddings, shape ``(n, 768)`` for E5-base."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    X = model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=False)
    return np.asarray(X, dtype=np.float32)


def emotion_probabilities(texts: list[str], model_name: str = EMOTION_MODEL, batch_size: int = 32):
    """Raw sigmoid probabilities of the 28 GoEmotions classes.

    Returns ``(X, labels)`` with ``X`` of shape ``(n, 28)``.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=256).to(device)
            out.append(torch.sigmoid(model(**enc).logits).cpu().numpy())
    return np.concatenate(out).astype(np.float32), labels
