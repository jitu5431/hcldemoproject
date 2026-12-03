"""Shared sentence-embedding helper (lazy singleton). Vectors are L2-normalised, so dot product = cosine."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from app.core.config import get_settings


@lru_cache
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(get_settings().embedding_model)


def embed(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Return float32 array (n, dim), L2-normalised."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    vecs = _model().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def ticket_text(t: dict) -> str:
    """Canonical text for a ticket used by retrieval and classification."""
    parts = [t.get("title") or "", t.get("symptoms") or "", t.get("description") or ""]
    app = t.get("application")
    if app:
        parts.insert(0, f"[{app}]")
    return ". ".join(p.strip() for p in parts if p and p.strip())
