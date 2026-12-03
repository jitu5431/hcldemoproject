"""Feature builder for the ticket classifier (FR-01).

TF-IDF word (1-2) + char_wb (3-5) n-grams on `ticket_text`, hstacked with MiniLM sentence
embeddings and a one-hot of application / environment. Fit/transform API, picklable
(only sklearn objects and plain values are stored; the embedding model is looked up lazily).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

from app.core import embeddings as _emb
from app.core.embeddings import ticket_text

META_FIELDS = ("application", "environment")


def _texts(tickets: list[dict]) -> list[str]:
    return [ticket_text(t) for t in tickets]


def _meta(tickets: list[dict]) -> np.ndarray:
    return np.array([[str(t.get(f) or "") for f in META_FIELDS] for t in tickets], dtype=object)


class TicketFeaturizer:
    """Fit on a list of ticket dicts, transform to a CSR matrix.

    Each TF-IDF block and the embedding block are L2-normalised per row, so `*_weight` set
    their relative influence directly.
    """

    def __init__(
        self,
        use_embeddings: bool = True,
        word_weight: float = 1.0,
        char_weight: float = 1.0,
        emb_weight: float = 1.0,
        meta_weight: float = 0.5,
        min_df: int = 1,
    ):
        self.use_embeddings = use_embeddings
        self.word_weight = word_weight
        self.char_weight = char_weight
        self.emb_weight = emb_weight
        self.meta_weight = meta_weight
        self.min_df = min_df

    def fit(self, tickets: list[dict]) -> "TicketFeaturizer":
        texts = _texts(tickets)
        self.word_ = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=self.min_df, lowercase=True,
            token_pattern=r"(?u)\b\w[\w\-\.]*\w\b|\b\w\b",
        ).fit(texts)
        self.char_ = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=self.min_df, lowercase=True,
            max_features=50000,
        ).fit(texts)
        self.meta_ = OneHotEncoder(handle_unknown="ignore").fit(_meta(tickets))
        return self

    def word_features(self, tickets: list[dict]) -> sp.csr_matrix:
        """Plain word TF-IDF block (used for cheap token-level explanations)."""
        return self.word_.transform(_texts(tickets))

    def transform(self, tickets: list[dict], texts: list[str] | None = None) -> sp.csr_matrix:
        texts = texts if texts is not None else _texts(tickets)
        blocks = [
            self.word_.transform(texts) * self.word_weight,
            self.char_.transform(texts) * self.char_weight,
            self.meta_.transform(_meta(tickets)) * self.meta_weight,
        ]
        if self.use_embeddings:
            # Looked up on the module at call time so tests can monkeypatch app.core.embeddings.embed.
            vecs = _emb.embed(texts)
            blocks.append(sp.csr_matrix(vecs * self.emb_weight))
        return sp.hstack(blocks, format="csr")

    def fit_transform(self, tickets: list[dict]) -> sp.csr_matrix:
        return self.fit(tickets).transform(tickets)
