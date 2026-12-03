"""Reciprocal Rank Fusion (Cormack et al., 2009)."""
from __future__ import annotations

RRF_K = 60


def rrf(ranked_lists: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Fuse ranked id lists (best first). score(d) = sum_i 1 / (k + rank_i(d)), rank starting at 1."""
    scores: dict[str, float] = {}
    for lst in ranked_lists:
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def ranks(ranked: list[str]) -> dict[str, int]:
    """id -> 1-based rank."""
    return {doc_id: i for i, doc_id in enumerate(ranked, start=1)}
