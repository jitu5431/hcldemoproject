"""Dense retrieval: cosine similarity against precomputed MiniLM matrices (cached in memory)."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.core.embeddings import embed

DENSE_TOP_N = 50


@dataclass
class DenseIndex:
    ids: list[str]
    matrix: np.ndarray  # (n, dim), L2-normalised float32
    pos: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.pos = {i: n for n, i in enumerate(self.ids)}

    @property
    def empty(self) -> bool:
        return len(self.ids) == 0

    def similarities(self, qvec: np.ndarray, candidate_ids) -> dict[str, float]:
        """Cosine similarity of `qvec` to every candidate id present in the index."""
        if self.empty or qvec is None:
            return {}
        idx = [self.pos[c] for c in candidate_ids if c in self.pos]
        if not idx:
            return {}
        idx_arr = np.asarray(idx, dtype=np.int64)
        sims = self.matrix[idx_arr] @ qvec
        return {self.ids[i]: float(s) for i, s in zip(idx, sims)}


_EMPTY = DenseIndex([], np.zeros((0, 384), dtype=np.float32))
_cache: dict[tuple, DenseIndex] = {}
_lock = threading.Lock()


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def _load(emb_path: Path, ids_path: Path) -> DenseIndex:
    if not emb_path.exists() or not ids_path.exists():
        return _EMPTY
    key = (str(emb_path), emb_path.stat().st_mtime_ns, ids_path.stat().st_mtime_ns)
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            return hit
    ids = json.loads(ids_path.read_text())
    mat = np.load(emb_path).astype(np.float32, copy=False)
    if len(ids) != mat.shape[0]:
        raise ValueError(f"{emb_path}: {mat.shape[0]} vectors but {len(ids)} ids")
    index = DenseIndex(ids, mat)
    with _lock:
        # drop stale versions of the same file
        for k in [k for k in _cache if k[0] == key[0]]:
            del _cache[k]
        _cache[key] = index
    return index


def ticket_index(artifacts_dir: Path | None = None) -> DenseIndex:
    d = Path(artifacts_dir or get_settings().artifacts_dir)
    return _load(d / "ticket_emb.npy", d / "ticket_ids.json")


def kb_index(artifacts_dir: Path | None = None) -> DenseIndex:
    d = Path(artifacts_dir or get_settings().artifacts_dir)
    return _load(d / "kb_emb.npy", d / "kb_ids.json")


@lru_cache(maxsize=2048)
def _embed_cached(text: str) -> bytes:
    return embed([text])[0].tobytes()


def embed_query(text: str) -> np.ndarray | None:
    """Embed one query string (memoised). None for blank text."""
    if not text or not text.strip():
        return None
    return np.frombuffer(_embed_cached(text), dtype=np.float32)


def rank_by_similarity(sims: dict[str, float], top_n: int = DENSE_TOP_N) -> list[tuple[str, float]]:
    """Top-n (id, sim) by similarity, ties broken by id for determinism."""
    return sorted(sims.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
