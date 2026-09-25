# iggen/core/embed.py — sentence embeddings for institutional-function phrases.
#
# NOTE ON THE APPARENT CONTRADICTION with ATTENTION_FAILURE_LEGAL_STRUCTURE.md:
# that analysis argues pooled document-level cosine similarity cannot measure
# institutional convergence. This module uses the same encoder (LaBSE) --
# deliberately, and without contradiction, because the failure it describes is
# a failure of *what the operator was applied to*, not of the encoder:
#
#   - Document-level pooling      -> a 40-token operative clause is 0.3% of a
#                                    12k-token sequence, and truncation drops
#                                    most of the rest. Signal is destroyed.
#   - Function-phrase similarity  -> a 5-25 token span, fully inside LaBSE's
#                                    256-token limit, compared against another
#                                    short span for *semantic* equivalence.
#                                    This is exactly the translation-ranking
#                                    objective LaBSE was trained on, and it is
#                                    also what makes it cross-lingual here:
#                                    a Turkish and an English rendering of the
#                                    same institutional function cluster
#                                    together without translation.
#
# Embeddings never score convergence in this pipeline. They only decide which
# statements address the same institutional function. Convergence is then
# computed symbolically over deontic force, actor, and presence/absence
# (agents/compare.py), which is where the structure actually lives.

from __future__ import annotations

import logging
import zlib
from typing import Iterable, Optional, Sequence

import numpy as np

from iggen.config import EMBED_MAX_CHARS, EMBED_MODEL
from iggen.core.cache import Cache

logger = logging.getLogger(__name__)

_model = None


def _load_model(name: str = EMBED_MODEL):
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model %s …", name)
        _model = SentenceTransformer(name)
        logger.info(
            "Loaded %s (max_seq_length=%s)", name, getattr(_model, "max_seq_length", "?")
        )
    return _model


def set_model(model) -> None:
    """Inject a model (tests use a deterministic hashing stub)."""
    global _model
    _model = model


class HashingEmbedder:
    """
    Offline stand-in for a sentence encoder: deterministic bag-of-words
    hashing into a fixed-dimensional space, L2-normalized.

    Phrases sharing vocabulary land near each other, which is enough to
    exercise the clustering, profiling and comparison logic in tests without
    downloading a transformer.

    Bucketing uses zlib.crc32, NOT the builtin hash(): Python randomizes string
    hashing per process (PYTHONHASHSEED), which made bucket assignment — and
    therefore cluster membership — differ between runs. That produced tests
    that passed 24/24 on one invocation and 22/24 on the next.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.max_seq_length = 10_000

    @staticmethod
    def _bucket(token: str) -> int:
        return zlib.crc32(token.encode("utf-8"))

    def encode(self, texts, normalize_embeddings: bool = True, **kwargs) -> np.ndarray:
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        out = np.zeros((len(items), self.dim), dtype=np.float32)
        for i, text in enumerate(items):
            for tok in str(text).lower().split():
                tok = tok.strip(".,;:()\"'")
                if not tok:
                    continue
                out[i, self._bucket(tok) % self.dim] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.maximum(norms, 1e-9)
        return out[0] if single else out


class Embedder:
    """Cached, batched sentence embedding over short phrases."""

    def __init__(self, cache: Optional[Cache] = None, model_name: str = EMBED_MODEL):
        self.cache = cache
        self.model_name = model_name

    def _truncate(self, text: str) -> str:
        return str(text)[:EMBED_MAX_CHARS]

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """
        Embed a list of phrases, returning an (n, dim) L2-normalized matrix.
        Cache hits are served without touching the model; only misses are
        batched through it.
        """
        items = [self._truncate(t) for t in texts]
        if not items:
            return np.zeros((0, 0), dtype=np.float32)

        vectors: list[Optional[np.ndarray]] = [None] * len(items)
        misses: list[int] = []

        if self.cache is not None:
            for i, text in enumerate(items):
                key = Cache.embedding_key(self.model_name, text)
                hit = self.cache.get_embedding(key)
                if hit is not None:
                    vectors[i] = hit
                else:
                    misses.append(i)
        else:
            misses = list(range(len(items)))

        if misses:
            model = _load_model(self.model_name)
            fresh = model.encode(
                [items[i] for i in misses],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            fresh = np.atleast_2d(np.asarray(fresh, dtype=np.float32))
            for slot, i in enumerate(misses):
                vec = fresh[slot]
                vectors[i] = vec
                if self.cache is not None:
                    self.cache.put_embedding(
                        Cache.embedding_key(self.model_name, items[i]), self.model_name, vec
                    )

        return np.vstack([v for v in vectors if v is not None]).astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


def cosine_matrix(a: np.ndarray, b: Optional[np.ndarray] = None) -> np.ndarray:
    """Cosine similarity matrix for L2-normalized row vectors."""
    b = a if b is None else b
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    return np.clip(a @ b.T, -1.0, 1.0)
