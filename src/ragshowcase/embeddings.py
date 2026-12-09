"""Embedding: text -> L2-normalised vectors.

Backends (RAG_EMBED_BACKEND):
  fastembed  semantic model run locally via ONNX (default)
  hash       offline lexical baseline (hashed unigrams + bigrams); no downloads.
             Handy for tests / sandboxes, and a baseline to beat in evals.
"""
import itertools
import re
import zlib

import numpy as np

from .config import settings

_model = None
_DIM = 2048
_STOP = {"a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was", "were", "be", "by", "as", "at", "it", "its", "this", "that", "from", "how", "what", "which", "who", "does", "do", "did", "he", "his", "has", "have", "had"}


def _fastembed(texts: list[str]) -> np.ndarray:
    global _model
    if _model is None:
        from fastembed import TextEmbedding

        _model = TextEmbedding(settings.embed_model)
    return np.array(list(_model.embed(texts)), dtype=np.float32)


def _hash(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), _DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]
        for feat in words + [f"{a} {b}" for a, b in itertools.pairwise(words)]:
            out[row, zlib.crc32(feat.encode()) % _DIM] += 1.0
    return np.log1p(out)  # sublinear term frequency


def embed(texts: list[str]) -> np.ndarray:
    vecs = _hash(texts) if settings.embed_backend == "hash" else _fastembed(texts)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.maximum(norms, 1e-9)
