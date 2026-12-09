"""Vector store: numpy matrix + JSON metadata, cosine similarity search.

Small on purpose. Swap for pgvector/Qdrant by keeping this interface
(`search`, `save`, `load`).
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .bm25 import BM25


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int
    page: int | None = None
    url: str | None = None
    kind: str | None = None
    title: str | None = None


class VectorStore:
    def __init__(self, vectors: np.ndarray, chunks: list[Chunk]):
        assert len(vectors) == len(chunks)
        self.vectors, self.chunks = vectors, chunks
        self._bm25: BM25 | None = None

    def search(self, query_vec: np.ndarray, k: int = 4) -> list[tuple[Chunk, float]]:
        scores = self.vectors @ query_vec  # vectors are L2-normalised -> cosine
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def search_hybrid(self, query_vec: np.ndarray, query: str, k: int = 4, pool: int = 20, rrf_k: int = 60, max_per_source: int = 2):
        """Reciprocal-rank fusion of vector and BM25 rankings (robust: no score scaling needed)."""
        if self._bm25 is None:
            self._bm25 = BM25([c.text for c in self.chunks])
        dense = np.argsort(-(self.vectors @ query_vec))[:pool]
        kw_scores = np.array(self._bm25.scores(query))
        lexical = [i for i in np.argsort(-kw_scores)[:pool] if kw_scores[i] > 0]
        fused: dict[int, float] = {}
        for ranking in (dense, lexical):
            for rank, i in enumerate(ranking, 1):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf_k + rank)
        top, used = [], {}
        for i in sorted(fused, key=fused.get, reverse=True):  # diversify: cap chunks per page
            src = self.chunks[i].url or self.chunks[i].source
            if used.get(src, 0) < max_per_source:
                top.append(i)
                used[src] = used.get(src, 0) + 1
            if len(top) == k:
                break
        cos = self.vectors @ query_vec
        return [(self.chunks[i], float(cos[i])) for i in top]

    def save(self, folder: str) -> None:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "vectors.npy", self.vectors)
        (out / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))

    @classmethod
    def load(cls, folder: str) -> "VectorStore":
        p = Path(folder)
        if not (p / "vectors.npy").exists():
            raise FileNotFoundError(f"No index in {folder!r}. Run `rag ingest data/docs` first.")
        chunks = [Chunk(**c) for c in json.loads((p / "chunks.json").read_text())]
        return cls(np.load(p / "vectors.npy"), chunks)
