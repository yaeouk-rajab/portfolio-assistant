"""Retrieval: embed the question, return the top-k chunks."""
from .config import settings
from .embeddings import embed
from .store import Chunk, VectorStore

_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore.load(settings.index_dir)
    return _store


def retrieve(question: str, k: int | None = None) -> list[tuple[Chunk, float]]:
    store, qv, k = get_store(), embed([question])[0], k or settings.top_k
    if settings.hybrid:
        return store.search_hybrid(qv, question, k)
    return store.search(qv, k)
