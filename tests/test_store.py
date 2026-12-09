import numpy as np

from ragshowcase.store import Chunk, VectorStore


def test_search_returns_closest_and_roundtrips(tmp_path):
    vecs = np.array([[1, 0], [0, 1], [0.7, 0.7]], dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    chunks = [Chunk("a", "a.md", 0), Chunk("b", "b.md", 0), Chunk("c", "c.md", 0)]
    store = VectorStore(vecs, chunks)
    store.save(str(tmp_path))
    loaded = VectorStore.load(str(tmp_path))
    top = loaded.search(np.array([1, 0], dtype=np.float32), k=2)
    assert top[0][0].source == "a.md"
    assert len(top) == 2
