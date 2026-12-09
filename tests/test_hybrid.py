import numpy as np

from ragshowcase.bm25 import BM25, tokens
from ragshowcase.store import Chunk, VectorStore


def test_bm25_prefers_rare_matching_term():
    docs = ["summary experience skills projects", "award honorable mention olympiad", "projects projects projects"]
    s = BM25(docs).scores("what award")
    assert s[1] > 0 and s[0] == 0 and s[2] == 0


def test_tokens_drop_stopwords():
    assert tokens("What is the Award?") == ["award"]


def test_hybrid_rescues_item_dense_search_misses():
    # Dense vectors point away from the award chunk (diluted), keywords find it.
    chunks = [Chunk(f"generic text number {i}", "s", i) for i in range(5)] + [Chunk("honorable mention award olympiad", "s", 9)]
    vecs = np.eye(6, dtype=np.float32)
    vecs[5] = [0.1, 0.1, 0.1, 0.1, 0.1, 0.5]
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)  # dense query matches chunk 0
    store = VectorStore(vecs, chunks)
    assert chunks[5] not in [c for c, _ in store.search(q, k=1)]
    assert chunks[5] in [c for c, _ in store.search_hybrid(q, "what award", k=2)]


def test_hybrid_caps_chunks_per_source_so_one_page_cannot_crowd_out_others():
    chunks = [Chunk(f"alpha beta {i}", "a", i, url="https://x/a") for i in range(4)] + [Chunk("alpha beta other", "b", 0, url="https://x/b")]
    vecs = np.ones((5, 3), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    got = VectorStore(vecs, chunks).search_hybrid(vecs[0], "alpha beta", k=3, max_per_source=2)
    assert sorted(c.url for c, _ in got).count("https://x/a") == 2 and any(c.url == "https://x/b" for c, _ in got)
