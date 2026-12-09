"""Small BM25 keyword index, used next to the vector search (hybrid retrieval)."""
import math
import re
from collections import Counter

_STOP = {"a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was", "were", "be", "by", "as", "at", "it", "its", "this", "that", "from", "how", "what", "which", "who", "does", "do", "did", "he", "his", "has", "have", "had", "any"}


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = (sum(self.len) / len(docs)) if docs else 0.0
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = [w for w in tokens(query) if w in self.idf]
        out = []
        for tf, ln in zip(self.tf, self.len, strict=True):
            norm = self.k1 * (1 - self.b + self.b * ln / self.avg) if self.avg else self.k1
            out.append(sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf))
        return out
