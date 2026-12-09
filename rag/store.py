"""Hybrid search: keyword search (BM25) + meaning search (embeddings), merged with
Reciprocal Rank Fusion. Also handles saving/loading the index from disk."""
import json
import math
import os
import random
import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str):
    return _TOKEN.findall(text.lower())


class BM25:
    """Classic BM25 keyword scoring, implemented from scratch (no extra library)."""

    def __init__(self, docs_tokens, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs_tokens]
        self.length = np.array([len(d) for d in docs_tokens], dtype=float)
        self.avg_len = float(self.length.mean()) if len(self.length) else 1.0
        df = Counter()
        for counts in self.tf:
            df.update(counts.keys())
        n = len(docs_tokens)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query_tokens):
        out = np.zeros(len(self.tf))
        for i, counts in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.length[i] / (self.avg_len or 1.0))
            s = 0.0
            for t in query_tokens:
                f = counts.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out[i] = s
        return out


_model = None
_backend = None


def embed_texts(texts):
    """Turn texts into normalised vectors with the small all-MiniLM-L6-v2 model.

    Uses fastembed when it is installed (light, no PyTorch - good for free hosting),
    otherwise falls back to sentence-transformers. Both run the same model.
    """
    global _model, _backend
    texts = list(texts)
    if not texts:
        return np.zeros((0, 384), dtype="float32")
    if _model is None:
        try:
            from fastembed import TextEmbedding

            _model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
            _backend = "fastembed"
        except ImportError:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer("all-MiniLM-L6-v2")
            _backend = "sentence-transformers"
    if _backend == "fastembed":
        vecs = np.asarray(list(_model.embed(texts)), dtype="float32")
    else:
        vecs = np.asarray(_model.encode(texts, show_progress_bar=False), dtype="float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vecs / norms


class KnowledgeBase:
    def __init__(self, embed_fn=None):
        self.embed = embed_fn or embed_texts
        self.chunks = []
        self.vectors = np.zeros((0, 0), dtype="float32")
        self.bm25 = None

    # ---- managing documents -------------------------------------------------
    def sources(self):
        return sorted({c["source"] for c in self.chunks})

    def chunks_of(self, source):
        return [c for c in self.chunks if c["source"] == source]

    def add(self, new_chunks):
        if not new_chunks:
            return
        vecs = self.embed([c["text"] for c in new_chunks])
        self.vectors = vecs if not self.chunks else np.vstack([self.vectors, vecs])
        self.chunks.extend(new_chunks)
        self._rebuild_bm25()

    def remove(self, source):
        keep = [i for i, c in enumerate(self.chunks) if c["source"] != source]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep]
        self._rebuild_bm25()

    def _rebuild_bm25(self):
        self.bm25 = BM25([tokenize(c["text"]) for c in self.chunks]) if self.chunks else None

    # ---- searching ----------------------------------------------------------
    def _candidates(self, only):
        return [i for i, c in enumerate(self.chunks) if not only or c["source"] in only]

    def search(self, query: str, k: int = 5, only=None):
        """Return the k best chunks for the query (optionally limited to some files)."""
        idx = self._candidates(only)
        if not idx:
            return []
        q = self.embed([query])[0]
        dense = self.vectors @ q
        sparse = self.bm25.scores(tokenize(query))

        dense_rank = {i: r for r, i in enumerate(sorted(idx, key=lambda i: -dense[i]))}
        sparse_rank = {i: r for r, i in enumerate(sorted(idx, key=lambda i: -sparse[i]))}

        # Reciprocal Rank Fusion: reward chunks that rank well in either list.
        fused = {}
        for i in idx:
            score = 1 / (60 + dense_rank[i])
            if sparse[i] > 0:  # a chunk with no keyword match gets no keyword vote
                score += 1 / (60 + sparse_rank[i])
            fused[i] = score

        top = sorted(idx, key=lambda i: -fused[i])[:k]
        return [{**self.chunks[i], "score": float(dense[i])} for i in top]

    def sample(self, k: int = 8, only=None):
        """Random chunks (used for quizzes when no topic is given)."""
        idx = self._candidates(only)
        picked = random.sample(idx, min(k, len(idx)))
        return [self.chunks[i] for i in sorted(picked)]

    # ---- saving / loading ---------------------------------------------------
    def save(self, folder: str = "index"):
        os.makedirs(folder, exist_ok=True)
        np.save(os.path.join(folder, "vectors.npy"), self.vectors)
        with open(os.path.join(folder, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(self.chunks, f)

    @classmethod
    def load(cls, folder: str = "index", embed_fn=None):
        kb = cls(embed_fn)
        path = os.path.join(folder, "chunks.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                kb.chunks = json.load(f)
            kb.vectors = np.load(os.path.join(folder, "vectors.npy"))
            kb._rebuild_bm25()
        return kb
