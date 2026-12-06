"""Retrieval: dense (embeddings), keyword (BM25), and hybrid (both, fused).

Why hybrid? Embeddings are good at meaning ("money back" ~ "refund"),
keyword search is good at exact terms ("size 7", "925", "UAE").
Reciprocal Rank Fusion combines the two ranked lists without having
to tune score scales.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import llm
from .chunking import Chunk
from .index import Index

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


@dataclass
class Hit:
    chunk: Chunk
    score: float


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tokens = [tokenize(d) for d in docs]
        self.tf = [Counter(t) for t in self.tokens]
        self.avgdl = sum(len(t) for t in self.tokens) / max(len(self.tokens), 1)
        df = Counter(term for t in self.tokens for term in set(t))
        n = len(self.tokens)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, toks in zip(self.tf, self.tokens):
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                f = tf[term]
                denom = f + self.k1 * (1 - self.b + self.b * len(toks) / self.avgdl)
                s += self.idf[term] * f * (self.k1 + 1) / denom
            out.append(s)
        return out


class Retriever:
    def __init__(self, index: Index):
        self.index = index
        self.bm25 = BM25([c.text for c in index.chunks])

    def dense(self, query: str, k: int) -> list[Hit]:
        q = np.array(llm.embed([f"search_query: {query}"])[0], dtype=np.float32)
        q /= max(np.linalg.norm(q), 1e-12)
        sims = self.index.vectors @ q
        order = np.argsort(-sims)[:k]
        return [Hit(self.index.chunks[i], float(sims[i])) for i in order]

    def keyword(self, query: str, k: int) -> list[Hit]:
        scores = self.bm25.scores(query)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [Hit(self.index.chunks[i], scores[i]) for i in order]

    def hybrid(self, query: str, k: int, rrf_k: int = 60) -> list[Hit]:
        pool = len(self.index.chunks)
        return reciprocal_rank_fusion(
            [self.dense(query, pool), self.keyword(query, pool)], k=k, rrf_k=rrf_k
        )


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int, rrf_k: int = 60) -> list[Hit]:
    fused: dict[str, float] = {}
    chunk_by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking):
            fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + 1.0 / (rrf_k + rank + 1)
            chunk_by_id[hit.chunk.id] = hit.chunk
    best = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
    return [Hit(chunk_by_id[cid], score) for cid, score in best]
