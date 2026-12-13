"""Hybrid retrieval: BM25 (sparse) + dense embeddings, fused with Reciprocal Rank
Fusion, then reranked. No vector database required for the demo corpus; the
index lives in memory and rebuilds in milliseconds."""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9äöüß]+(?:[.,][0-9]+)*")
STOPWORDS = frozenset(
    """a an and are as at be but by for from has have how in is it its of on or
    that the their there this to was were what when where which who why will with
    does do did can could should would about into than then these those our we you
    your i me my they them he she his her not no yes also any all before after""".split()
)


def stem(t: str) -> str:
    """Minimal plural folding so 'vasopressors' matches 'vasopressor' and
    'customers' matches 'customer'. Deliberately conservative."""
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")) and not t[-2].isdigit():
        return t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str
    source: str
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"id": self.id, "doc_id": self.doc_id, "title": self.title,
                "text": self.text, "source": self.source, "meta": self.meta}


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rrf: float = 0.0
    rerank: float | None = None

    def to_dict(self) -> dict:
        return {**self.chunk.to_dict(), "score": round(self.score, 4),
                "bm25_rank": self.bm25_rank, "dense_rank": self.dense_rank,
                "rrf": round(self.rrf, 5),
                "rerank": None if self.rerank is None else round(self.rerank, 4)}


# --------------------------------------------------------------------------- sparse
class BM25:
    def __init__(self, docs: Sequence[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.len.mean()) if len(docs) else 0.0
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in query:
                f = tf.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avgdl or 1))
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            out[i] = s
        return out


# --------------------------------------------------------------------------- dense
class Embedder(Protocol):
    name: str

    def fit(self, texts: Sequence[str]) -> None: ...
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class LSAEmbedder:
    """Dependency-free dense embedder: TF-IDF over word unigrams + character
    trigrams, projected with truncated SVD (latent semantic analysis). Good
    enough to show why dense + sparse beats either alone on a small corpus;
    swap in FastEmbedEmbedder (or any Embedder) for production."""

    name = "lsa-local"

    def __init__(self, dims: int = 96):
        self.dims = dims

    @staticmethod
    def _features(text: str) -> list[str]:
        toks = tokenize(text)
        grams = []
        for t in toks:
            p = f"#{t}#"
            grams += [p[i:i + 3] for i in range(len(p) - 2)]
        return toks + ["c:" + g for g in grams]

    def fit(self, texts: Sequence[str]) -> None:
        feats = [Counter(self._features(t)) for t in texts]
        df: Counter = Counter()
        for f in feats:
            df.update(f.keys())
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.zeros(len(self.vocab))
        for t, i in self.vocab.items():
            self.idf[i] = math.log((1 + n) / (1 + df[t])) + 1
        m = self._tfidf(feats)
        k = max(1, min(self.dims, min(m.shape) - 1))
        _, _, vt = np.linalg.svd(m, full_matrices=False)
        self.components = vt[:k].T  # (vocab, k)

    def _tfidf(self, feats: list[Counter]) -> np.ndarray:
        m = np.zeros((len(feats), len(self.vocab)))
        for r, f in enumerate(feats):
            for t, c in f.items():
                i = self.vocab.get(t)
                if i is not None:
                    m[r, i] = (1 + math.log(c)) * self.idf[i]
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        v = self._tfidf([Counter(self._features(t)) for t in texts]) @ self.components
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.where(norms == 0, 1, norms)


class FastEmbedEmbedder:
    """Optional neural embedder (pip install fastembed). Downloads a small ONNX
    model on first use. Enable with EMBEDDER=fastembed."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding  # imported lazily: optional dependency

        self.model = TextEmbedding(model)
        self.name = f"fastembed:{model}"

    def fit(self, texts: Sequence[str]) -> None:
        return None

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        v = np.array(list(self.model.embed(list(texts))))
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def default_embedder() -> Embedder:
    if os.environ.get("EMBEDDER", "").lower() == "fastembed":
        return FastEmbedEmbedder()
    return LSAEmbedder()


# --------------------------------------------------------------------------- index
class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, rrf_k: int = 60):
        if not chunks:
            raise ValueError("cannot build an index with no chunks")
        self.chunks = chunks
        self.rrf_k = rrf_k
        texts = [f"{c.title}\n{c.text}" for c in chunks]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.embedder = embedder or default_embedder()
        self.embedder.fit(texts)
        self.vectors = self.embedder.embed(texts)

    def _ranked(self, scores: np.ndarray, positive_only: bool) -> list[int]:
        order = [int(i) for i in np.argsort(-scores, kind="stable")]
        return [i for i in order if scores[i] > 0] if positive_only else order

    def search(self, query: str, k: int = 20, mode: str = "hybrid",
               allow: "callable | None" = None) -> list[Hit]:
        """mode: 'bm25', 'dense' or 'hybrid'. `allow` filters chunks (metadata filters)."""
        bm = self.bm25.scores(tokenize(query))
        dn = self.vectors @ self.embedder.embed([query])[0]
        bm_rank = {i: r for r, i in enumerate(self._ranked(bm, True))}
        dn_rank = {i: r for r, i in enumerate(self._ranked(dn, False)[: max(k * 3, 50)])}
        hits: list[Hit] = []
        for i, c in enumerate(self.chunks):
            if allow and not allow(c):
                continue
            br, dr = bm_rank.get(i), dn_rank.get(i)
            if mode == "bm25":
                if br is None:
                    continue
                score = float(bm[i])
            elif mode == "dense":
                score = float(dn[i])
            else:
                if br is None and dr is None:
                    continue
                score = sum(1 / (self.rrf_k + r + 1) for r in (br, dr) if r is not None)
            h = Hit(c, score, br, dr)
            h.rrf = score if mode == "hybrid" else 0.0
            hits.append(h)
        hits.sort(key=lambda h: -h.score)
        return hits[:k]


def fuse(result_lists: list[list[Hit]], k: int, rrf_k: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion across several result lists (multi-query search)."""
    best: dict[str, Hit] = {}
    score: dict[str, float] = {}
    for hits in result_lists:
        for r, h in enumerate(hits):
            score[h.chunk.id] = score.get(h.chunk.id, 0.0) + 1 / (rrf_k + r + 1)
            best.setdefault(h.chunk.id, h)
    out = []
    for cid in sorted(score, key=lambda c: -score[c])[:k]:
        h = best[cid]
        h.score = h.rrf = score[cid]
        out.append(h)
    return out


# --------------------------------------------------------------------------- rerank
class HeuristicReranker:
    """Offline reranker: blends fused score with query-term coverage and exact
    phrase matches. Deterministic, fast, and a reasonable stand-in for a
    cross-encoder when no API key is configured."""

    name = "heuristic"

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if not hits:
            return []
        q = set(tokenize(query))
        qbigrams = set(zip(tokenize(query), tokenize(query)[1:]))
        top = max(h.score for h in hits) or 1.0
        for h in hits:
            toks = tokenize(h.chunk.title + " " + h.chunk.text)
            ts = set(toks)
            coverage = len(q & ts) / (len(q) or 1)
            bigram = len(qbigrams & set(zip(toks, toks[1:]))) / (len(qbigrams) or 1)
            h.rerank = 0.45 * (h.score / top) + 0.4 * coverage + 0.15 * bigram
        return sorted(hits, key=lambda h: -(h.rerank or 0))[:top_k]


class ClaudeReranker:
    """LLM reranker: Claude scores every candidate passage 0-10 for relevance
    in a single structured-output call (a listwise cross-encoder)."""

    name = "claude"

    def __init__(self, llm):
        self.llm = llm

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if not hits:
            return []
        passages = "\n\n".join(
            f'<passage id="{i}" title="{h.chunk.title}">\n{h.chunk.text[:1500]}\n</passage>'
            for i, h in enumerate(hits))
        schema = {"type": "object", "additionalProperties": False, "required": ["scores"],
                  "properties": {"scores": {"type": "array", "items": {
                      "type": "object", "additionalProperties": False,
                      "required": ["id", "relevance"],
                      "properties": {"id": {"type": "integer"},
                                     "relevance": {"type": "number"}}}}}}
        out = self.llm.json(
            system=("You are a search relevance judge. Score how useful each passage is for "
                    "answering the query, from 0 (irrelevant) to 10 (directly answers it). "
                    "Score every passage id exactly once."),
            user=f"<query>{query}</query>\n\n{passages}",
            schema=schema, effort="low", max_tokens=4000)
        by_id = {int(s["id"]): float(s["relevance"]) for s in out.get("scores", [])}
        for i, h in enumerate(hits):
            h.rerank = by_id.get(i, 0.0) / 10
        return sorted(hits, key=lambda h: -(h.rerank or 0))[:top_k]
