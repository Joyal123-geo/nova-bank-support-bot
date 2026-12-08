"""Hybrid retriever (Chroma vector search + BM25 + RRF) with Cross-Encoder reranking."""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import re
from typing import Dict, List, Optional

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

import config


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    last_updated: str
    status: str
    text: str
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    rerank_prob: Optional[float] = None


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@lru_cache(maxsize=1)
def _get_embedder() -> SentenceTransformer:
    return SentenceTransformer(config.EMBED_MODEL)


@lru_cache(maxsize=1)
def _get_reranker() -> CrossEncoder:
    return CrossEncoder(config.RERANK_MODEL)


def _get_collection():
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return client.get_collection(config.COLLECTION)


@lru_cache(maxsize=2)
def _load_bm25_corpus(include_archived: bool = False):
    chunks = []
    if not config.CHUNKS_FILE.exists():
        return chunks, None
    with open(config.CHUNKS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not include_archived and item["metadata"].get("status") != "active":
                continue
            chunks.append(item)
    if not chunks:
        return chunks, None
    tokenized = [_tokenize(c["text"]) for c in chunks]
    return chunks, BM25Okapi(tokenized)


def vector_search(
    query: str,
    top_k: int = config.DEFAULT_TOP_K,
    include_archived: bool = False,
) -> List[RetrievedChunk]:
    """Dense vector search in Chroma using BGE query prefix."""
    col = _get_collection()
    embedder = _get_embedder()
    q_emb = embedder.encode([config.QUERY_PREFIX + query], normalize_embeddings=True).tolist()
    where = None if include_archived else {"status": "active"}
    n_results = min(top_k, col.count())
    if n_results <= 0:
        return []
    res = col.query(query_embeddings=q_emb, n_results=n_results, where=where)

    results: List[RetrievedChunk] = []
    for cid, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        results.append(
            RetrievedChunk(
                chunk_id=cid,
                doc_id=meta.get("doc_id", cid.split("::")[0]),
                title=meta.get("title", ""),
                category=meta.get("category", ""),
                last_updated=meta.get("last_updated", ""),
                status=meta.get("status", "active"),
                text=doc,
                vector_score=round(1.0 - float(dist), 4),
            )
        )
    return results


def bm25_search(
    query: str,
    top_k: int = config.DEFAULT_TOP_K,
    include_archived: bool = False,
) -> List[RetrievedChunk]:
    """Lexical BM25 search over chunked KB articles."""
    chunks, bm25 = _load_bm25_corpus(include_archived=include_archived)
    if not chunks or bm25 is None:
        return []
    q_tokens = _tokenize(query)
    if not q_tokens:
        return []
    scores = bm25.get_scores(q_tokens)
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results: List[RetrievedChunk] = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score <= 0:
            continue
        c = chunks[idx]
        meta = c["metadata"]
        results.append(
            RetrievedChunk(
                chunk_id=c["id"],
                doc_id=meta.get("doc_id", c["id"].split("::")[0]),
                title=meta.get("title", ""),
                category=meta.get("category", ""),
                last_updated=meta.get("last_updated", ""),
                status=meta.get("status", "active"),
                text=c["text"],
                bm25_score=round(score, 4),
            )
        )
    return results


def hybrid_search(
    query: str,
    top_k: int = config.DEFAULT_TOP_K,
    include_archived: bool = False,
    use_reranker: bool = True,
    candidate_k: int = config.HYBRID_CANDIDATES,
) -> List[RetrievedChunk]:
    """Combine vector + BM25 with Reciprocal Rank Fusion, then optionally rerank."""
    pool_size = max(candidate_k, top_k * 3)
    vec_hits = vector_search(query, top_k=pool_size, include_archived=include_archived)
    bm25_hits = bm25_search(query, top_k=pool_size, include_archived=include_archived)

    merged: Dict[str, RetrievedChunk] = {}
    rrf_scores: Dict[str, float] = {}

    for rank, item in enumerate(vec_hits, start=1):
        merged[item.chunk_id] = item
        rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + 1.0 / (config.RRF_K + rank)

    for rank, item in enumerate(bm25_hits, start=1):
        if item.chunk_id in merged:
            merged[item.chunk_id].bm25_score = item.bm25_score
        else:
            merged[item.chunk_id] = item
        rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + 1.0 / (config.RRF_K + rank)

    for cid, score in rrf_scores.items():
        merged[cid].rrf_score = round(score, 5)

    candidates = sorted(merged.values(), key=lambda c: c.rrf_score or 0.0, reverse=True)[:pool_size]
    if not candidates:
        return []

    if use_reranker:
        reranker = _get_reranker()
        pairs = [(query, c.text) for c in candidates]
        raw_scores = reranker.predict(pairs)
        for item, raw in zip(candidates, raw_scores):
            val = float(raw)
            item.rerank_score = round(val, 4)
            item.rerank_prob = round(_sigmoid(val), 4)
        candidates.sort(
            key=lambda c: (c.rerank_score if c.rerank_score is not None else -999.0),
            reverse=True,
        )

    return candidates[:top_k]


def retrieve(
    query: str,
    top_k: int = config.DEFAULT_TOP_K,
    mode: str = "hybrid_rerank",
    include_archived: bool = False,
) -> List[RetrievedChunk]:
    """Unified retrieval entry point supporting 'vector', 'bm25', 'hybrid', 'hybrid_rerank'."""
    if mode == "vector":
        return vector_search(query, top_k=top_k, include_archived=include_archived)
    if mode == "bm25":
        return bm25_search(query, top_k=top_k, include_archived=include_archived)
    if mode == "hybrid":
        return hybrid_search(query, top_k=top_k, include_archived=include_archived, use_reranker=False)
    return hybrid_search(query, top_k=top_k, include_archived=include_archived, use_reranker=True)
