"""
Re-export FlashRank ranker, BM25+Dense RRF hybrid ranker, and chunk reranking helper.
"""
import re
from typing import Any, Dict, List

from rank_bm25 import BM25Okapi
from app.services.retrieval.ranking_service import get_flashranker, rerank_pairs

get_flashrank_ranker = get_flashranker


def _bm25_tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", (text or "").lower())


def hybrid_rrf_rerank(
    query: str,
    dense_matches: List[Dict[str, Any]],
    top_k: int = 8,
    k_rrf: int = 60,
) -> List[Dict[str, Any]]:
    """Combines Pinecone dense rank + local BM25 keyword rank via Reciprocal Rank Fusion."""
    if not dense_matches or top_k <= 0:
        return []

    def _extract_text(item: Dict[str, Any]) -> str:
        meta = item.get("metadata") if isinstance(item, dict) else getattr(item, "metadata", None)
        if isinstance(meta, dict):
            return str(meta.get("text") or meta.get("parent_text") or "").strip()
        return str(
            item.get("text") or item.get("child_text") or item.get("parent_text") or item.get("quote") or ""
        ).strip()

    corpus = [_bm25_tokenize(_extract_text(m)) for m in dense_matches]
    query_tokens = _bm25_tokenize(query)
    if not query_tokens or not any(corpus):
        return list(dense_matches[:top_k])

    bm25 = BM25Okapi(corpus)
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_ranks = {
        idx: rank
        for rank, idx in enumerate(
            sorted(range(len(dense_matches)), key=lambda i: bm25_scores[i], reverse=True)
        )
    }

    scored = []
    for dense_rank, m in enumerate(dense_matches):
        dense_part = 1.0 / (k_rrf + dense_rank + 1)
        bm25_part = (
            (1.0 / (k_rrf + bm25_ranks[dense_rank] + 1))
            if bm25_scores[dense_rank] > 0
            else 0.0
        )
        rrf_score = dense_part + bm25_part
        if isinstance(m, dict):
            scored.append((rrf_score, {**m, "rrf_score": round(float(rrf_score), 6)}))
        else:
            scored.append((rrf_score, m))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored[:top_k]]


def rerank_chunks(
    query: str,
    candidates: List[Dict[str, Any]],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Rerank candidate chunk dictionaries with FlashRank cross-encoder scores."""
    if not candidates or top_k <= 0:
        return []
    pairs = [
        (query, str(c.get("text") or c.get("child_text") or c.get("quote") or "")[:1800])
        for c in candidates
    ]
    scores = rerank_pairs(pairs)
    ranked = [
        {**c, "rerank_score": round(float(score), 4)}
        for c, score in zip(candidates, scores)
    ]
    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:top_k]


__all__ = [
    "get_flashrank_ranker",
    "get_flashranker",
    "hybrid_rrf_rerank",
    "rerank_chunks",
    "rerank_pairs",
]
